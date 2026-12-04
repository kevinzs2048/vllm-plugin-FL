"""Isolated single-card experiment. Preserve graph addresses across reversible W4 layouts."""
import ctypes
import os
import statistics
import time
from functools import lru_cache, wraps
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

root = Path(os.environ['MR8_ROOT'])
lib = ctypes.CDLL(str(root/'libstream_lane.so'))
lib.mr_stream.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*7
weights = {}
positions = {}
packed_count = 0
scratch = None
transitions = 0
config = {}
use_cold_graph = os.environ.get('MR_LAYOUT_COLD_GRAPH') == '1'
capture_count = 80
b1_steps = 0

from flag_gems.runtime.backend._iluvatar.ops.qwen4_expert_layout import permute_

def validate_layout(w):
    n = w.shape[1]
    if n in config:
        return
    original=w[:16].clone()
    expected=view_for_copy(original,True).contiguous().view_as(original)
    choices=[]
    for warps in (4,8):
        candidate=original.clone()
        try:
            permute_(candidate,True,warps)
            if not torch.equal(candidate,expected):
                continue
            permute_(candidate,False,warps)
            if not torch.equal(candidate,original):
                continue
            times=[]
            for _ in range(5):
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                permute_(candidate,True,warps)
                permute_(candidate,False,warps)
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b))
            if torch.equal(candidate,original):
                choices.append((statistics.median(times),warps))
        except Exception as exc:
            print('SWITCH_CONVERTER_ERROR',type(exc).__name__,str(exc)[:200],flush=True)
    config[n]=min(choices)[1] if choices else None
    print('SWITCH_CONVERTER',n,config[n],choices,flush=True)


def view_for_copy(weight, to_packed):
    experts, n, half_k = weight.shape
    if to_packed:
        return weight.view(experts,n//16,16,half_k//16,4,4).permute(0,1,3,5,2,4)
    return weight.view(experts,n//16,half_k//16,4,16,4).permute(0,1,4,2,5,3)

def switch_layout(count):
    global packed_count, transitions
    if packed_count == count:
        return
    if len(weights) != 80 or torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f'unexpected switch: weights={len(weights)}, count={count}')
    if not 0 <= count <= 80 or count%8:
        raise ValueError(count)
    to_packed=count>packed_count
    # The serving configuration uses one device, one model runner and no ubatching.
    # Wait for outstanding graph work before changing storage shared by two graphs.
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for weight in list(weights.values())[min(packed_count,count):max(packed_count,count)]:
            if config[weight.shape[1]] is not None:
                permute_(weight,to_packed,config[weight.shape[1]])
                continue
            src = view_for_copy(weight,to_packed)
            staging = scratch[:weight.numel()].view(src.shape)
            staging.copy_(src)
            weight.copy_(staging.view_as(weight))
    torch.cuda.synchronize()
    packed_count = count
    transitions += 1
    print('SWITCH_LAYOUT',transitions,int(to_packed),round(1000*(time.perf_counter()-start),3),'weights',count,flush=True)

def install():
    global b1_steps
    replay = CudaGraphManager.run_fullgraph
    if getattr(replay,'_layout_trial',False):
        return
    print('LAYOUT_CODE',__file__,permute_.__module__,flush=True)
    if use_cold_graph:
        from vllm.config.compilation import CUDAGraphMode
        capture = CudaGraphManager.capture
        @wraps(capture)
        def capture_both(manager, factory, progress_bar_desc="Capturing CUDA graphs"):
            global capture_count
            capture(manager,factory,progress_bar_desc)
            candidates=[d for d in manager.graphs if d.cg_mode==CUDAGraphMode.FULL and d.num_tokens==1]
            if not candidates or manager._max_full_descs_to_capture is not None:
                return
            if len(candidates)!=1 or len(weights)!=80:
                raise RuntimeError('expected a complete hot single-token graph')
            desc=candidates[0]
            descriptors=manager._capture_descs
            hot=manager.graphs.pop(desc)
            manager._capture_descs={CUDAGraphMode.FULL:[desc]}
            manager._qwen_stages={80:hot}
            try:
                for count in range(0,80,8):
                    capture_count=count
                    capture(manager,factory,f'Capturing B1 with {count} packed projections')
                    manager._qwen_stages[count]=manager.graphs.pop(desc)
                print('SWITCH_STAGES_READY',len(manager._qwen_stages),flush=True)
            finally:
                capture_count=80
                manager._capture_descs=descriptors
                manager.graphs[desc]=hot
        CudaGraphManager.capture=capture_both
    @wraps(replay)
    def run_fullgraph(manager,desc):
        global b1_steps
        if desc.num_tokens!=1:
            b1_steps=0
            switch_layout(0)
            return replay(manager,desc)
        b1_steps+=1
        count=8*max(0,min(10,b1_steps-96))
        switch_layout(count)
        if count==80:
            return replay(manager,desc)
        hot=manager.graphs[desc]
        try:
            manager.graphs[desc]=manager._qwen_stages[count]
            return replay(manager,desc)
        finally:
            manager.graphs[desc]=hot
    run_fullgraph._layout_trial = True
    CudaGraphManager.run_fullgraph = run_fullgraph
    run = TritonWNA16Experts.apply
    @wraps(run)
    def eager_or_capture(*args,**kwargs):
        global b1_steps
        b1_steps=0
        if packed_count:
            switch_layout(0)
        return run(*args,**kwargs)
    TritonWNA16Experts.apply = eager_or_capture

@lru_cache(maxsize=None)
def wrap(original):
    def project(x,w,out,sc,ids,pr,routes_per_input,weighted,bn,bk,warps):
        global scratch
        if ids.shape != (1,8):
            return original(x,w,out,sc,ids,pr,routes_per_input,weighted,bn,bk,warps)
        n,k = (2048,512) if weighted else (1024,2048)
        if not (w.shape==(256,n,k//2) and w.dtype==torch.uint8 and w.is_contiguous()
                and sc.shape==(256,n,k//32) and sc.dtype==torch.bfloat16 and sc.is_contiguous()
                and x.shape==(8 if weighted else 1,k) and x.dtype==out.dtype==torch.bfloat16
                and ids.dtype in (torch.int32,torch.int64) and pr.dtype==torch.float32
                and pr.shape==ids.shape and out.numel()==8*n
                and all(t.device==w.device and t.is_contiguous() for t in (x,out,sc,pr,ids))):
            raise RuntimeError('unexpected Qwen4 W4A16 g32 single-token inputs')
        if not torch.cuda.is_current_stream_capturing():
            validate_layout(w)
            if config[n] is None and scratch is None:
                scratch=torch.empty(256*1024*1024,dtype=torch.uint8,device=w.device)
            return original(x,w,out,sc,ids,pr,routes_per_input,weighted,bn,bk,warps)
        pointer=w.data_ptr()
        if pointer not in positions:
            if len(positions)>=80 or capture_count!=80:
                raise RuntimeError('unexpected expert storage during capture')
            positions[pointer]=len(positions)
            weights[pointer]=w
            if len(weights)==80:
                print('SWITCH_CAPTURE_80',flush=True)
        if positions[pointer]>=capture_count:
            return original(x,w,out,sc,ids,pr,routes_per_input,weighted,bn,bk,warps)
        rc=lib.mr_stream(n,int(ids.dtype==torch.int64),31,8,x.data_ptr(),w.data_ptr(),sc.data_ptr(),
                         ids.data_ptr(),pr.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f'packed C++ launch failed, code {rc}')
    return project

install()
