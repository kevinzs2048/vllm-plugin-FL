"""Narrow native B1 W4 dispatcher for the MR-V100 experiment."""
import ctypes
import json
import os
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
lib = ctypes.CDLL(str(root/'libmr100.so'))
ptr = ctypes.c_void_p
lib.mr100_w4.argtypes = [ctypes.c_int]*3 + [ptr]*7
lib.mr100_w4.restype = ctypes.c_int

def native(x,w,out,scales,ids,prob,n,cfg):
    stream = torch.cuda.current_stream(x.device)
    rc = lib.mr100_w4(n, int(ids.dtype==torch.int64), cfg, x.data_ptr(), w.data_ptr(),
                      scales.data_ptr(), ids.data_ptr(), prob.data_ptr(), out.data_ptr(), stream.cuda_stream)
    if rc: raise RuntimeError(f'COREX W4 launch error {rc}')

def make_project(fallback):
    configs=json.loads((root/'selection.json').read_text())
    logged=set()
    def project(x,w,out,scales,ids,weights,routes_per_input,weighted,bn,bk,warps):
        n,k=(2048,512) if weighted else (1024,2048)
        if (ids.shape==weights.shape==(1,8) and ids.dtype in (torch.int32,torch.int64)
                and weights.dtype==torch.float32 and x.shape==(8 if weighted else 1,k)
                and w.shape==(256,n,k//2) and scales.shape==(256,n,k//32)
                and routes_per_input==(1 if weighted else 8) and w.dtype==torch.uint8
                and out.numel()==8*n and x.dtype==out.dtype==scales.dtype==torch.bfloat16
                and x.device==w.device==out.device==scales.device==ids.device==weights.device
                and all(a.is_contiguous() for a in (x,w,out,scales,ids,weights)) and w.data_ptr()%16==0):
            native(x,w,out,scales,ids,weights,n,configs[str(n)])
            if n not in logged:
                print(f'MR100_NATIVE_W4 n={n} cfg={configs[str(n)]} ids={ids.dtype}',flush=True)
                logged.add(n)
            return
        return fallback(x,w,out,scales,ids,weights,routes_per_input,weighted,bn,bk,warps)
    return project
