from transformers import PretrainedConfig


class Qwen4ArmTextConfig(PretrainedConfig):
    model_type = "qwen4_exp"

    def __init__(self, text_config=None, **kwargs):
        if text_config:
            source = dict(text_config)
            for key in (
                "model_type",
                "architectures",
                "layer_types",
                "rope_parameters",
                "mtp",
                "_name_or_path",
            ):
                source.pop(key, None)
            # The native loader handles mixed GPTQ + Smooth from the original config.
            for key in (
                "quantization_config",
                "vision_config",
                "flagos_input_smoothing",
            ):
                kwargs.pop(key, None)
            kwargs.update(source)
            kwargs["architectures"] = ["Qwen4ArmForCausalLM"]
        super().__init__(**kwargs)


def register_qwen4_arm():
    from pathlib import Path

    from transformers import AutoConfig

    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.models import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    @register_model_loader("fl_qwen4_local")
    class Qwen4LocalLoader(BaseModelLoader):
        def download_model(self, model_config):
            if not (
                Path(model_config.model) / "model.safetensors.index.json"
            ).is_file():
                raise ValueError("Qwen4 Arm requires a local indexed checkpoint")

        def load_weights(self, model, model_config):
            model.load_packed_weights()

    register_quantization_config(Qwen4ArmSmoothConfig.get_name())(Qwen4ArmSmoothConfig)
    _CONFIG_REGISTRY["qwen4_exp"] = Qwen4ArmTextConfig
    AutoConfig.register("qwen4_exp", Qwen4ArmTextConfig, exist_ok=True)
    ModelRegistry.register_model(
        "Qwen4ArmForCausalLM", "vllm_fl.models.qwen4_arm:Qwen4ArmForCausalLM"
    )


from vllm.model_executor.layers.quantization.base_config import QuantizationConfig


class Qwen4ArmSmoothConfig(QuantizationConfig):
    @classmethod
    def get_name(cls):
        return "fl_qwen4_smooth_a8"

    def get_supported_act_dtypes(self):
        import torch

        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        if (
            config.get("provider") != "flagos-compressor"
            or config.get("desc_act")
            or not config.get("sym")
        ):
            raise ValueError("Unsupported GPTQ parameters for Qwen4 Arm")
        return cls()

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            isinstance(hf_config, Qwen4ArmTextConfig)
            and hf_quant_cfg.get("provider") == "flagos-compressor"
            and hf_quant_cfg.get("quant_method") == "gptq"
            and user_quant in (None, cls.get_name())
        ):
            return cls.get_name()
        return None

    def get_quant_method(self, layer, prefix):
        # Quantized projections are constructed explicitly by the plugin's indexed loader.
        return None
