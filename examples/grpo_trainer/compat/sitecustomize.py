"""Per-run compatibility shims for the Qwen3-VL-MoE VeOmni smoke tests."""

import importlib.util
import os


_hide_optional_ep = os.environ.get("VERL_HIDE_OPTIONAL_EP_PACKAGES", "pplx_kernels,deep_ep,mori")
_hidden_modules = {name.strip() for name in _hide_optional_ep.split(",") if name.strip()}
if _hidden_modules:
    _orig_find_spec = importlib.util.find_spec

    def _find_spec_without_broken_ep_packages(name, *args, **kwargs):
        if any(name == hidden or name.startswith(hidden + ".") for hidden in _hidden_modules):
            return None
        return _orig_find_spec(name, *args, **kwargs)

    importlib.util.find_spec = _find_spec_without_broken_ep_packages


try:
    from transformers import AutoConfig

    _orig_auto_config_from_pretrained = AutoConfig.from_pretrained

    def _from_pretrained_with_qwen3_vl_moe_tie_fallback(*args, **kwargs):
        cfg = _orig_auto_config_from_pretrained(*args, **kwargs)
        text_config = getattr(cfg, "text_config", None)
        if text_config is not None and not hasattr(text_config, "tie_word_embeddings"):
            setattr(text_config, "tie_word_embeddings", getattr(cfg, "tie_word_embeddings", False))
        return cfg

    AutoConfig.from_pretrained = _from_pretrained_with_qwen3_vl_moe_tie_fallback
except Exception:
    pass
