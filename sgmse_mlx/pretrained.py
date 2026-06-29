"""Resolve a named pretrained model to converted MLX artifacts, with caching.

``ensure_model("vb-demand")`` returns ``(weights_path, config_path)``, downloading
the checkpoint and converting it on first use, then caching the result so later
calls (and all inference) need no network and no PyTorch.

Conversion reads a PyTorch ``.ckpt``/``.pt`` and therefore needs torch installed;
it is imported lazily, so a cache hit never imports torch. Cache dir defaults to
``~/.cache/sgmse_mlx`` (override with ``$SGMSE_CACHE`` or the ``cache_dir`` arg).
"""
import os

DEFAULT_CACHE = os.path.expanduser(os.environ.get("SGMSE_CACHE", "~/.cache/sgmse_mlx"))


def ensure_model(name, cache_dir=None):
    from sgmse_mlx.download import MODELS, download

    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'. choices: {', '.join(MODELS)}")

    cache = cache_dir or DEFAULT_CACHE
    os.makedirs(cache, exist_ok=True)
    weights = os.path.join(cache, f"{name}.safetensors")
    config = os.path.join(cache, f"{name}.config.json")
    if os.path.exists(weights) and os.path.exists(config):
        return weights, config  # cache hit: no torch, no network

    _, _, _backbone, sr, filename = MODELS[name]
    ckpt = os.path.join(cache, filename)
    if not os.path.exists(ckpt):
        download(name, cache)

    try:
        from sgmse_mlx.convert import convert  # lazy: imports torch
    except ImportError as e:
        raise RuntimeError(
            f"Converting '{name}' on first use needs PyTorch. Install the conversion "
            "deps (e.g. `uv pip install torch pytorch-lightning torchaudio`) and ensure "
            "the upstream `sgmse` package is importable, or run `python -m sgmse_mlx.convert` "
            "in your torch env and pass the resulting --weights/--config explicitly."
        ) from e

    convert(ckpt, weights, config, sr_override=(sr if sr != 16000 else None))
    return weights, config
