"""Convert an SGMSE PyTorch-Lightning .ckpt into MLX weights + inference config.

Mirrors what upstream ``sgmse`` inference does: it uses the EMA *shadow*
parameters (``ck['ema']['shadow_params']``), not the raw training params in
``state_dict``. Each ``dnn.`` weight is renamed (prefix stripped) and, for 4-D
conv kernels, transposed from torch OIHW to MLX OHWI ``(0, 2, 3, 1)``; all other
tensors are copied unchanged. The result is written as a safetensors file plus a
JSON config carrying the SDE/STFT hyper-parameters needed for inference.

Scope: the published checkpoints (ncsnpp / ncsnpp_48k / ncsnpp_v2) use only
Conv2d weights and have no buffers, which this converter handles. DCUNet would
additionally need the ConvTranspose2d transpose ``(1, 2, 3, 0)`` and its
ComplexBatchNorm running-stat buffers; it has no public checkpoint, and the
param/buffer count assert below refuses such a checkpoint rather than mis-convert.

Run in the torch/parity env (needs ``torch`` and ``mlx``).
"""
import argparse
import json

import numpy as np
import torch
import mlx.core as mx


def torch_to_mlx(tensor):
    """torch param -> mlx.array, applying the conv OIHW->OHWI transpose for 4-D."""
    w = tensor.detach().cpu().numpy()
    if w.ndim == 4:
        w = w.transpose(0, 2, 3, 1)
    return mx.array(w)


def extract_dnn_names(state_dict):
    """Ordered ``dnn.`` keys with the prefix stripped (EMA shadow order)."""
    return [k[len("dnn."):] for k in state_dict if k.startswith("dnn.")]


def build_config(hp, sr_override=None):
    """Inference config from ckpt hyper_parameters.

    The checkpoint does not reliably record the sample rate (hp['sr'] is often
    None even for 48 kHz models), so callers can pass sr_override (e.g. 48000
    for the EARS-WHAM / EARS-Reverb 48 kHz checkpoints).
    """
    sde = hp["sde"]
    if sde == "ouve":
        sde_kwargs = {"theta": hp["theta"], "sigma_min": hp["sigma_min"],
                      "sigma_max": hp["sigma_max"], "N": 30}
    elif sde == "sbve":
        sde_kwargs = {"k": hp["k"], "c": hp["c"], "N": 50}
    else:
        raise ValueError(f"unsupported sde for conversion: {sde}")

    return {
        "backbone": hp["backbone"],
        "sde": sde,
        "sde_kwargs": sde_kwargs,
        "t_eps": hp["t_eps"],
        "sr": sr_override or hp.get("sr") or 16000,
        "n_fft": hp["n_fft"],
        "hop_length": hp["hop_length"],
        "window": hp.get("window", "hann"),
        "spec_factor": hp["spec_factor"],
        "spec_abs_exponent": hp["spec_abs_exponent"],
        "transform_type": hp["transform_type"],
        "normalize": hp["normalize"],
        "num_frames": hp["num_frames"],
        # ncsnpp_v2 / data-prediction params (ignored by the 'ncsnpp' score path);
        # c_in/c_out/c_skip are compared as strings in model.py.
        "loss_type": hp.get("loss_type", "score_matching"),
        "network_scaling": hp.get("network_scaling"),
        "c_in": str(hp.get("c_in", "1")),
        "c_out": str(hp.get("c_out", "1")),
        "c_skip": str(hp.get("c_skip", "0")),
        "sigma_data": hp.get("sigma_data", 0.1),
    }


def convert(ckpt_path, out_weights, out_config, sr_override=None):
    """Convert ckpt -> (weights dict, config dict, loaded ckpt)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ck["state_dict"]
    dnn_names = extract_dnn_names(state_dict)
    shadow = ck["ema"]["shadow_params"]
    assert len(dnn_names) == len(shadow), (
        f"dnn state_dict keys ({len(dnn_names)}) != ema shadow_params ({len(shadow)}). "
        "The shadow params cover nn.Parameters only; a mismatch means the backbone has "
        "registered buffers (e.g. DCUNet's ComplexBatchNorm), which this converter does "
        "not support."
    )

    weights = {}
    for i, name in enumerate(dnn_names):
        ema = shadow[i]
        raw_shape = state_dict["dnn." + name].shape
        assert tuple(raw_shape) == tuple(ema.shape), \
            f"shape mismatch at {name}: state_dict {tuple(raw_shape)} vs ema {tuple(ema.shape)}"
        weights[name] = torch_to_mlx(ema)

    mx.save_safetensors(out_weights, weights)

    config = build_config(dict(ck["hyper_parameters"]), sr_override=sr_override)
    with open(out_config, "w") as f:
        json.dump(config, f, indent=2)

    return weights, config, ck


def validate_strict_load(out_weights, config):
    """Build the config's MLX backbone and strict-load the safetensors into it."""
    from sgmse_mlx.backbones.shared import BackboneRegistry

    model = BackboneRegistry.get_by_name(config["backbone"])()
    weights = mx.load(out_weights)
    model.load_weights(list(weights.items()), strict=True)
    return True


def check_used_ema(ck, dnn_names):
    """Confirm at least one EMA shadow param differs from its raw state_dict param.

    Returns (used_ema, n_differing). If nothing differs, EMA == raw, which is
    suspicious and reported to the caller.
    """
    state_dict = ck["state_dict"]
    shadow = ck["ema"]["shadow_params"]
    n_differing = 0
    for i, name in enumerate(dnn_names):
        raw = state_dict["dnn." + name].detach().cpu().numpy()
        ema = shadow[i].detach().cpu().numpy()
        if not np.array_equal(raw, ema):
            n_differing += 1
    return n_differing > 0, n_differing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="Path to PyTorch-Lightning .ckpt")
    ap.add_argument("--out-weights", required=True, help="Output .safetensors path")
    ap.add_argument("--out-config", required=True, help="Output .config.json path")
    ap.add_argument("--sr", type=int, default=None,
                    help="Sample rate override (use 48000 for the 48 kHz EARS checkpoints)")
    args = ap.parse_args()

    weights, config, ck = convert(args.ckpt, args.out_weights, args.out_config, sr_override=args.sr)
    dnn_names = extract_dnn_names(ck["state_dict"])

    loaded = validate_strict_load(args.out_weights, config)
    used_ema, n_differing = check_used_ema(ck, dnn_names)

    print(f"converted {len(weights)} weights")
    print(f"weights -> {args.out_weights}")
    print(f"config  -> {args.out_config}")
    print(f"loads_into_backbone_strict ({config['backbone']}) = {loaded}")
    print(f"used_ema_not_raw = {used_ema} ({n_differing}/{len(dnn_names)} params differ from raw)")
    print("config:")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
