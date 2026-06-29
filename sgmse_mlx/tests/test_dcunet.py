"""Full-model parity test for the MLX DCUNet (DilDCUNet-v2) vs upstream torch.

There is no public DCUNet checkpoint, so parity is structural: every torch
parameter/buffer is randomized to a non-zero value (de-collapsed methodology),
copied into the name-matched MLX model, and both are run in eval mode on the
same complex input.

Asserts:
  1. exact parameter/buffer NAME parity (both directions),
  2. torch <-> MLX output rel err < 5e-3,
  3. genuine input-dependence: two different inputs differ by rel-mag > 0.05.

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_dcunet.py
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.dcunet import DCUNet as TorchDCUNet
from sgmse_mlx.backbones.dcunet import DCUNet as MLXDCUNet


def randomize(torch_module, scale=0.05):
    """De-collapse: set every param to a non-zero value; give BatchNorm real stats."""
    with torch.no_grad():
        for p in torch_module.parameters():
            p.copy_(torch.randn_like(p) * scale)
        for name, b in torch_module.named_buffers():
            if "num_batches_tracked" in name:
                continue
            if "running_var" in name:
                b.copy_(torch.rand_like(b) + 0.5)
            elif "running_mean" in name:
                b.copy_(torch.randn_like(b) * scale)


def copy_weights(torch_module, mlx_module):
    """Copy torch params + buffers into the name-matched MLX module, set eval.

    ConvTranspose2d weight ``(I, O, kH, kW)`` -> ``(O, kH, kW, I)`` via
    transpose(1, 2, 3, 0); Conv2d weight ``(O, I, kH, kW)`` -> ``(O, kH, kW, I)``
    via transpose(0, 2, 3, 1) (distinguished by module type, not ndim); other
    tensors copy unchanged. BatchNorm running stats live in named_buffers().
    """
    convt_weights = set()
    for mod_name, mod in torch_module.named_modules():
        if isinstance(mod, torch.nn.ConvTranspose2d):
            convt_weights.add(f"{mod_name}.weight" if mod_name else "weight")

    weights = []
    for name, p in torch_module.named_parameters():
        a = p.detach().cpu().numpy()
        if name in convt_weights:
            a = a.transpose(1, 2, 3, 0)
        elif a.ndim == 4:
            a = a.transpose(0, 2, 3, 1)
        weights.append((name, mx.array(a)))
    for name, b in torch_module.named_buffers():
        if b is None or "num_batches_tracked" in name:
            continue
        weights.append((name, mx.array(b.detach().cpu().numpy())))

    mlx_module.load_weights(weights, strict=True)
    mlx_module.eval()
    return weights


def name_parity(torch_module, mlx_module):
    torch_names = {n for n, _ in torch_module.named_parameters()}
    torch_names |= {
        n for n, b in torch_module.named_buffers()
        if b is not None and "num_batches_tracked" not in n
    }
    mlx_names = {n for n, _ in tree_flatten(mlx_module.parameters())}
    return torch_names, mlx_names


def main():
    np.random.seed(0)
    torch.manual_seed(0)

    tm = TorchDCUNet().eval()
    mm = MLXDCUNet()
    randomize(tm)

    # --- name parity (both directions) ---
    torch_names, mlx_names = name_parity(tm, mm)
    missing_in_mlx = sorted(torch_names - mlx_names)
    extra_in_mlx = sorted(mlx_names - torch_names)
    names_match = not missing_in_mlx and not extra_in_mlx
    print(f"name parity: {'OK' if names_match else 'MISMATCH'} "
          f"({len(torch_names)} torch names, {len(mlx_names)} mlx names)")
    if not names_match:
        print("  missing in mlx:", missing_in_mlx[:10])
        print("  extra in mlx:", extra_in_mlx[:10])

    copy_weights(tm, mm)

    n_leaves = len(tree_flatten(mm.parameters()))
    n_scalars = sum(int(np.prod(v.shape)) for _, v in tree_flatten(mm.parameters()))
    n_torch_trainable = sum(p.numel() for p in tm.parameters())
    print(f"param count: {n_leaves} leaves, {n_scalars} mlx scalars "
          f"({n_torch_trainable} torch trainable + BatchNorm running stats)")

    # --- forward parity on a valid input (F-1 divisible by 8; T exercises ---
    # --- time-pad on input and crop on output: 20 -> 21 -> 20) ---
    B, F, T = 2, 97, 20
    spec = (np.random.randn(B, 2, F, T) + 1j * np.random.randn(B, 2, F, T)).astype(np.complex64)
    spec2 = (np.random.randn(B, 2, F, T) + 1j * np.random.randn(B, 2, F, T)).astype(np.complex64)
    t = np.random.rand(B).astype(np.float32)

    with torch.no_grad():
        t_out = tm(torch.from_numpy(spec), torch.from_numpy(t)).detach().cpu().numpy()
    m_out = np.array(mm(mx.array(spec), mx.array(t)))
    m_out2 = np.array(mm(mx.array(spec2), mx.array(t)))

    assert m_out.shape == t_out.shape, (m_out.shape, t_out.shape)
    abs_err = float(np.max(np.abs(m_out - t_out)))
    rel = abs_err / (float(np.max(np.abs(t_out))) + 1e-8)
    dep = float(np.max(np.abs(m_out - m_out2)) / (np.max(np.abs(m_out2)) + 1e-8))

    print(f"out shape: {m_out.shape}")
    print(f"full_model_rel_err: {rel:.3e} (abs {abs_err:.3e})")
    print(f"input_dependence: {dep:.3f}")

    ok = names_match and rel < 5e-3 and dep > 0.05
    print("-" * 70)
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
