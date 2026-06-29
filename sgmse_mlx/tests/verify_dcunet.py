"""Independent adversarial verification of the MLX DCUNet (DilDCUNet-v2) port.

Written from scratch (does not import the implementer's test helpers). Builds the
upstream torch DCUNet and the MLX DCUNet, de-collapses every torch param/buffer
to a non-zero value, copies them into the name-matched MLX model with an
independently-written module-type-aware transpose helper, and compares full-model
output on fresh random inputs (seed differs from the implementer's test).

Checks:
  1. exact param/buffer NAME parity (both directions),
  2. torch <-> MLX full-model rel err < 5e-3 on the SGMSE-default input,
  3. genuine input-dependence: two different inputs differ by rel-mag > 0.05,
  4. complex64 output and exact shape,
  5. at least one alternate input shape (no-pad and pad branches of fix_input_dims),
  6. an isolated ComplexConvTranspose2d probe of output_size / output_padding
     shape+value handling against upstream.

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/verify_dcunet.py
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.dcunet import DCUNet as TorchDCUNet
from sgmse.backbones.shared import ComplexConvTranspose2d as TorchComplexConvT
from sgmse_mlx.backbones.dcunet import DCUNet as MLXDCUNet
from sgmse_mlx.backbones.complex_layers import ComplexConvTranspose2d as MLXComplexConvT


def decollapse_torch(module, scale=0.05, seed=1234):
    """Set every param + relevant buffer to a non-zero value (in place)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
        for name, b in module.named_buffers():
            if "num_batches_tracked" in name:
                continue
            if "running_var" in name:
                b.copy_(torch.rand(b.shape, generator=g) + 0.5)  # keep variance positive
            elif "running_mean" in name:
                b.copy_(torch.randn(b.shape, generator=g) * scale)


def transpose_for_mlx(name, arr, convt_weight_names):
    """torch -> mlx weight layout. Distinguish ConvT (1,2,3,0) vs Conv (0,2,3,1) by name."""
    if name in convt_weight_names:
        return arr.transpose(1, 2, 3, 0)
    if arr.ndim == 4:
        return arr.transpose(0, 2, 3, 1)
    return arr


def convt_weight_name_set(module):
    """Names of weights that belong to torch.nn.ConvTranspose2d submodules."""
    names = set()
    for mod_name, mod in module.named_modules():
        if isinstance(mod, torch.nn.ConvTranspose2d):
            names.add(f"{mod_name}.weight" if mod_name else "weight")
    return names


def copy_into_mlx(torch_module, mlx_module):
    """Independent copier: returns the list of (name, mx.array) actually loaded."""
    convt = convt_weight_name_set(torch_module)
    loaded = []
    for name, p in torch_module.named_parameters():
        a = p.detach().cpu().numpy()
        loaded.append((name, mx.array(transpose_for_mlx(name, a, convt))))
    for name, b in torch_module.named_buffers():
        if b is None or "num_batches_tracked" in name:
            continue
        loaded.append((name, mx.array(b.detach().cpu().numpy())))
    mlx_module.load_weights(loaded, strict=True)
    mlx_module.eval()
    return loaded


def torch_name_set(module):
    names = {n for n, _ in module.named_parameters()}
    names |= {n for n, b in module.named_buffers()
              if b is not None and "num_batches_tracked" not in n}
    return names


def mlx_name_set(module):
    return {n for n, _ in tree_flatten(module.parameters())}


def relerr(a, b):
    return float(np.max(np.abs(a - b))) / (float(np.max(np.abs(b))) + 1e-8)


def run_pair(tm, mm, spec, t):
    with torch.no_grad():
        to = tm(torch.from_numpy(spec), torch.from_numpy(t)).detach().cpu().numpy()
    mo = mm(mx.array(spec), mx.array(t))
    return to, mo


def make_spec(B, F, T, rng):
    return (rng.standard_normal((B, 2, F, T)) + 1j * rng.standard_normal((B, 2, F, T))).astype(np.complex64)


def probe_convtranspose():
    """Isolated probe: decoder-0 config ConvT, compare shape+values to torch across
    output_size values (spanning valid output_padding) and the no-output_size path."""
    torch.manual_seed(7)
    cfg = dict(stride=(2, 2), padding=(2, 2), dilation=(8, 1), output_padding=(0, 0))
    in_ch, out_ch, k = 256, 128, (4, 4)
    tconv = TorchComplexConvT(in_ch, out_ch, k, bias=False, **cfg).eval()
    with torch.no_grad():
        for p in tconv.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    mconv = MLXComplexConvT(in_ch, out_ch, k, cfg["stride"], cfg["padding"],
                            cfg["output_padding"], dilation=cfg["dilation"], bias=False)
    convt = convt_weight_name_set(tconv)
    loaded = [(n, mx.array(transpose_for_mlx(n, p.detach().cpu().numpy(), convt)))
              for n, p in tconv.named_parameters()]
    mconv.load_weights(loaded, strict=True)
    mconv.eval()

    in_h, in_w = 8, 8
    x = (np.random.randn(1, in_ch, in_h, in_w)
         + 1j * np.random.randn(1, in_ch, in_h, in_w)).astype(np.complex64)
    xt = torch.from_numpy(x)
    xm = mx.array(x)

    # min_size per axis -> valid output_size in [min, min+stride-1]
    min_h = (in_h - 1) * 2 - 2 * 2 + 8 * 3 + 1   # = 35
    min_w = (in_w - 1) * 2 - 2 * 2 + 1 * 3 + 1   # = 14
    cases = [None,
             (min_h, min_w), (min_h + 1, min_w), (min_h, min_w + 1), (min_h + 1, min_w + 1)]
    results = []
    for oc in cases:
        if oc is None:
            with torch.no_grad():
                ot = tconv(xt).detach().cpu().numpy()
            om = np.array(mconv(xm))
            label = "default"
        else:
            osz = (1, out_ch, oc[0], oc[1])
            with torch.no_grad():
                ot = tconv(xt, output_size=osz).detach().cpu().numpy()
            om = np.array(mconv(xm, output_size=osz))
            label = str(oc)
        results.append((label, ot.shape, om.shape, ot.shape == om.shape, relerr(om, ot)))
    return results


def main():
    rng = np.random.default_rng(20260628)  # seed differs from implementer's test
    discrepancies = []

    tm = TorchDCUNet().eval()
    mm = MLXDCUNet()
    decollapse_torch(tm)

    # ---- name parity (both directions) ----
    tnames, mnames = torch_name_set(tm), mlx_name_set(mm)
    missing = sorted(tnames - mnames)
    extra = sorted(mnames - tnames)
    name_ok = not missing and not extra
    print(f"name parity: {'OK' if name_ok else 'MISMATCH'} "
          f"(torch {len(tnames)} / mlx {len(mnames)})")
    if missing:
        discrepancies.append(f"names missing in MLX: {missing[:8]}")
        print("  missing in mlx:", missing[:8])
    if extra:
        discrepancies.append(f"extra names in MLX: {extra[:8]}")
        print("  extra in mlx:", extra[:8])

    loaded = copy_into_mlx(tm, mm)
    n_torch = len(tnames)
    if len(loaded) != n_torch:
        discrepancies.append(f"copied {len(loaded)} tensors but torch has {n_torch} named params+buffers")

    # ---- main forward parity (SGMSE-default-ish; pad branch 20->21->20) ----
    B, F, T = 2, 97, 20
    spec = make_spec(B, F, T, rng)
    spec_b = make_spec(B, F, T, rng)
    t = rng.random(B).astype(np.float32)

    to, mo = run_pair(tm, mm, spec, t)
    mo_np = np.array(mo)
    _, mo_b = run_pair(tm, mm, spec_b, t)
    mo_b_np = np.array(mo_b)

    shape_ok = mo_np.shape == to.shape == (B, 1, F, T)
    if not shape_ok:
        discrepancies.append(f"main shape mismatch mlx={mo_np.shape} torch={to.shape} expected={(B,1,F,T)}")
    dtype_ok = mo.dtype == mx.complex64
    if not dtype_ok:
        discrepancies.append(f"mlx output dtype {mo.dtype} != complex64")

    full_rel = relerr(mo_np, to)
    dep = relerr(mo_np, mo_b_np)  # two different inputs, same t
    print(f"out shape: mlx={mo_np.shape} torch={to.shape} dtype={mo.dtype}")
    print(f"full_model_rel_err: {full_rel:.3e}")
    print(f"input_dependence:   {dep:.3f}")

    # ---- alternate input shapes (no-pad branch + a different pad residual) ----
    alt_results = []
    for (aF, aT, note) in [(105, 21, "no-pad (21-1)%4==0"), (97, 8, "pad 8->9")]:
        s = make_spec(B, aF, aT, rng)
        tt = rng.random(B).astype(np.float32)
        ato, amo = run_pair(tm, mm, s, tt)
        amo_np = np.array(amo)
        ok_shape = amo_np.shape == ato.shape == (B, 1, aF, aT)
        rel = relerr(amo_np, ato)
        alt_results.append((aF, aT, note, amo_np.shape, ato.shape, ok_shape, rel))
        print(f"alt F={aF} T={aT} ({note}): mlx={amo_np.shape} torch={ato.shape} rel={rel:.3e}")
        if not ok_shape:
            discrepancies.append(f"alt shape mismatch F={aF} T={aT}: mlx={amo_np.shape} torch={ato.shape}")
        if rel >= 5e-3:
            discrepancies.append(f"alt rel err too high F={aF} T={aT}: {rel:.3e}")

    # ---- isolated ConvTranspose output_size / output_padding probe ----
    print("ConvTranspose probe (decoder-0 cfg: stride2, pad2, dil(8,1), k4):")
    convt_ok = True
    for label, ts, ms, sok, rel in probe_convtranspose():
        flag = "OK" if (sok and rel < 5e-3) else "BAD"
        print(f"  output_size={label:>10}: torch{ts} mlx{ms} shape={'=' if sok else 'X'} rel={rel:.3e} [{flag}]")
        if not (sok and rel < 5e-3):
            convt_ok = False
            discrepancies.append(f"ConvT probe output_size={label}: shape_ok={sok} rel={rel:.3e}")

    alt_ok = all(r[5] and r[6] < 5e-3 for r in alt_results)
    verdict = (name_ok and shape_ok and dtype_ok and full_rel < 5e-3
               and dep > 0.05 and alt_ok and convt_ok)
    print("-" * 72)
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    print(f"  name_parity={name_ok} full_rel<5e-3={full_rel < 5e-3} "
          f"dep>0.05={dep > 0.05} alt_ok={alt_ok} convt_ok={convt_ok}")
    if discrepancies:
        print("DISCREPANCIES:")
        for d in discrepancies:
            print("  -", d)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
