"""Independent adversarial parity check: torch NCSNpp_v2 vs MLX NCSNpp_v2.

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/verify_ncsnpp_v2.py

Written from scratch (own transpose helper, own name-parity check both ways,
own random inputs + edge cases). Does NOT import or reuse the implementer's
test. verdict: name parity (exact set match both directions) AND rel_err < 5e-3
on every probe, plus complex64 output of the right shape.
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.ncsnpp_v2 import NCSNpp_v2 as TorchNCSNpp_v2
from sgmse_mlx.backbones.ncsnpp_v2 import NCSNpp_v2 as MLXNCSNpp_v2


def torch_to_mlx(name, p):
    """Own transpose helper: torch conv weight (O,I,kH,kW) -> mlx (O,kH,kW,I)."""
    a = p.detach().cpu().numpy()
    if a.ndim == 4:
        a = np.transpose(a, (0, 2, 3, 1))
    return mx.array(a)


def derandomize_zeroed_params(t_model, seed=314):
    """Defeat the init_scale=0 output collapse.

    With the default SGMSE config init_scale=0.0, every resblock's 2nd conv
    (Conv_1.weight), every attention output projection (NIN_3.W), and the
    progressive output-skip convs are zero-initialized, plus all GroupNorm /
    Dense / Conv biases are zero. The net then collapses to a near-constant
    output_layer.bias, so a random-init parity test never exercises the
    input-dependent path. Fill every near-zero param with modest non-zero
    values in the torch model; these get copied to MLX so both frameworks
    compute the SAME (now non-trivial) function.
    """
    g = torch.Generator().manual_seed(seed)
    n_fixed = 0
    with torch.no_grad():
        for _, p in t_model.named_parameters():
            if float(p.abs().mean()) < 1e-6:
                std = 0.05 if p.ndim == 1 else 0.03
                p.copy_(torch.randn(p.shape, generator=g) * std)
                n_fixed += 1
    return n_fixed


def check_name_parity(t_model, m_model):
    torch_names = set(n for n, _ in t_model.named_parameters())
    mlx_names = set(n for n, _ in tree_flatten(m_model.parameters()))
    only_torch = sorted(torch_names - mlx_names)
    only_mlx = sorted(mlx_names - torch_names)
    parity = (torch_names == mlx_names)
    return parity, torch_names, mlx_names, only_torch, only_mlx


def run_probe(label, t_model, m_model, B, F, T, t_values, seed):
    rng = np.random.default_rng(seed)
    x_np = (rng.standard_normal((B, 1, F, T)) + 1j * rng.standard_normal((B, 1, F, T))).astype(np.complex64)
    y_np = (rng.standard_normal((B, 1, F, T)) + 1j * rng.standard_normal((B, 1, F, T))).astype(np.complex64)
    t_np = np.asarray(t_values, dtype=np.float32)
    assert t_np.shape == (B,), (t_np.shape, B)

    with torch.no_grad():
        t_out = t_model(torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(t_np))
    m_out = m_model(mx.array(x_np), mx.array(y_np), mx.array(t_np))
    mx.eval(m_out)

    t_out_np = t_out.detach().cpu().numpy()
    m_out_np = np.array(m_out)

    shape_ok = (t_out_np.shape == m_out_np.shape == (B, 1, F, T))
    # MLX complex is complex64; torch view_as_complex of float32 -> complex64.
    dtype_ok = (m_out_np.dtype == np.complex64) and (t_out_np.dtype == np.complex64)

    diff = np.abs(t_out_np - m_out_np)
    max_abs_err = float(diff.max())
    output_rms = float(np.sqrt(np.mean(np.abs(t_out_np) ** 2)))
    rel_err = max_abs_err / output_rms if output_rms > 0 else float("inf")
    # spatial std of the torch output: ~0 means a collapsed (input-independent)
    # output; large means the forward path is genuinely exercised.
    spatial_std = float(np.std(t_out_np.real))

    print(f"[{label}] B={B} F={F} T={T} t={list(t_values)}")
    print(f"    out shape torch={t_out_np.shape} mlx={m_out_np.shape}  shape_ok={shape_ok}")
    print(f"    out dtype torch={t_out_np.dtype} mlx={m_out_np.dtype}  dtype_ok={dtype_ok}")
    print(f"    spatial_std(real)={spatial_std:.3e}  rms={output_rms:.3e}")
    print(f"    max_abs_err={max_abs_err:.3e}  rel_err={rel_err:.3e} (gate <5e-3)")
    ok = shape_ok and dtype_ok and rel_err < 5e-3
    print(f"    probe_ok={ok}")
    return ok, rel_err, t_out_np


def main():
    torch.manual_seed(7)
    np.random.seed(7)

    t_model = TorchNCSNpp_v2().eval()
    m_model = MLXNCSNpp_v2()

    parity, torch_names, mlx_names, only_torch, only_mlx = check_name_parity(t_model, m_model)
    print(f"torch params: {len(torch_names)}  mlx params: {len(mlx_names)}  name_parity={parity}")
    if not parity:
        print(f"  only in torch ({len(only_torch)}): {only_torch[:30]}")
        print(f"  only in mlx   ({len(only_mlx)}): {only_mlx[:30]}")

    n_params = sum(int(np.prod(tuple(p.shape))) for _, p in t_model.named_parameters())
    print(f"param count: {n_params/1e6:.2f}M ({len(torch_names)} tensors)")

    # Defeat the init_scale=0 output collapse so the full path is exercised.
    n_fixed = derandomize_zeroed_params(t_model)
    print(f"de-randomized {n_fixed} near-zero params to make output input-dependent")

    weights = [(n, torch_to_mlx(n, p)) for n, p in t_model.named_parameters()]
    m_model.load_weights(weights, strict=True)
    m_model.eval()

    probes = []
    # main probe: fresh seed, T=64
    probes.append(run_probe("main", t_model, m_model, B=1, F=256, T=64, t_values=[0.5], seed=1234))
    # edge 1: different T multiple of 64
    probes.append(run_probe("edge-T128", t_model, m_model, B=1, F=256, T=128, t_values=[0.1], seed=99))
    # edge 2: different t value, very small
    probes.append(run_probe("edge-t0.03", t_model, m_model, B=1, F=256, T=64, t_values=[0.03], seed=2024))
    # edge 3: batch B=2 with per-sample different t, and T=192
    probes.append(run_probe("edge-batch", t_model, m_model, B=2, F=256, T=192, t_values=[0.03, 0.97], seed=55))

    all_probes_ok = all(ok for ok, _, _ in probes)
    worst_rel = max(re for _, re, _ in probes)

    # Sanity: outputs must actually depend on input/t (not collapsed to a bias).
    o_main = probes[0][2]
    o_t = probes[2][2]            # same T=64 but different seed + different t
    input_sensitivity = float(np.abs(o_main - o_t).max())
    not_collapsed = input_sensitivity > 1e-2
    print("-" * 60)
    print(f"input_sensitivity(max|main-edge_t|)={input_sensitivity:.3e}  not_collapsed={not_collapsed}")

    verdict = parity and all_probes_ok and not_collapsed
    print(f"name_parity={parity}  all_probes_ok={all_probes_ok}  worst_rel_err={worst_rel:.3e}")
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
