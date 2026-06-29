"""Independent adversarial parity check: torch NCSNpp_48k vs MLX NCSNpp_48k.

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/verify_ncsnpp_48k.py

Written from scratch (does NOT import the implementer's test). Builds the
upstream torch model with random init, builds the MLX port, copies every torch
parameter into MLX by name with an independent ndim-based transpose, asserts the
parameter-name sets are equal in BOTH directions, then compares forward outputs
on several fresh random inputs (varying T and t). verdict = rel_err < 5e-3 on
every case AND exact name parity AND complex64 output of the right shape.
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.ncsnpp_48k import NCSNpp_48k as TorchModel
from sgmse_mlx.backbones.ncsnpp_48k import NCSNpp_48k as MLXModel


def torch_to_mlx(name, t):
    """Independent transpose helper: 4D conv weight (O,I,kH,kW)->(O,kH,kW,I)."""
    a = t.detach().cpu().numpy()
    if a.ndim == 4:
        a = np.transpose(a, (0, 2, 3, 1))
    return mx.array(a)


def check_name_parity():
    t_model = TorchModel().eval()
    m_model = MLXModel()

    torch_named = list(t_model.named_parameters())
    torch_names = set(n for n, _ in torch_named)
    mlx_names = set(n for n, _ in tree_flatten(m_model.parameters()))

    missing = torch_names - mlx_names  # present in torch, absent in mlx
    extra = mlx_names - torch_names    # present in mlx, absent in torch
    name_parity = (torch_names == mlx_names)

    print(f"torch params: {len(torch_names)}  mlx params: {len(mlx_names)}")
    print(f"name_parity (exact set both ways): {name_parity}")
    if missing:
        print(f"  missing in mlx ({len(missing)}): {sorted(missing)[:30]}")
    if extra:
        print(f"  extra in mlx ({len(extra)}): {sorted(extra)[:30]}")

    n_params = sum(int(np.prod(p.shape)) for _, p in torch_named)
    print(f"param count: {n_params/1e6:.2f}M ({len(torch_named)} tensors)")

    return t_model, m_model, torch_named, name_parity


def load_and_compare(t_model, m_model, torch_named):
    weights = [(n, torch_to_mlx(n, p)) for n, p in torch_named]
    m_model.load_weights(weights, strict=True)
    m_model.eval()

    # (description, F, T, t_value, batch)
    cases = [
        ("baseline F=256 T=64 t=0.5 B=1", 256, 64, 0.5, 1),
        ("T=128 t=0.137 B=1",            256, 128, 0.137, 1),
        ("T=192 t=2.5 B=2",              256, 192, 2.5, 2),
        ("F=192 T=64 t=0.011 B=1",       192, 64, 0.011, 1),
    ]

    results = []
    for desc, F, T, tval, B in cases:
        rng = np.random.default_rng(abs(hash(desc)) % (2**32))
        x_np = (rng.standard_normal((B, 2, F, T))
                + 1j * rng.standard_normal((B, 2, F, T))).astype(np.complex64)
        tc_np = (np.ones(B) * tval).astype(np.float32)

        with torch.no_grad():
            t_out = t_model(torch.from_numpy(x_np), torch.from_numpy(tc_np))
        m_out = m_model(mx.array(x_np), mx.array(tc_np))
        mx.eval(m_out)

        t_out_np = t_out.detach().cpu().numpy()
        m_out_np = np.array(m_out)

        shape_ok = (t_out_np.shape == m_out_np.shape == (B, 1, F, T))
        dtype_ok = (m_out.dtype == mx.complex64)

        diff = np.abs(t_out_np - m_out_np)
        max_abs_err = float(diff.max())
        output_rms = float(np.sqrt(np.mean(np.abs(t_out_np) ** 2)))
        rel_err = max_abs_err / output_rms if output_rms > 0 else float("inf")

        ok = shape_ok and dtype_ok and rel_err < 5e-3
        results.append((desc, rel_err, max_abs_err, output_rms,
                        t_out_np.shape, m_out_np.shape, str(m_out.dtype),
                        shape_ok, dtype_ok, ok))
        print(f"\n[{desc}]")
        print(f"  torch shape {t_out_np.shape}  mlx shape {m_out_np.shape}  "
              f"shape_ok={shape_ok}")
        print(f"  mlx dtype {m_out.dtype}  dtype_ok={dtype_ok}")
        print(f"  max_abs_err {max_abs_err:.3e}  rms {output_rms:.3e}  "
              f"rel_err {rel_err:.3e}  (target < 5e-3)  -> {'OK' if ok else 'FAIL'}")
    return results


def main():
    np.random.seed(0)
    torch.manual_seed(0)

    t_model, m_model, torch_named, name_parity = check_name_parity()
    results = load_and_compare(t_model, m_model, torch_named)

    all_cases_ok = all(r[-1] for r in results)
    worst_rel = max(r[1] for r in results)
    verdict = name_parity and all_cases_ok
    print("-" * 60)
    print(f"worst rel_err across cases: {worst_rel:.3e}")
    print(f"name_parity: {name_parity}  all_cases_ok: {all_cases_ok}")
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
