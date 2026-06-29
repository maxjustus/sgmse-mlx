"""Full-model parity test: torch NCSNpp_v2 (default config) vs the MLX port.

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_ncsnpp_v2.py

Instantiates the upstream torch NCSNpp_v2 with random init, builds the MLX
NCSNpp_v2 with the same config, copies ALL weights by name (ndim==4 ->
transpose(0,2,3,1), else identity), asserts the param-name sets match exactly,
then runs both on random complex inputs (x, y each (1,1,256,64)) and compares.
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.ncsnpp_v2 import NCSNpp_v2 as TorchNCSNpp_v2
from sgmse_mlx.backbones.ncsnpp_v2 import NCSNpp_v2 as MLXNCSNpp_v2


def to_mx(t):
    a = t.detach().cpu().numpy()
    if a.ndim == 4:  # conv weight (O,I,kH,kW) -> (O,kH,kW,I)
        a = a.transpose(0, 2, 3, 1)
    return mx.array(a)


def main():
    np.random.seed(0)
    torch.manual_seed(0)

    t_model = TorchNCSNpp_v2().eval()
    m_model = MLXNCSNpp_v2()

    # --- name parity -------------------------------------------------------
    torch_named = list(t_model.named_parameters())
    torch_names = set(n for n, _ in torch_named)
    mlx_names = set(n for n, _ in tree_flatten(m_model.parameters()))

    missing = torch_names - mlx_names   # in torch, absent from mlx
    extra = mlx_names - torch_names     # in mlx, absent from torch
    name_parity = not missing and not extra
    print(f"torch params: {len(torch_names)}  mlx params: {len(mlx_names)}")
    print(f"name_parity: {name_parity}")
    if not name_parity:
        print(f"  missing in mlx ({len(missing)}): {sorted(missing)[:20]}")
        print(f"  extra in mlx ({len(extra)}): {sorted(extra)[:20]}")

    n_params = sum(int(np.prod(p.shape)) for _, p in torch_named)
    print(f"param count: {n_params/1e6:.1f}M")

    # --- copy weights by name ---------------------------------------------
    weights = [(n, to_mx(p)) for n, p in torch_named]
    m_model.load_weights(weights, strict=True)
    m_model.eval()

    # --- forward parity ----------------------------------------------------
    x_np = (np.random.randn(1, 1, 256, 64) + 1j * np.random.randn(1, 1, 256, 64)).astype(np.complex64)
    y_np = (np.random.randn(1, 1, 256, 64) + 1j * np.random.randn(1, 1, 256, 64)).astype(np.complex64)
    t_np = (np.ones(1) * 0.5).astype(np.float32)

    with torch.no_grad():
        t_out = t_model(torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(t_np))
    m_out = m_model(mx.array(x_np), mx.array(y_np), mx.array(t_np))
    mx.eval(m_out)

    t_out_np = t_out.detach().cpu().numpy()
    m_out_np = np.array(m_out)
    assert t_out_np.shape == m_out_np.shape, (t_out_np.shape, m_out_np.shape)

    diff = np.abs(t_out_np - m_out_np)
    max_abs_err = float(diff.max())
    output_rms = float(np.sqrt(np.mean(np.abs(t_out_np) ** 2)))
    rel_err = max_abs_err / output_rms

    print(f"output shape: {t_out_np.shape}")
    print(f"max_abs_err: {max_abs_err:.3e}")
    print(f"output_rms:  {output_rms:.3e}")
    print(f"rel_err:     {rel_err:.3e}  (target < 5e-3)")

    passed = name_parity and rel_err < 5e-3
    print("-" * 60)
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
