"""Numerical parity tests for sgmse_mlx.backbones.layers against the upstream
torch NCSN++ building blocks (random init, weights copied torch->mlx).

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_layers.py

Each block is instantiated in torch (NCHW) and MLX (NHWC) with matching config,
weights are copied with the ndim-transpose rule, and a random input is run
through both in eval mode; outputs are compared (tol 1e-4).
"""
import numpy as np
import torch
import mlx.core as mx

from sgmse.backbones.ncsnpp_utils import layerspp as t_layerspp
from sgmse.backbones.ncsnpp_utils import layers as t_layers
from sgmse.backbones.ncsnpp_utils import up_or_down_sampling as t_uds
from sgmse.backbones.ncsnpp_utils.op.upfirdn2d_native import upfirdn2d as t_upfirdn2d

from sgmse_mlx.backbones import layers as L


# ---------------------------------------------------------------------------
# weight copy: torch named_parameters -> mlx, ndim==4 -> transpose(0,2,3,1)
# ---------------------------------------------------------------------------
def _to_mx(t):
    a = t.detach().cpu().numpy()
    if a.ndim == 4:                       # conv weight (O,I,kH,kW) -> (O,kH,kW,I)
        a = a.transpose(0, 2, 3, 1)
    return mx.array(a)


def copy_weights(torch_module, mlx_module):
    """Copy every torch parameter into the name-matched MLX module and set eval.

    Keyed by torch ``named_parameters()`` names, which mirror the MLX param tree.
    4D conv weights are transposed to NHWC; all other tensors copy unchanged.
    ``strict=True`` fails if the name sets differ (a structural mismatch).
    """
    weights = [(name, _to_mx(p)) for name, p in torch_module.named_parameters()]
    mlx_module.load_weights(weights, strict=True)
    mlx_module.eval()
    return mlx_module


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def nchw_to_nhwc(a):
    return np.transpose(a, (0, 2, 3, 1))


def maxerr(mx_out_nhwc, torch_out_nchw):
    """Compare an MLX NHWC array against a torch NCHW tensor."""
    ref = nchw_to_nhwc(torch_out_nchw.detach().cpu().numpy())
    got = np.array(mx_out_nhwc)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    return float(np.max(np.abs(got - ref)))


def report(name, err, results, tol=1e-4):
    ok = err < tol
    results.append((name, err, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_err={err:.3e} (tol={tol:.0e})")
    return ok


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_gaussian_fourier(results):
    emb = 64
    t_mod = t_layerspp.GaussianFourierProjection(embedding_size=emb, scale=16.0).eval()
    m_mod = L.GaussianFourierProjection(embedding_size=emb, scale=16.0)
    copy_weights(t_mod, m_mod)

    x = np.random.randn(5).astype(np.float32)
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(x))
    err = float(np.max(np.abs(np.array(m_out) - t_out.detach().numpy())))
    report("GaussianFourierProjection", err, results)


def test_nin(results):
    C = 24
    t_mod = t_layers.NIN(C, C).eval()
    m_mod = L.NIN(C, C)
    copy_weights(t_mod, m_mod)

    x = np.random.randn(2, C, 8, 7).astype(np.float32)
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(nchw_to_nhwc(x)))
    report("NIN", maxerr(m_out, t_out), results)


def test_conv(results):
    for name, t_fn, m_fn in (
        ("ddpm_conv1x1", t_layers.ddpm_conv1x1, L.ddpm_conv1x1),
        ("ddpm_conv3x3", t_layers.ddpm_conv3x3, L.ddpm_conv3x3),
    ):
        t_mod = t_fn(6, 10).eval()
        m_mod = m_fn(6, 10)
        copy_weights(t_mod, m_mod)
        x = np.random.randn(2, 6, 9, 11).astype(np.float32)
        t_out = t_mod(torch.from_numpy(x))
        m_out = m_mod(mx.array(nchw_to_nhwc(x)))
        report(name, maxerr(m_out, t_out), results)


def test_groupnorm(results):
    C = 32
    t_mod = torch.nn.GroupNorm(num_groups=min(C // 4, 32), num_channels=C, eps=1e-6).eval()
    m_mod = L.group_norm(min(C // 4, 32), C, eps=1e-6)
    # GroupNorm affine params default to weight=1, bias=0 in both; randomize torch
    with torch.no_grad():
        t_mod.weight.copy_(torch.randn(C))
        t_mod.bias.copy_(torch.randn(C))
    copy_weights(t_mod, m_mod)
    x = np.random.randn(2, C, 8, 7).astype(np.float32)
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(nchw_to_nhwc(x)))
    report("group_norm", maxerr(m_out, t_out), results)


def test_upfirdn2d(results):
    # Cover the up, down, and pad combinations used by upsample_2d/downsample_2d.
    cases = [
        dict(up=1, down=1, pad=(1, 1)),
        dict(up=2, down=1, pad=(2, 1)),   # upsample_2d, factor 2, [1,3,3,1]
        dict(up=1, down=2, pad=(1, 1)),   # downsample_2d, factor 2, [1,3,3,1]
    ]
    kernel = L._setup_kernel([1, 3, 3, 1])
    k_np = np.array(kernel)
    for c in cases:
        x = np.random.randn(2, 5, 10, 12).astype(np.float32)   # NCHW
        t_out = t_upfirdn2d(torch.from_numpy(x), torch.from_numpy(k_np),
                            up=c["up"], down=c["down"], pad=c["pad"])
        m_out = L.upfirdn2d(mx.array(nchw_to_nhwc(x)), kernel,
                            up=c["up"], down=c["down"], pad=c["pad"])
        report(f"upfirdn2d up={c['up']} down={c['down']} pad={c['pad']}",
               maxerr(m_out, t_out), results)


def test_fir_naive(results):
    x = np.random.randn(2, 5, 16, 14).astype(np.float32)   # NCHW
    xt = torch.from_numpy(x)
    xm = mx.array(nchw_to_nhwc(x))
    k = [1, 3, 3, 1]
    km = L._setup_kernel(k)

    report("upsample_2d (fir)",
           maxerr(L.upsample_2d(xm, km, factor=2),
                  t_uds.upsample_2d(xt, k, factor=2)), results)
    report("downsample_2d (fir)",
           maxerr(L.downsample_2d(xm, km, factor=2),
                  t_uds.downsample_2d(xt, k, factor=2)), results)
    report("naive_upsample_2d",
           maxerr(L.naive_upsample_2d(xm, factor=2),
                  t_uds.naive_upsample_2d(xt, factor=2)), results)
    report("naive_downsample_2d",
           maxerr(L.naive_downsample_2d(xm, factor=2),
                  t_uds.naive_downsample_2d(xt, factor=2)), results)


def test_up_down_modules(results):
    # fir=True compares against the upstream modules (the path the default model
    # uses). The upstream fir=False forward calls F.interpolate(x,(H,W),'nearest')
    # which raises under torch 2.12 (mode passed as scale_factor); that path is
    # unused by the default biggan model, so fir=False is checked against the
    # torch ops the upstream forward intends (nearest interpolate / avg_pool).
    import torch.nn.functional as F
    x = np.random.randn(2, 8, 16, 14).astype(np.float32)
    xt = torch.from_numpy(x)
    xm = mx.array(nchw_to_nhwc(x))

    t_up = t_layerspp.Upsample(in_ch=8, with_conv=False, fir=True).eval()
    report("Upsample(fir=True)", maxerr(L.Upsample(in_ch=8, fir=True)(xm), t_up(xt)), results)
    t_dn = t_layerspp.Downsample(in_ch=8, with_conv=False, fir=True).eval()
    report("Downsample(fir=True)", maxerr(L.Downsample(in_ch=8, fir=True)(xm), t_dn(xt)), results)

    up_ref = F.interpolate(xt, scale_factor=2, mode="nearest")
    report("Upsample(fir=False)", maxerr(L.Upsample(in_ch=8, fir=False)(xm), up_ref), results)
    dn_ref = F.avg_pool2d(xt, 2, stride=2)
    report("Downsample(fir=False)", maxerr(L.Downsample(in_ch=8, fir=False)(xm), dn_ref), results)


def test_attn(results):
    C = 32
    t_mod = t_layerspp.AttnBlockpp(channels=C, skip_rescale=True, init_scale=0.0).eval()
    m_mod = L.AttnBlockpp(channels=C, skip_rescale=True, init_scale=0.0)
    # NIN_3 init_scale=0 -> ~zero weights; randomize so the test is meaningful.
    with torch.no_grad():
        t_mod.NIN_3.W.copy_(torch.randn_like(t_mod.NIN_3.W) * 0.1)
        t_mod.GroupNorm_0.weight.copy_(torch.randn(C))
        t_mod.GroupNorm_0.bias.copy_(torch.randn(C))
    copy_weights(t_mod, m_mod)
    x = np.random.randn(2, C, 8, 9).astype(np.float32)
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(nchw_to_nhwc(x)))
    report("AttnBlockpp", maxerr(m_out, t_out), results)


def test_resblock(results):
    act = torch.nn.SiLU()
    m_act = L.get_act("swish")
    temb_dim = 32
    configs = [
        dict(in_ch=8, out_ch=16, up=False, down=False, fir=True),
        dict(in_ch=16, out_ch=16, up=False, down=False, fir=True),
        dict(in_ch=8, out_ch=16, up=True, down=False, fir=True),
        dict(in_ch=8, out_ch=16, up=False, down=True, fir=True),
        dict(in_ch=8, out_ch=16, up=True, down=False, fir=False),
        dict(in_ch=8, out_ch=16, up=False, down=True, fir=False),
    ]
    for cfg in configs:
        t_mod = t_layerspp.ResnetBlockBigGANpp(
            act=act, temb_dim=temb_dim, dropout=0.1,
            skip_rescale=True, init_scale=0.0, **cfg).eval()
        m_mod = L.ResnetBlockBigGANpp(
            act=m_act, temb_dim=temb_dim, dropout=0.1,
            skip_rescale=True, init_scale=0.0, **cfg)
        # Conv_1 init_scale=0 -> near-zero; randomize so residual branch matters.
        with torch.no_grad():
            t_mod.Conv_1.weight.copy_(torch.randn_like(t_mod.Conv_1.weight) * 0.1)
        copy_weights(t_mod, m_mod)

        x = np.random.randn(2, cfg["in_ch"], 16, 14).astype(np.float32)
        temb = np.random.randn(2, temb_dim).astype(np.float32)
        t_out = t_mod(torch.from_numpy(x), torch.from_numpy(temb))
        m_out = m_mod(mx.array(nchw_to_nhwc(x)), mx.array(temb))
        tag = f"ResnetBlockBigGANpp(up={cfg['up']},down={cfg['down']},fir={cfg['fir']})"
        report(tag, maxerr(m_out, t_out), results)


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    results = []
    test_gaussian_fourier(results)
    test_nin(results)
    test_conv(results)
    test_groupnorm(results)
    test_upfirdn2d(results)
    test_fir_naive(results)
    test_up_down_modules(results)
    test_attn(results)
    test_resblock(results)

    print("-" * 60)
    ok = all(r[2] for r in results)
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}  "
          f"global_max_err={max(r[1] for r in results):.3e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
