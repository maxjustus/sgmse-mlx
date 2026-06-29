"""Numerical parity tests for sgmse_mlx.backbones.complex_layers against the
upstream torch DCUNet complex building blocks (random non-zero init, weights
copied torch -> mlx).

Run from repo root:
    PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_dcunet_layers.py

Each block is instantiated in torch (NCHW) and MLX (channels-first complex) with
matching config, every torch parameter is randomized to a non-zero value and
copied across, then a random complex input is run through both in eval mode and
the complex outputs are compared (tol 1e-4). Blocks/convs also assert genuine
input-dependence: two different inputs differ by rel-magnitude > 0.05.
"""
import numpy as np
import torch
import mlx.core as mx

from sgmse.backbones.shared import (
    ComplexConv2d as TComplexConv2d,
    ComplexConvTranspose2d as TComplexConvTranspose2d,
    ComplexLinear as TComplexLinear,
    GaussianFourierProjection as TGaussianFourierProjection,
    FeatureMapDense as TFeatureMapDense,
)
from sgmse.backbones.dcunet import (
    DCUNetComplexEncoderBlock as TEncoderBlock,
    DCUNetComplexDecoderBlock as TDecoderBlock,
    ComplexBatchNorm as TComplexBatchNorm,
    OnReIm as TOnReIm,
    BatchNorm as TBatchNorm,
    get_activation as t_get_activation,
)

from sgmse_mlx.backbones import complex_layers as C


# DilDCUNet-v2 encoder/decoder configs (in, out, kernel, stride, padding, dilation).
# input_channels replaced 1 -> 2 in the first encoder, matching DCUNet.__init__.
ENCODERS = [
    (2, 32, (4, 4), (1, 1), (2, 2), (1, 1)),
    (32, 32, (4, 4), (1, 1), (2, 2), (1, 1)),
    (32, 32, (4, 4), (1, 1), (2, 2), (1, 1)),
    (32, 64, (4, 4), (2, 1), (2, 2), (2, 1)),
    (64, 128, (4, 4), (2, 2), (2, 2), (4, 1)),
    (128, 256, (4, 4), (2, 2), (2, 2), (8, 1)),
]
DECODERS = [
    (256, 128, (4, 4), (2, 2), (2, 2), (8, 1)),
    (256, 64, (4, 4), (2, 2), (2, 2), (4, 1)),
    (128, 32, (4, 4), (2, 1), (2, 2), (2, 1)),
    (64, 32, (4, 4), (1, 1), (2, 2), (1, 1)),
    (64, 32, (4, 4), (1, 1), (2, 2), (1, 1)),
    (64, 1, (4, 4), (1, 1), (2, 2), (1, 1)),
]


# ---------------------------------------------------------------------------
# weight copy: distinguish Conv2d vs ConvTranspose2d weights by module type
# ---------------------------------------------------------------------------
def copy_weights(torch_module, mlx_module):
    """Copy torch params + buffers into the name-matched MLX module, set eval.

    ConvTranspose2d weights ``(I, O, kH, kW)`` -> ``(O, kH, kW, I)`` via
    transpose(1, 2, 3, 0); other 4D (Conv2d) weights ``(O, I, kH, kW)`` ->
    ``(O, kH, kW, I)`` via transpose(0, 2, 3, 1); everything else copies as-is.
    BatchNorm running stats live in ``named_buffers()`` (skip num_batches_tracked).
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
    return mlx_module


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


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def cmplx(shape, scale=1.0):
    """Random complex64 numpy array, channels-first."""
    return (np.random.randn(*shape) + 1j * np.random.randn(*shape)).astype(np.complex64) * scale


def rel_err(mx_out, torch_out):
    got = np.array(mx_out)
    ref = torch_out.detach().cpu().numpy()
    assert got.shape == ref.shape, (got.shape, ref.shape)
    denom = float(np.max(np.abs(ref))) + 1e-8
    return float(np.max(np.abs(got - ref))), float(np.max(np.abs(got - ref)) / denom)


def input_dependence(a, b):
    """Rel-magnitude difference between two outputs (complex arrays)."""
    a, b = np.array(a), np.array(b)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-8))


def report(name, abs_err, results, rel=None, dep=None, tol=1e-4):
    ok = abs_err < tol
    extra = ""
    if dep is not None:
        ok = ok and dep > 0.05
        extra = f" dep={dep:.2f}"
    results.append((name, abs_err, ok))
    rel_s = f" rel={rel:.2e}" if rel is not None else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_err={abs_err:.3e}{rel_s}{extra} (tol={tol:.0e})")
    return ok


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_gaussian_fourier(results):
    t_mod = TGaussianFourierProjection(embed_dim=128, complex_valued=False).eval()
    m_mod = C.GaussianFourierProjection(embed_dim=128, complex_valued=False)
    copy_weights(t_mod, m_mod)
    t = np.random.randn(4).astype(np.float32)
    t_out = t_mod(torch.from_numpy(t) + 0j)
    m_out = m_mod(mx.array(t) + 0j)
    abs_err, rel = rel_err(m_out, t_out)
    report("GaussianFourierProjection(real)", abs_err, results, rel=rel)


def test_complex_linear(results):
    t_mod = TComplexLinear(32, 48, complex_valued=True).eval()
    m_mod = C.ComplexLinear(32, 48, complex_valued=True)
    randomize(t_mod)
    copy_weights(t_mod, m_mod)
    x = cmplx((6, 32))
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(x))
    abs_err, rel = rel_err(m_out, t_out)
    report("ComplexLinear", abs_err, results, rel=rel)


def test_feature_map_dense(results):
    t_mod = TFeatureMapDense(32, 64, complex_valued=True).eval()
    m_mod = C.FeatureMapDense(32, 64, complex_valued=True)
    randomize(t_mod)
    copy_weights(t_mod, m_mod)
    x = cmplx((6, 32))
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(x))
    abs_err, rel = rel_err(m_out, t_out)
    report("FeatureMapDense", abs_err, results, rel=rel)


def test_onreim_activation(results):
    t_mod = TOnReIm(t_get_activation("relu")).eval()
    m_mod = C.OnReIm(C.get_activation("relu"))
    x = cmplx((4, 8, 5, 7))
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(x))
    abs_err, rel = rel_err(m_out, t_out)
    report("OnReIm(ReLU)", abs_err, results, rel=rel)


def test_onreim_batchnorm(results):
    C_ = 8
    t_mod = TOnReIm(TBatchNorm, C_).eval()
    m_mod = C.OnReIm(C.BatchNorm, C_)
    randomize(t_mod)
    copy_weights(t_mod, m_mod)
    x = cmplx((4, C_, 6, 5))
    t_out = t_mod(torch.from_numpy(x))
    m_out = m_mod(mx.array(x))
    abs_err, rel = rel_err(m_out, t_out)
    report("OnReIm(BatchNorm) [bN, eval/running-stats]", abs_err, results, rel=rel)


def test_complex_batchnorm(results):
    C_ = 8
    t_mod = TComplexBatchNorm(C_).eval()        # track_running_stats=False -> batch stats
    m_mod = C.ComplexBatchNorm(C_)
    randomize(t_mod)
    copy_weights(t_mod, m_mod)
    x0 = cmplx((4, C_, 6, 5))
    x1 = cmplx((4, C_, 6, 5))
    t_out = t_mod(torch.from_numpy(x0))
    m_out = m_mod(mx.array(x0))
    m_out1 = m_mod(mx.array(x1))
    abs_err, rel = rel_err(m_out, t_out)
    report("ComplexBatchNorm [CbN, batch-stat whitening]", abs_err, results,
           rel=rel, dep=input_dependence(m_out, m_out1))


def test_complex_conv2d(results):
    for cfg in ENCODERS:
        in_c, out_c, k, s, p, d = cfg
        t_mod = TComplexConv2d(in_c, out_c, k, s, p, bias=False, dilation=d).eval()
        m_mod = C.ComplexConv2d(in_c, out_c, k, s, p, bias=False, dilation=d)
        randomize(t_mod)
        copy_weights(t_mod, m_mod)
        # input large enough for the dilated kernels (effective up to 4 + 8*3 = 28)
        x0 = cmplx((2, in_c, 33, 17))
        x1 = cmplx((2, in_c, 33, 17))
        t_out = t_mod(torch.from_numpy(x0))
        m_out = m_mod(mx.array(x0))
        m_out1 = m_mod(mx.array(x1))
        abs_err, rel = rel_err(m_out, t_out)
        report(f"ComplexConv2d k={k} s={s} d={d}", abs_err, results,
               rel=rel, dep=input_dependence(m_out, m_out1))


def test_complex_convtranspose2d(results):
    """Decoder ConvTranspose configs, exercising dynamic output_padding via output_size."""
    for cfg in DECODERS:
        in_c, out_c, k, s, p, d = cfg
        t_mod = TComplexConvTranspose2d(in_c, out_c, k, s, p, (0, 0), dilation=d, bias=False).eval()
        m_mod = C.ComplexConvTranspose2d(in_c, out_c, k, s, p, (0, 0), dilation=d, bias=False)
        randomize(t_mod)
        copy_weights(t_mod, m_mod)
        x0 = cmplx((2, in_c, 9, 7))
        x1 = cmplx((2, in_c, 9, 7))
        # base (output_padding=0) and a target needing output_padding = stride-1 on each axis
        min_h = (9 - 1) * s[0] - 2 * p[0] + d[0] * (k[0] - 1) + 1
        min_w = (7 - 1) * s[1] - 2 * p[1] + d[1] * (k[1] - 1) + 1
        for add_h in range(s[0]):
            for add_w in range(s[1]):
                out_size = (2, out_c, min_h + add_h, min_w + add_w)
                t_out = t_mod(torch.from_numpy(x0), output_size=out_size)
                m_out = m_mod(mx.array(x0), output_size=out_size)
                m_out1 = m_mod(mx.array(x1), output_size=out_size)
                abs_err, rel = rel_err(m_out, t_out)
                report(f"ComplexConvTranspose2d k={k} s={s} d={d} op=({add_h},{add_w})",
                       abs_err, results, rel=rel, dep=input_dependence(m_out, m_out1))


def test_encoder_block(results):
    embed_dim = 128
    for cfg in ENCODERS:
        in_c, out_c, k, s, p, d = cfg
        kwargs = dict(norm_type="bN", activation="relu", embed_dim=embed_dim,
                      temb_layers=1, temb_activation="silu")
        t_mod = TEncoderBlock(in_c, out_c, k, s, p, d, **kwargs).eval()
        m_mod = C.DCUNetComplexEncoderBlock(in_c, out_c, k, s, p, d, **kwargs)
        randomize(t_mod)
        copy_weights(t_mod, m_mod)
        x0 = cmplx((2, in_c, 33, 17))
        x1 = cmplx((2, in_c, 33, 17))
        temb = cmplx((2, embed_dim))
        t_out = t_mod(torch.from_numpy(x0), torch.from_numpy(temb))
        m_out = m_mod(mx.array(x0), mx.array(temb))
        m_out1 = m_mod(mx.array(x1), mx.array(temb))
        abs_err, rel = rel_err(m_out, t_out)
        report(f"EncoderBlock k={k} s={s} d={d}", abs_err, results,
               rel=rel, dep=input_dependence(m_out, m_out1))


def test_decoder_block(results):
    embed_dim = 128
    for cfg in DECODERS[:-1]:   # last decoder config is the output layer, not a block
        in_c, out_c, k, s, p, d = cfg
        kwargs = dict(norm_type="bN", activation="relu", embed_dim=embed_dim,
                      temb_layers=1, temb_activation="silu")
        t_mod = TDecoderBlock(in_c, out_c, k, s, p, d, **kwargs).eval()
        m_mod = C.DCUNetComplexDecoderBlock(in_c, out_c, k, s, p, d, **kwargs)
        randomize(t_mod)
        copy_weights(t_mod, m_mod)
        x0 = cmplx((2, in_c, 9, 7))
        x1 = cmplx((2, in_c, 9, 7))
        temb = cmplx((2, embed_dim))
        min_h = (9 - 1) * s[0] - 2 * p[0] + d[0] * (k[0] - 1) + 1
        min_w = (7 - 1) * s[1] - 2 * p[1] + d[1] * (k[1] - 1) + 1
        out_size = (2, out_c, min_h + (s[0] - 1), min_w + (s[1] - 1))
        t_out = t_mod(torch.from_numpy(x0), torch.from_numpy(temb), output_size=out_size)
        m_out = m_mod(mx.array(x0), mx.array(temb), output_size=out_size)
        m_out1 = m_mod(mx.array(x1), mx.array(temb), output_size=out_size)
        abs_err, rel = rel_err(m_out, t_out)
        report(f"DecoderBlock k={k} s={s} d={d}", abs_err, results,
               rel=rel, dep=input_dependence(m_out, m_out1))


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    results = []
    test_gaussian_fourier(results)
    test_complex_linear(results)
    test_feature_map_dense(results)
    test_onreim_activation(results)
    test_onreim_batchnorm(results)
    test_complex_batchnorm(results)
    test_complex_conv2d(results)
    test_complex_convtranspose2d(results)
    test_encoder_block(results)
    test_decoder_block(results)

    print("-" * 70)
    ok = all(r[2] for r in results)
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}  "
          f"global_max_err={max(r[1] for r in results):.3e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
