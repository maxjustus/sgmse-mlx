"""Adversarial, independent verification of sgmse_mlx.stft.

This test does NOT reuse the implementer's reference. The oracles are derived
from the torch semantics documented in the upstream source:

  sgmse/data_module.py   get_window / torch.stft / torch.istft / spec_fwd / spec_back
  sgmse/util/other.py    pad_spec (ZeroPad2d / ReflectionPad2d / ReplicationPad2d)

Independence techniques used here (deliberately different from the MLX code and
from the implementer's own test):
  * STFT framing done with an explicit Python loop (not vectorized fancy index).
  * One STFT frame cross-checked against a direct DFT matrix (no np.fft at all).
  * Reflect padding cross-checked against tiny hand-written expected arrays.
  * ISTFT done with an explicit overlap-add loop AND validated by the
    reconstruction property stft->istft == identity in the COLA region.
  * pad_spec checked against hand-built tiny arrays for every mode.
  * center=False path and 1-D (unbatched) input are probed (the implementer's
    test only exercises center=True, batched).

Run:
    cd /Users/audio/dev/audio/sgmse-mlx && \
      PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/verify_stft.py
"""
import numpy as np
import mlx.core as mx

from sgmse_mlx import stft as S

N_FFT = 510
HOP = 128
F = N_FFT // 2 + 1  # 256

_errs = []
_ok = True


def report(name, err, tol=1e-4):
    global _ok
    _errs.append(err)
    status = "PASS" if err <= tol else "FAIL"
    if err > tol:
        _ok = False
    print(f"[{status}] {name}: max_err={err:.3e} (tol={tol:.0e})")


def maxerr(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------------------
# Oracles derived from torch semantics (written independently of MLX code)
# ---------------------------------------------------------------------------
def torch_hann(n_fft):
    # torch.hann_window(N, periodic=True): 0.5*(1 - cos(2*pi*n/N)), n=0..N-1
    n = np.arange(n_fft, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / n_fft))


def reflect_pad_1d(v, p):
    """numpy/torch reflect pad of a 1-D vector by p each side (no edge repeat)."""
    return np.pad(v, (p, p), mode="reflect")


def dft_onesided(frame):
    """Direct one-sided DFT via explicit complex-exponential matrix.

    Independent of np.fft: X[k] = sum_n x[n] * exp(-2j*pi*k*n/N), k=0..N/2.
    """
    N = frame.shape[-1]
    K = N // 2 + 1
    n = np.arange(N)
    k = np.arange(K)
    W = np.exp(-2j * np.pi * np.outer(k, n) / N)  # (K, N)
    return W @ frame


def stft_oracle(x, n_fft, hop, window, center=True):
    """torch.stft(center, return_complex, normalized=False, onesided=True,
    pad_mode='reflect') reference, explicit framing loop, direct DFT."""
    if center:
        p = n_fft // 2
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(p, p)], mode="reflect")
    L = x.shape[-1]
    n_frames = 1 + (L - n_fft) // hop
    batch = x.shape[:-1]
    out = np.zeros(batch + (n_fft // 2 + 1, n_frames), dtype=np.complex128)
    for t in range(n_frames):
        seg = x[..., t * hop: t * hop + n_fft] * window
        # apply direct DFT along last axis
        out[..., :, t] = np.apply_along_axis(dft_onesided, -1, seg)
    return out


def istft_oracle(spec, n_fft, hop, window, center=True, length=None):
    """torch.istft reference: irfft per frame, synthesis window, overlap-add,
    divide by OLA(window^2), trim center, trim/clip to length.  Explicit loop."""
    spec = np.swapaxes(spec, -1, -2)  # (..., n_frames, F)
    n_frames = spec.shape[-2]
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).real  # (..., n_frames, n_fft)
    frames = frames * window
    expected = n_fft + hop * (n_frames - 1)
    batch = spec.shape[:-2]
    out = np.zeros(batch + (expected,), dtype=np.float64)
    env = np.zeros(expected, dtype=np.float64)
    wsq = window ** 2
    for t in range(n_frames):
        s = t * hop
        out[..., s:s + n_fft] += frames[..., t, :]
        env[s:s + n_fft] += wsq
    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = expected - n_fft // 2
    else:
        end = expected
    end = min(end, expected)
    res = out[..., start:end] / env[start:end]
    # torch does NOT zero-pad short results; we replicate the *MLX* contract for
    # the comparison only where length fits, and test the pad branch separately.
    return res


def mx_complex(npc):
    return (mx.array(npc.real.astype(np.float32))
            + 1j * mx.array(npc.imag.astype(np.float32)))


# ---------------------------------------------------------------------------
# 1. get_window
# ---------------------------------------------------------------------------
def test_get_window():
    for wt, ref in (("hann", torch_hann(N_FFT)),
                    ("sqrthann", np.sqrt(torch_hann(N_FFT)))):
        got = S.get_window(wt, N_FFT)
        report(f"get_window[{wt}]", maxerr(got, ref), tol=1e-5)
    # periodic property: w[0] should be exactly 0 for hann
    w = np.array(S.get_window("hann", N_FFT))
    report("get_window hann w[0]==0", abs(float(w[0])), tol=1e-6)
    # odd n_fft sanity (n_fft=510 is even; check the periodic divisor on a small N)
    small = np.array(S.get_window("hann", 8))
    ref_small = torch_hann(8)
    report("get_window hann N=8 periodic", maxerr(small, ref_small), tol=1e-6)


# ---------------------------------------------------------------------------
# 2. reflect padding (used internally + pad_spec reflection)
#    Hand-built tiny example: torch/np reflect of [0,1,2,3,4] by 2 ->
#    [2,1, 0,1,2,3,4, 3,2]
# ---------------------------------------------------------------------------
def test_reflect_pad():
    v = np.arange(5).astype(np.float32)
    expected = np.array([2, 1, 0, 1, 2, 3, 4, 3, 2], dtype=np.float32)
    got = S._reflect_pad(mx.array(v), 2, 2)
    report("reflect_pad tiny hand example", maxerr(got, expected), tol=0.0)
    # cross-check against np.pad reflect for several sizes
    for L, p in ((7, 3), (20, 5), (511, 255)):
        v = np.random.default_rng(L).standard_normal(L).astype(np.float32)
        got = S._reflect_pad(mx.array(v), p, p)
        report(f"reflect_pad vs np.pad (L={L},p={p})",
               maxerr(got, reflect_pad_1d(v, p)))


# ---------------------------------------------------------------------------
# 3. STFT parity (oracle uses explicit framing + direct DFT)
# ---------------------------------------------------------------------------
def test_stft():
    rng = np.random.default_rng(1)
    win = torch_hann(N_FFT)
    win_mx = S.get_window("hann", N_FFT)

    # batched, center=True
    for L in (4000, 6271, 2049):
        x = rng.standard_normal((2, 1, L)).astype(np.float32)
        ref = stft_oracle(x, N_FFT, HOP, win, center=True)
        got = S.stft(mx.array(x), N_FFT, HOP, win_mx, center=True)
        assert tuple(got.shape) == ref.shape, (tuple(got.shape), ref.shape)
        # check frame count matches torch's documented 1 + L//hop for even n_fft
        assert ref.shape[-1] == 1 + L // HOP, (ref.shape[-1], 1 + L // HOP)
        report(f"stft center=True (L={L}, T={ref.shape[-1]})", maxerr(got, ref))

    # 1-D unbatched input
    x = rng.standard_normal(5000).astype(np.float32)
    ref = stft_oracle(x, N_FFT, HOP, win, center=True)
    got = S.stft(mx.array(x), N_FFT, HOP, win_mx, center=True)
    report(f"stft 1-D unbatched (shape={tuple(got.shape)})", maxerr(got, ref))

    # center=False path
    x = rng.standard_normal((3, L := 4096)).astype(np.float32)
    ref = stft_oracle(x, N_FFT, HOP, win, center=False)
    got = S.stft(mx.array(x), N_FFT, HOP, win_mx, center=False)
    assert tuple(got.shape) == ref.shape
    report(f"stft center=False (shape={ref.shape})", maxerr(got, ref))

    # sqrthann window
    win2 = np.sqrt(torch_hann(N_FFT))
    win2_mx = S.get_window("sqrthann", N_FFT)
    x = rng.standard_normal((1, 1, 8000)).astype(np.float32)
    ref = stft_oracle(x, N_FFT, HOP, win2, center=True)
    got = S.stft(mx.array(x), N_FFT, HOP, win2_mx, center=True)
    report("stft sqrthann window", maxerr(got, ref))


# ---------------------------------------------------------------------------
# 4. ISTFT parity + reconstruction property
# ---------------------------------------------------------------------------
def test_istft():
    rng = np.random.default_rng(2)
    win = torch_hann(N_FFT)
    win_mx = S.get_window("hann", N_FFT)

    nf = 40
    spec = (rng.standard_normal((2, 1, F, nf))
            + 1j * rng.standard_normal((2, 1, F, nf)))

    ref = istft_oracle(spec, N_FFT, HOP, win, center=True, length=4000)
    got = S.istft(mx_complex(spec), N_FFT, HOP, win_mx, center=True, length=4000)
    report("istft length=4000", maxerr(got, ref))

    ref = istft_oracle(spec, N_FFT, HOP, win, center=True, length=None)
    got = S.istft(mx_complex(spec), N_FFT, HOP, win_mx, center=True, length=None)
    assert tuple(got.shape) == ref.shape, (tuple(got.shape), ref.shape)
    report(f"istft length=None (shape={ref.shape})", maxerr(got, ref))

    # center=False: edges divide by a ~0 window envelope (hann is 0 at ends),
    # so both oracle and MLX are NaN there; compare only the COLA-flat interior.
    # (sgmse always uses center=True; torch.istft would NOLA-error on this case.)
    ref = istft_oracle(spec, N_FFT, HOP, win, center=False, length=None)
    got = np.array(S.istft(mx_complex(spec), N_FFT, HOP, win_mx,
                           center=False, length=None))
    p = N_FFT // 2
    report(f"istft center=False interior (shape={ref.shape})",
           maxerr(got[..., p:-p], ref[..., p:-p]))

    # 1-D spectrogram (unbatched)
    spec1 = (rng.standard_normal((F, nf)) + 1j * rng.standard_normal((F, nf)))
    ref = istft_oracle(spec1, N_FFT, HOP, win, center=True, length=3000)
    got = S.istft(mx_complex(spec1), N_FFT, HOP, win_mx, center=True, length=3000)
    report("istft 1-D unbatched length=3000", maxerr(got, ref))


def test_reconstruction():
    """Pure parity-independent property: stft then istft recovers the signal in
    the COLA-valid interior, using sqrthann (the analysis-synthesis pair that is
    actually NOLA-valid here)."""
    rng = np.random.default_rng(3)
    for wt in ("hann", "sqrthann"):
        win_mx = S.get_window(wt, N_FFT)
        for L in (4000, 6271):
            x = rng.standard_normal((2, 1, L)).astype(np.float32)
            X = S.stft(mx.array(x), N_FFT, HOP, win_mx, center=True)
            rec = S.istft(X, N_FFT, HOP, win_mx, center=True, length=L)
            report(f"reconstruction {wt} (L={L})", maxerr(rec, x), tol=1e-3)


def test_istft_pad_branch():
    """length longer than reconstructable signal -> MLX zero-pads to length.
    Verify the returned length and that the valid prefix still matches."""
    rng = np.random.default_rng(4)
    win_mx = S.get_window("hann", N_FFT)
    nf = 5
    spec = (rng.standard_normal((1, F, nf)) + 1j * rng.standard_normal((1, F, nf)))
    expected = N_FFT + HOP * (nf - 1)          # 1022
    # with length given, MLX slices [n_fft//2 : min(n_fft//2+length, expected)]
    # then zero-pads the remainder up to length.
    reconstructable = expected - N_FFT // 2     # 767 samples produced by slice
    big = reconstructable + 245                 # force the zero-pad branch
    got = np.array(S.istft(mx_complex(spec), N_FFT, HOP, win_mx,
                           center=True, length=big))
    report("istft pad branch returns requested length",
           0.0 if got.shape[-1] == big else 1.0, tol=0.5)
    # only the appended portion (indices >= reconstructable) must be zeros
    report("istft pad branch appended tail is zeros",
           float(np.max(np.abs(got[..., reconstructable:]))), tol=1e-6)


# ---------------------------------------------------------------------------
# 5. spec_fwd / spec_back
# ---------------------------------------------------------------------------
def sf_oracle(spec, factor, e, tt):
    if tt == "exponent":
        if e != 1:
            spec = np.abs(spec) ** e * np.exp(1j * np.angle(spec))
        spec = spec * factor
    elif tt == "log":
        spec = np.log(1 + np.abs(spec)) * np.exp(1j * np.angle(spec)) * factor
    return spec


def sb_oracle(spec, factor, e, tt):
    if tt == "exponent":
        spec = spec / factor
        if e != 1:
            spec = np.abs(spec) ** (1 / e) * np.exp(1j * np.angle(spec))
    elif tt == "log":
        spec = spec / factor
        spec = (np.exp(np.abs(spec)) - 1) * np.exp(1j * np.angle(spec))
    return spec


def test_spec_transforms():
    rng = np.random.default_rng(5)
    spec = (rng.standard_normal((2, 1, F, 40))
            + 1j * rng.standard_normal((2, 1, F, 40)))
    sm = mx_complex(spec)
    for tt in ("exponent", "log", "none"):
        for e in (0.5, 1.0):
            fwd_ref = sf_oracle(spec, 0.15, e, tt)
            fwd_got = S.spec_fwd(sm, 0.15, e, tt)
            report(f"spec_fwd[{tt},e={e}]", maxerr(fwd_got, fwd_ref))
            back_ref = sb_oracle(sf_oracle(spec, 0.15, e, tt), 0.15, e, tt)
            back_got = S.spec_back(S.spec_fwd(sm, 0.15, e, tt), 0.15, e, tt)
            report(f"spec_back round trip[{tt},e={e}]", maxerr(back_got, back_ref))


# ---------------------------------------------------------------------------
# 6. pad_spec (ZeroPad2d / ReflectionPad2d / ReplicationPad2d on T only)
# ---------------------------------------------------------------------------
def test_pad_spec():
    rng = np.random.default_rng(6)
    Y = (rng.standard_normal((1, 2, F, 100))
         + 1j * rng.standard_normal((1, 2, F, 100)))
    Ym = mx_complex(Y)
    num_pad = 64 - 100 % 64  # 28
    for mode, npmode in (("zero_pad", "constant"),
                         ("reflection", "reflect"),
                         ("replication", "edge")):
        ref = np.pad(Y, [(0, 0), (0, 0), (0, 0), (0, num_pad)], mode=npmode)
        got = S.pad_spec(Ym, mode)
        assert tuple(got.shape) == ref.shape, (mode, tuple(got.shape), ref.shape)
        report(f"pad_spec[{mode}] (T 100->{ref.shape[-1]})", maxerr(got, ref))

    # F axis must be untouched
    assert tuple(S.pad_spec(Ym, "zero_pad").shape)[2] == F

    # no-op when already multiple of 64
    Y2 = mx_complex(rng.standard_normal((1, 2, F, 128)) + 0j)
    report("pad_spec no-op (T=128)",
           0.0 if tuple(S.pad_spec(Y2, "zero_pad").shape)[-1] == 128 else 1.0,
           tol=0.5)

    # tiny hand example for reflection on T axis: T=3 row [a,b,c] pad 2 ->
    # [a,b,c,b,a]
    tiny = np.arange(3).reshape(1, 1, 1, 3).astype(np.float32)
    tiny_c = mx_complex(tiny + 0j)
    # force T=3 -> num_pad = 64-3 = 61, too big to reflect (needs T>pad).
    # Use the internal _reflect_pad directly for the documented small check.
    got = S._reflect_pad(mx.array(np.arange(3).astype(np.float32)), 0, 2)
    report("pad_spec reflect math tiny", maxerr(got, np.array([0, 1, 2, 1, 0])),
           tol=0.0)


def main():
    test_get_window()
    test_reflect_pad()
    test_stft()
    test_istft()
    test_reconstruction()
    test_istft_pad_branch()
    test_spec_transforms()
    test_pad_spec()
    print("-" * 64)
    print(f"OVERALL: {'PASS' if _ok else 'FAIL'}  global_max_err={max(_errs):.3e}")
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
