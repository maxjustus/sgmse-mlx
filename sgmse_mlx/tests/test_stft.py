"""Numerical parity tests for sgmse_mlx.stft against an independent numpy
re-implementation of the torch.stft / torch.istft semantics.

Run from repo root:
    PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_stft.py
"""
import numpy as np
import mlx.core as mx

from sgmse_mlx import stft as S

N_FFT = 510
HOP = 128
F = N_FFT // 2 + 1  # 256


# ---------------------------------------------------------------------------
# Independent numpy reference (torch.stft/istft semantics)
# ---------------------------------------------------------------------------
def np_window(window_type, n_fft):
    n = np.arange(n_fft)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)
    return np.sqrt(hann) if window_type == "sqrthann" else hann


def np_stft(x, n_fft, hop, window, center=True):
    if center:
        p = n_fft // 2
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(p, p)], mode="reflect")
    L = x.shape[-1]
    nf = 1 + (L - n_fft) // hop
    idx = (np.arange(nf) * hop)[:, None] + np.arange(n_fft)[None, :]
    frames = x[..., idx] * window
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    return np.swapaxes(spec, -1, -2)


def np_istft(spec, n_fft, hop, window, center=True, length=None):
    spec = np.swapaxes(spec, -1, -2)
    nf = spec.shape[-2]
    frames = np.fft.irfft(spec, n=n_fft, axis=-1) * window
    expected = n_fft + hop * (nf - 1)
    out = np.zeros(spec.shape[:-2] + (expected,))
    env = np.zeros(expected)
    win_sq = window ** 2
    for i in range(nf):
        s = i * hop
        out[..., s:s + n_fft] += frames[..., i, :]
        env[s:s + n_fft] += win_sq
    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = expected - n_fft // 2
    else:
        end = expected
    end = min(end, expected)
    out = out[..., start:end] / env[start:end]
    if length is not None and out.shape[-1] < length:
        out = np.pad(out, [(0, 0)] * (out.ndim - 1) + [(0, length - out.shape[-1])])
    return out


def np_spec_fwd(spec, factor, exponent, transform_type):
    if transform_type == "exponent":
        if exponent != 1:
            spec = np.abs(spec) ** exponent * np.exp(1j * np.angle(spec))
        spec = spec * factor
    elif transform_type == "log":
        spec = np.log(1 + np.abs(spec)) * np.exp(1j * np.angle(spec)) * factor
    return spec


def np_spec_back(spec, factor, exponent, transform_type):
    if transform_type == "exponent":
        spec = spec / factor
        if exponent != 1:
            spec = np.abs(spec) ** (1 / exponent) * np.exp(1j * np.angle(spec))
    elif transform_type == "log":
        spec = spec / factor
        spec = (np.exp(np.abs(spec)) - 1) * np.exp(1j * np.angle(spec))
    return spec


def np_pad_spec(Y, mode):
    T = Y.shape[3]
    num_pad = (64 - T % 64) % 64
    if num_pad == 0:
        return Y
    widths = [(0, 0), (0, 0), (0, 0), (0, num_pad)]
    if mode == "zero_pad":
        return np.pad(Y, widths, mode="constant")
    elif mode == "reflection":
        return np.pad(Y, widths, mode="reflect")
    elif mode == "replication":
        return np.pad(Y, widths, mode="edge")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mx_complex(np_c):
    return mx.array(np_c.real.astype(np.float32)) + 1j * mx.array(np_c.imag.astype(np.float32))


def maxerr(a, b):
    return float(np.max(np.abs(np.array(a) - np.array(b))))


def report(name, err, tol=1e-4):
    status = "PASS" if err < tol else "FAIL"
    print(f"[{status}] {name}: max_err={err:.3e} (tol={tol:.0e})")
    return err < tol


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(0)
    ok = True
    errors = []

    for window_type in ("hann", "sqrthann"):
        win_np = np_window(window_type, N_FFT)
        win_mx = S.get_window(window_type, N_FFT)
        e = maxerr(win_mx, win_np)
        errors.append(e)
        ok &= report(f"get_window[{window_type}]", e, tol=1e-5)

    win_np = np_window("hann", N_FFT)
    win_mx = S.get_window("hann", N_FFT)

    # ---- stft parity (batched) ----
    for L in (4000, 6271):
        x = rng.standard_normal((2, 1, L)).astype(np.float32)
        ref = np_stft(x, N_FFT, HOP, win_np)
        got = S.stft(mx.array(x), N_FFT, HOP, win_mx)
        assert got.shape == ref.shape, (got.shape, ref.shape)
        e = maxerr(got, ref)
        errors.append(e)
        ok &= report(f"stft (L={L}, shape={ref.shape})", e)

    # ---- istft parity on a random spectrogram ----
    nf = 40
    spec_np = (rng.standard_normal((2, 1, F, nf)) + 1j * rng.standard_normal((2, 1, F, nf)))
    ref = np_istft(spec_np, N_FFT, HOP, win_np, length=4000)
    got = S.istft(mx_complex(spec_np), N_FFT, HOP, win_mx, length=4000)
    e = maxerr(got, ref)
    errors.append(e)
    ok &= report(f"istft (length=4000)", e)

    # istft without length (center trim)
    ref = np_istft(spec_np, N_FFT, HOP, win_np, length=None)
    got = S.istft(mx_complex(spec_np), N_FFT, HOP, win_mx, length=None)
    e = maxerr(got, ref)
    errors.append(e)
    ok &= report(f"istft (length=None, shape={ref.shape})", e)

    # ---- stft -> istft reconstruction ----
    for L in (4000, 6271):
        x = rng.standard_normal((2, 1, L)).astype(np.float32)
        X = S.stft(mx.array(x), N_FFT, HOP, win_mx)
        rec = S.istft(X, N_FFT, HOP, win_mx, length=L)
        e = maxerr(rec, x)
        errors.append(e)
        ok &= report(f"stft->istft reconstruction (L={L})", e)

    # ---- spec_fwd / spec_back parity and round trip ----
    spec_np = (rng.standard_normal((2, 1, F, 40)) + 1j * rng.standard_normal((2, 1, F, 40)))
    spec_mx = mx_complex(spec_np)
    for tt in ("exponent", "log", "none"):
        fwd_ref = np_spec_fwd(spec_np, 0.15, 0.5, tt)
        fwd_got = S.spec_fwd(spec_mx, 0.15, 0.5, tt)
        e = maxerr(fwd_got, fwd_ref)
        errors.append(e)
        ok &= report(f"spec_fwd[{tt}]", e)

        back_got = S.spec_back(fwd_got, 0.15, 0.5, tt)
        e = maxerr(back_got, spec_np)
        errors.append(e)
        ok &= report(f"spec_fwd->spec_back round trip[{tt}]", e)

    # ---- pad_spec parity (all modes), T not a multiple of 64 ----
    Y_np = (rng.standard_normal((1, 2, F, 100)) + 1j * rng.standard_normal((1, 2, F, 100)))
    Y_mx = mx_complex(Y_np)
    for mode in ("zero_pad", "reflection", "replication"):
        ref = np_pad_spec(Y_np, mode)
        got = S.pad_spec(Y_mx, mode)
        assert got.shape == ref.shape, (mode, got.shape, ref.shape)
        e = maxerr(got, ref)
        errors.append(e)
        ok &= report(f"pad_spec[{mode}] shape={ref.shape}", e)

    # pad_spec no-op when already a multiple of 64
    Y2 = mx_complex(rng.standard_normal((1, 2, F, 128)) + 0j)
    noop_ok = S.pad_spec(Y2, "zero_pad").shape[3] == 128
    ok &= report("pad_spec no-op (T=128)", 0.0 if noop_ok else 1.0)

    print("-" * 60)
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}  global_max_err={max(errors):.3e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
