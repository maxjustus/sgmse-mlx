"""STFT / ISTFT and spectrogram-transform pipeline for the MLX port.

Mirrors the torch semantics used in ``sgmse/data_module.py`` and
``sgmse/util/other.py``:

- ``torch.hann_window(n_fft, periodic=True)`` and its square root,
- ``torch.stft(..., center=True, return_complex=True, normalized=False,
  onesided=True, pad_mode='reflect')``,
- ``torch.istft`` (COLA overlap-add with window-squared normalization),
- ``SpecsDataModule.spec_fwd`` / ``spec_back``,
- ``other.pad_spec``.

Complex spectrograms are carried as MLX ``complex64`` arrays of shape
``(..., F, T)`` (frequency before time), matching the upstream torch tensors.
"""
import math

import mlx.core as mx


def get_window(window_type, n_fft):
    """Real analysis window, matching ``sgmse.data_module.get_window``.

    'hann' is the periodic Hann window ``w[n] = 0.5 - 0.5*cos(2*pi*n/n_fft)``
    (i.e. ``torch.hann_window(n_fft, periodic=True)``); 'sqrthann' is its
    elementwise square root. Upstream ``SpecsDataModule`` defaults to 'hann'.
    """
    n = mx.arange(n_fft).astype(mx.float32)
    hann = 0.5 - 0.5 * mx.cos(2.0 * math.pi * n / n_fft)
    if window_type == "hann":
        return hann
    elif window_type == "sqrthann":
        return mx.sqrt(hann)
    else:
        raise NotImplementedError(f"Window type {window_type} not implemented!")


def _reflect_pad(x, left, right):
    """Reflect-pad the last axis (no edge-sample repeat), matching torch's
    ``pad_mode='reflect'`` / ``numpy.pad(mode='reflect')``."""
    L = x.shape[-1]
    parts = []
    if left > 0:
        left_idx = left - mx.arange(left)            # left, left-1, ..., 1
        parts.append(x[..., left_idx])
    parts.append(x)
    if right > 0:
        right_idx = (L - 2) - mx.arange(right)        # L-2, L-3, ..., L-right-1
        parts.append(x[..., right_idx])
    return mx.concatenate(parts, axis=-1)


def stft(x, n_fft, hop_length, window, center=True):
    """Short-time Fourier transform replicating ``torch.stft(..., center=True,
    return_complex=True, normalized=False, onesided=True, pad_mode='reflect')``.

    ``x`` has shape ``(..., L)``; returns complex64 of shape ``(..., F, T)``
    where ``F = n_fft//2 + 1``.
    """
    if center:
        pad = n_fft // 2
        x = _reflect_pad(x, pad, pad)
    L = x.shape[-1]
    num_frames = 1 + (L - n_fft) // hop_length
    frame_idx = (mx.arange(num_frames) * hop_length)[:, None] + mx.arange(n_fft)[None, :]
    frames = x[..., frame_idx]                # (..., num_frames, n_fft)
    frames = frames * window
    spec = mx.fft.rfft(frames, n=n_fft, axis=-1)  # (..., num_frames, F)
    return mx.swapaxes(spec, -1, -2)              # (..., F, num_frames)


def istft(spec, n_fft, hop_length, window, center=True, length=None):
    """Inverse STFT replicating ``torch.istft``: per-frame irfft, synthesis
    windowing, overlap-add, division by the overlap-add of ``window**2`` (COLA),
    removal of the ``n_fft//2`` center padding, then trim/pad to ``length``.

    ``spec`` has shape ``(..., F, T)``; returns real float32 of shape ``(..., N)``.
    """
    spec = mx.swapaxes(spec, -1, -2)             # (..., num_frames, F)
    num_frames = spec.shape[-2]
    frames = mx.fft.irfft(spec, n=n_fft, axis=-1)  # (..., num_frames, n_fft) real
    frames = frames * window

    expected_len = n_fft + hop_length * (num_frames - 1)
    scatter_idx = ((mx.arange(num_frames) * hop_length)[:, None]
                   + mx.arange(n_fft)[None, :]).reshape(-1)  # (num_frames*n_fft,)

    batch_shape = frames.shape[:-2]
    flat_frames = frames.reshape(*batch_shape, num_frames * n_fft)
    out = mx.zeros((*batch_shape, expected_len), dtype=frames.dtype)
    out = out.at[..., scatter_idx].add(flat_frames)

    win_sq = (window * window)
    win_sq_frames = mx.broadcast_to(win_sq, (num_frames, n_fft)).reshape(-1)
    env = mx.zeros((expected_len,), dtype=frames.dtype)
    env = env.at[scatter_idx].add(win_sq_frames)

    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = expected_len - n_fft // 2
    else:
        end = expected_len
    end = min(end, expected_len)

    out = out[..., start:end] / env[start:end]

    if length is not None and out.shape[-1] < length:
        pad_amt = length - out.shape[-1]
        out = mx.pad(out, [(0, 0)] * (out.ndim - 1) + [(0, pad_amt)])
    return out


def _from_polar(mag, angle):
    """Rebuild a complex64 array from real magnitude and phase angle."""
    return mag * mx.cos(angle) + 1j * (mag * mx.sin(angle))


def _angle(spec):
    return mx.arctan2(spec.imag, spec.real)


def spec_fwd(spec, factor=0.15, exponent=0.5, transform_type="exponent"):
    """Forward spectrogram transform, mirroring ``SpecsDataModule.spec_fwd``."""
    if transform_type == "exponent":
        if exponent != 1:
            spec = _from_polar(mx.abs(spec) ** exponent, _angle(spec))
        spec = spec * factor
    elif transform_type == "log":
        spec = _from_polar(mx.log(1 + mx.abs(spec)), _angle(spec)) * factor
    elif transform_type == "none":
        pass
    else:
        raise NotImplementedError(f"Transform type {transform_type} not implemented!")
    return spec


def spec_back(spec, factor=0.15, exponent=0.5, transform_type="exponent"):
    """Inverse spectrogram transform, mirroring ``SpecsDataModule.spec_back``."""
    if transform_type == "exponent":
        spec = spec / factor
        if exponent != 1:
            spec = _from_polar(mx.abs(spec) ** (1 / exponent), _angle(spec))
    elif transform_type == "log":
        spec = spec / factor
        spec = _from_polar(mx.exp(mx.abs(spec)) - 1, _angle(spec))
    elif transform_type == "none":
        pass
    else:
        raise NotImplementedError(f"Transform type {transform_type} not implemented!")
    return spec


def pad_spec(Y, mode="zero_pad"):
    """Pad the time axis (last dim) of ``(B, C, F, T)`` up to the next multiple
    of 64, mirroring ``sgmse.util.other.pad_spec``.

    Only ``T`` is padded (upstream uses ``ZeroPad2d((0, num_pad, 0, 0))``); ``F``
    is left untouched (it is already 256 = 4*64 for the default n_fft=510).
    """
    T = Y.shape[3]
    num_pad = (64 - T % 64) % 64
    if num_pad == 0:
        return Y
    if mode == "zero_pad":
        return mx.pad(Y, [(0, 0), (0, 0), (0, 0), (0, num_pad)])
    elif mode == "reflection":
        return _reflect_pad(Y, 0, num_pad)
    elif mode == "replication":
        return mx.pad(Y, [(0, 0), (0, 0), (0, 0), (0, num_pad)], mode="edge")
    else:
        raise NotImplementedError("This function hasn't been implemented yet.")
