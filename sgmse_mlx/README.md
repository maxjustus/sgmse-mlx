# SGMSE-MLX

An inference port of [SGMSE](https://github.com/sp-uhh/sgmse) (score-based speech
enhancement / dereverberation) to Apple's [MLX](https://github.com/ml-explore/mlx)
framework. Runs the published PyTorch checkpoints on Apple Silicon (Metal) without
PyTorch or CUDA at inference time.

The original PyTorch code lives in the sibling `sgmse/` package (MIT licensed) and is
kept as a reference and numerical oracle for the test suite. This package (`sgmse_mlx/`)
is a from-scratch MLX reimplementation of the inference path.

## What is ported

Backbones (all four, verified against the PyTorch forward pass with identical weights):

| backbone     | params | parity vs torch (rel err) | checkpoints |
| ------------ | ------ | ------------------------- | ----------- |
| `ncsnpp`     | 65.6M  | ~7e-8 (random) / ~8e-6 (real-weight score) | VoiceBank-DEMAND, WSJ0-CHiME3, WSJ0-REVERB (16k) |
| `ncsnpp_48k` | 64.7M  | ~6e-7 (random) / ~2e-6 (real-weight score) | EARS-WHAM, EARS-Reverb (48k) |
| `ncsnpp_v2`  | 65.6M  | ~3e-6 (random) / ~1e-4 (real-weight score) | Schrödinger-Bridge (SB_VB-DMD), ICASSP'25 objectives |
| `dcunet`     | 3.6M   | ~6e-7 (random) | no public checkpoint (structural parity only) |

SDEs: `ouve` (OUVE), `sbve` (Schrödinger-Bridge VE). Samplers: predictor-corrector (`pc`)
and Schrödinger-Bridge (`sb`, ode/sde). The OUVE black-box ODE sampler (scipy) is not
ported (the published OUVE checkpoints use `pc`).

End-to-end validated against PyTorch on three pretrained models:

- VoiceBank-DEMAND (`ncsnpp`/`ouve`/`pc`, 16k) — injected-noise waveform parity 2.5e-6 (Pearson 1.000000)
- EARS-WHAM (`ncsnpp_48k`/`ouve`/`pc`, 48k) — score parity ~2e-6
- SB_VB-DMD (`ncsnpp_v2`/`sbve`/`ode`, 16k) — 50-step ODE sampler parity 2.7e-2 (Pearson 0.99999991, fp32 accumulation)

## Setup

Inference needs only MLX + audio I/O (MLX >= 0.31, see `sgmse_mlx/requirements.txt`):

```
uv venv .venv
uv pip install --python .venv/bin/python -r sgmse_mlx/requirements.txt
```

Checkpoint conversion (a one-time offline step) additionally needs PyTorch to read the
`.ckpt`/`.pt` and the upstream `sgmse` package to be importable:

```
uv venv .venv-torch
uv pip install --python .venv-torch/bin/python torch numpy mlx pytorch-lightning torchaudio
```

## Pretrained models

`sgmse_mlx/download.py` collates the published checkpoint sources (run `--list`):

| name          | backbone     | sr    | task |
| ------------- | ------------ | ----- | ---- |
| `vb-demand`   | `ncsnpp`     | 16000 | enhancement (VoiceBank-DEMAND) |
| `wsj0-chime3` | `ncsnpp`     | 16000 | enhancement (WSJ0-CHiME3) |
| `wsj0-reverb` | `ncsnpp`     | 16000 | dereverberation (WSJ0-REVERB) |
| `ears-wham`   | `ncsnpp_48k` | 48000 | enhancement (EARS-WHAM) |
| `ears-reverb` | `ncsnpp_48k` | 48000 | dereverberation (EARS-Reverb) |
| `sb-vb-dmd`   | `ncsnpp_v2`  | 16000 | Schrödinger-Bridge (SB_VB-DMD) |

`dcunet` has no published checkpoint (the port is structural only).

## Usage

Pass a model name; it downloads + converts on first use, caches the result, and runs:

```
PYTHONPATH=. python -m sgmse_mlx.enhance --model vb-demand \
    --input noisy.wav --output enhanced.wav
```

```python
from sgmse_mlx.model import ScoreModel
model = ScoreModel.from_pretrained("vb-demand")   # cached after first call
enhanced = model.enhance(noisy_waveform)          # numpy float32, 1-D
```

First use of a given model downloads the checkpoint and converts it, which requires
PyTorch (see "conversion" in Setup) and `gdown` for the Google-Drive checkpoints.
The converted artifacts are cached under `~/.cache/sgmse_mlx` (override with `$SGMSE_CACHE`),
so every later run needs neither network nor torch. The `--sr` for 48 kHz models is applied
automatically from the model registry.

### Explicit / offline conversion

To convert once on a machine with torch and ship just the artifacts (no torch at the
destination), run the steps manually:

```
# download (prints the matching convert command)
PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.download ears-wham --out-dir checkpoints
# convert (folds EMA, transposes convs to NHWC, writes config from hyperparameters)
PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.convert \
    --ckpt checkpoints/ears_wham_48k.ckpt \
    --out-weights ears.safetensors --out-config ears.config.json --sr 48000
# enhance with explicit artifacts (pure MLX, no torch)
PYTHONPATH=. .venv/bin/python -m sgmse_mlx.enhance \
    --weights ears.safetensors --config ears.config.json \
    --input noisy.wav --output enhanced.wav
```

## Tests

Pure-MLX tests (no torch):

```
PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_stft.py
PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_sdes.py
PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_sampling.py
PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_sb_sampler.py
```

Parity tests against the PyTorch reference (need the `.venv-torch` env):

```
PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_layers.py
PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_backbones_decollapsed.py
PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_dcunet.py
```

`tests/verify_integration.py` is an end-to-end parity test against a real checkpoint;
point it at one via `SGMSE_CKPT` / `SGMSE_WEIGHTS` / `SGMSE_CONFIG` (it skips if absent).

## Benchmark

`sgmse_mlx/benchmark.py` times the NCSN++ forward MLX/Metal vs PyTorch/CPU on the same
machine. On an M4 Max the MLX path is ~6.5x faster per forward (93 ms vs 603 ms);
stock PyTorch can't use the Mac GPU at all because the upstream `upfirdn2d` op has only
CUDA + CPU paths (it errors on MPS).

```
PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.benchmark --ckpt checkpoints/vb_demand.ckpt
```

## Notes

- Complex spectrograms are carried as MLX `complex64`; the backbones split to real
  channels internally. STFT/ISTFT are implemented on top of `mlx.core.fft.rfft/irfft`.
- Convolutions are channels-last (NHWC); the converter transposes PyTorch conv weights
  accordingly (`(O,I,kH,kW)->(O,kH,kW,I)`, and `(I,O,kH,kW)->(O,kH,kW,I)` for transposed
  convolutions in DCUNet).
- This is inference only — no training, loss functions, or data pipeline are ported.
