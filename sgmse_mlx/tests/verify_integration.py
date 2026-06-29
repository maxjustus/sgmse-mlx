"""Adversarial integration verification for the SGMSE VoiceBank-DEMAND MLX port.

Run in the PARITY env (torch + mlx + upstream sgmse + sgmse_mlx):

    cd /Users/audio/dev/audio/sgmse-mlx && \
        PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/verify_integration.py

This does NOT reuse the parity agent's own script. It independently:

  1. Re-derives the torch oracle (load_from_checkpoint + eval -> EMA weights) and
     the MLX from_pretrained model, and recomputes SCORE-FN parity on fresh
     random inputs (seed distinct from the parity script). Gate: rel err < 1e-4.

  2. Confirms EMA was actually used: builds the SAME torch architecture with the
     RAW state_dict weights (dnn submodule .eval(), no EMA copy) and shows the
     MLX score matches the EMA oracle but NOT the raw-weights output. If EMA and
     raw are numerically identical everywhere, that is reported explicitly.

  3. Spot-checks 3 converted weights in the safetensors against
     ck['ema']['shadow_params'] (applying the ndim==4 OIHW->OHWI transpose)
     for exact equality, independently of convert.py.
"""
import json
import sys
import types
import warnings

warnings.filterwarnings("ignore")

# torch_pesq is imported at module scope in sgmse/model.py but only used for the
# training PESQ-loss path; it is absent from the parity venv, so stub it.
_stub = types.ModuleType("torch_pesq")
_stub.PesqLoss = object
sys.modules["torch_pesq"] = _stub

import numpy as np
import torch
import mlx.core as mx

from sgmse.model import ScoreModel as TorchSM
from sgmse_mlx.model import ScoreModel as MlxSM

# This parity test needs the VoiceBank-DEMAND checkpoint + its converted
# artifacts. Point it at them via env vars (defaults assume a local ./checkpoints
# dir); the test skips cleanly if the files are absent.
import os

CKPT = os.environ.get("SGMSE_CKPT", "checkpoints/vb_demand.ckpt")
WEIGHTS = os.environ.get("SGMSE_WEIGHTS", "checkpoints/vb_demand.safetensors")
CONFIG = os.environ.get("SGMSE_CONFIG", "checkpoints/vb_demand.config.json")

SCORE_GATE = 1e-4


def to_np(a):
    if isinstance(a, mx.array):
        return np.array(a)
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def rel_err(ref, test):
    ref = to_np(ref)
    test = to_np(test)
    assert ref.shape == test.shape, f"shape mismatch {ref.shape} vs {test.shape}"
    rms = np.sqrt(np.mean(np.abs(ref) ** 2))
    return float(np.abs(ref - test).max() / rms)


def torch_score(model, xt_np, y_np, t_np):
    """ncsnpp score = -dnn(cat([x_t, y], ch), t), using model's CURRENT dnn weights."""
    with torch.no_grad():
        out = model(
            torch.from_numpy(xt_np),
            torch.from_numpy(y_np),
            torch.from_numpy(t_np),
        )
    return to_np(out)


def main():
    discrepancies = []

    missing = [p for p in (CKPT, WEIGHTS, CONFIG) if not os.path.exists(p)]
    if missing:
        print("SKIP verify_integration: missing checkpoint artifacts:")
        for p in missing:
            print(f"  - {p}")
        print("Set SGMSE_CKPT / SGMSE_WEIGHTS / SGMSE_CONFIG, or run convert.py first.")
        return

    # ------------------------------------------------------------------ load
    print("Loading raw ckpt (torch.load, weights_only=False) ...")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    state_dict = ck["state_dict"]
    shadow = ck["ema"]["shadow_params"]
    dnn_names = [k[len("dnn."):] for k in state_dict if k.startswith("dnn.")]
    n_weights = len(dnn_names)
    print(f"  dnn params in state_dict: {n_weights}, ema shadow_params: {len(shadow)}")
    if n_weights != len(shadow):
        discrepancies.append(
            f"dnn param count {n_weights} != shadow_params count {len(shadow)}"
        )

    print("Loading torch oracle (load_from_checkpoint) ...")
    oracle = TorchSM.load_from_checkpoint(CKPT, map_location="cpu", weights_only=False)
    if oracle.backbone != "ncsnpp":
        discrepancies.append(f"oracle backbone is {oracle.backbone}, expected ncsnpp")

    # RAW weights path: load_from_checkpoint leaves dnn = state_dict params.
    # Set ONLY the dnn submodule to eval (disables dropout) WITHOUT triggering
    # the ScoreModel.train() override that copies EMA over the params.
    oracle.dnn.eval()
    raw_in_eval = not oracle.dnn.training
    print(f"  raw model: dnn.training={oracle.dnn.training} (eval={raw_in_eval}), "
          f"_error_loading_ema={oracle._error_loading_ema}")

    print("Loading MLX model (from_pretrained, EMA baked into safetensors) ...")
    mlx_model = MlxSM.from_pretrained(WEIGHTS, CONFIG)
    print(f"  mlx: backbone={mlx_model.backbone} sde={type(mlx_model.sde).__name__} "
          f"t_eps={mlx_model.t_eps}")

    # ------------------------------------------- fresh random score-fn inputs
    # Distinct seed from the parity script (which used 0 / 1234).
    rng = np.random.default_rng(7777)
    B, Fdim, T = 1, 256, 256

    def cplx(shape):
        return (0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))).astype(np.complex64)

    xt_np = cplx((B, 1, Fdim, T))
    y_np = cplx((B, 1, Fdim, T))

    # --------------------------------------------------------------- compute
    # Compute RAW-weights torch score FIRST (dnn still holds state_dict params).
    tvals = (0.03, 0.3, 0.6, 1.0)
    raw_scores = {}
    for tv in tvals:
        t_np = np.array([tv], dtype=np.float32)
        raw_scores[tv] = torch_score(oracle, xt_np, y_np, t_np)

    # Now flip the oracle into EMA mode: ScoreModel.eval() runs ema.store +
    # ema.copy_to, overwriting dnn with the EMA shadow params (upstream path).
    oracle.eval()
    ema_in_eval = not oracle.dnn.training
    print(f"  ema model: dnn.training={oracle.dnn.training} (eval={ema_in_eval})")

    ema_scores = {}
    mlx_scores = {}
    for tv in tvals:
        t_np = np.array([tv], dtype=np.float32)
        ema_scores[tv] = torch_score(oracle, xt_np, y_np, t_np)
        sm = mlx_model(mx.array(xt_np), mx.array(y_np), mx.array(t_np))
        mx.eval(sm)
        mlx_scores[tv] = to_np(sm)

    # --------------------------------------------------------- TEST 1: parity
    print("\n=== TEST 1: score-fn parity (MLX vs torch EMA oracle) ===")
    ema_vs_mlx = {tv: rel_err(ema_scores[tv], mlx_scores[tv]) for tv in tvals}
    for tv in tvals:
        print(f"  t={tv:<5} rel err = {ema_vs_mlx[tv]:.3e}")
    score_fn_rel_err = max(ema_vs_mlx.values())
    score_pass = score_fn_rel_err < SCORE_GATE
    print(f"  MAX score-fn rel err = {score_fn_rel_err:.3e}  (gate < {SCORE_GATE:g}) "
          f"-> {'PASS' if score_pass else 'FAIL'}")
    if not score_pass:
        discrepancies.append(
            f"score-fn rel err {score_fn_rel_err:.3e} exceeds gate {SCORE_GATE:g}"
        )

    # ----------------------------------------------------- TEST 2: EMA used?
    print("\n=== TEST 2: confirm EMA actually used (raw must differ) ===")
    # How much do EMA and raw torch outputs differ (independent of MLX)?
    ema_vs_raw = {tv: rel_err(ema_scores[tv], raw_scores[tv]) for tv in tvals}
    # MLX vs raw: should be LARGE if EMA materially differs.
    raw_vs_mlx = {tv: rel_err(raw_scores[tv], mlx_scores[tv]) for tv in tvals}
    for tv in tvals:
        print(f"  t={tv:<5} ema_vs_raw={ema_vs_raw[tv]:.3e}  raw_vs_mlx={raw_vs_mlx[tv]:.3e}")

    max_ema_vs_raw = max(ema_vs_raw.values())
    min_raw_vs_mlx = min(raw_vs_mlx.values())

    # Independent count: how many of the 647 params differ between EMA and raw.
    n_diff = 0
    n_same = 0
    same_names = []
    for i, name in enumerate(dnn_names):
        raw = state_dict["dnn." + name].detach().cpu().numpy()
        ema = shadow[i].detach().cpu().numpy()
        if np.array_equal(raw, ema):
            n_same += 1
            same_names.append(name)
        else:
            n_diff += 1
    print(f"  params where EMA != raw: {n_diff}/{n_weights}; identical: {n_same}")
    if same_names:
        print(f"  identical-param names: {same_names}")

    ema_materially_differs = max_ema_vs_raw > SCORE_GATE
    mlx_matches_ema = score_pass
    mlx_not_raw = min_raw_vs_mlx > SCORE_GATE

    if not ema_materially_differs:
        print("  WARNING: EMA and raw produce numerically identical scores; "
              "cannot distinguish EMA from raw weights.")
        discrepancies.append("EMA and raw outputs are numerically identical "
                             "(cannot prove EMA was used)")

    ema_confirmed = bool(ema_materially_differs and mlx_matches_ema and mlx_not_raw)
    print(f"  ema_materially_differs={ema_materially_differs} "
          f"(max ema_vs_raw={max_ema_vs_raw:.3e})")
    print(f"  mlx_matches_ema={mlx_matches_ema}  mlx_not_raw={mlx_not_raw} "
          f"(min raw_vs_mlx={min_raw_vs_mlx:.3e})")
    print(f"  EMA_CONFIRMED = {ema_confirmed}")
    if not ema_confirmed and ema_materially_differs:
        if not mlx_not_raw:
            discrepancies.append("MLX score matches RAW weights, not EMA")

    # --------------------------------------------- TEST 3: weight spot-checks
    print("\n=== TEST 3: spot-check converted weights vs shadow_params ===")
    loaded = mx.load(WEIGHTS)
    if len(loaded) != n_weights:
        discrepancies.append(
            f"safetensors has {len(loaded)} tensors, expected {n_weights}"
        )

    # Pick 3 names independently: first 4-D conv (transpose path), last 4-D conv,
    # first 1-D tensor (copy path).
    ndim_of = {name: shadow[i].dim() for i, name in enumerate(dnn_names)}
    four_d = [n for n in dnn_names if ndim_of[n] == 4]
    one_d = [n for n in dnn_names if ndim_of[n] == 1]
    picks = []
    if four_d:
        picks.append(four_d[0])
        if four_d[-1] != four_d[0]:
            picks.append(four_d[-1])
    if one_d:
        picks.append(one_d[0])
    name_to_idx = {name: i for i, name in enumerate(dnn_names)}

    all_match = True
    for name in picks:
        idx = name_to_idx[name]
        ema = shadow[idx].detach().cpu().numpy()
        expected = ema.transpose(0, 2, 3, 1) if ema.ndim == 4 else ema
        if name not in loaded:
            all_match = False
            discrepancies.append(f"spot-check: '{name}' missing from safetensors")
            print(f"  {name}: MISSING from safetensors")
            continue
        actual = np.array(loaded[name])
        shape_ok = actual.shape == expected.shape
        exact = shape_ok and np.array_equal(actual, expected)
        # Also confirm it is NOT the raw (when EMA differs there).
        raw = state_dict["dnn." + name].detach().cpu().numpy()
        raw_expected = raw.transpose(0, 2, 3, 1) if raw.ndim == 4 else raw
        differs_from_raw = not np.array_equal(actual, raw_expected)
        print(f"  {name}: ndim={ema.ndim} torch{tuple(ema.shape)} -> mlx{tuple(actual.shape)} "
              f"| exact_eq_ema={exact} differs_from_raw={differs_from_raw}")
        if not exact:
            all_match = False
            discrepancies.append(
                f"spot-check: '{name}' does not exactly equal transposed EMA shadow param"
            )
    print(f"  spot-check all exact = {all_match}")

    # --------------------------------------------------------------- verdict
    verdict_pass = bool(score_pass and ema_confirmed and all_match)
    print("\n=== SUMMARY ===")
    print(f"score_fn_rel_err = {score_fn_rel_err:.3e}  (gate < {SCORE_GATE:g})")
    print(f"ema_confirmed    = {ema_confirmed}")
    print(f"spot_check_ok    = {all_match}")
    print(f"VERDICT_PASS     = {verdict_pass}")
    if discrepancies:
        print("discrepancies:")
        for d in discrepancies:
            print(f"  - {d}")

    print("RESULT_JSON " + json.dumps({
        "verdict_pass": verdict_pass,
        "score_fn_rel_err": score_fn_rel_err,
        "score_fn_rel_err_per_t": {str(k): v for k, v in ema_vs_mlx.items()},
        "ema_confirmed": ema_confirmed,
        "max_ema_vs_raw": max_ema_vs_raw,
        "min_raw_vs_mlx": min_raw_vs_mlx,
        "n_params_ema_differs_from_raw": n_diff,
        "n_params_identical": n_same,
        "spot_check_ok": all_match,
        "n_weights": n_weights,
        "discrepancies": discrepancies,
    }))


if __name__ == "__main__":
    main()
