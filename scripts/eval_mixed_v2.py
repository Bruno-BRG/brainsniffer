"""Evaluate the active CNN, mixed CNN (v2), and spectral Random Forest on the two frozen benchmarks.

No training or fine-tuning of checkpoints is performed here. Both CNN checkpoints and the
Figshare-trained spectral Random Forest are evaluated on:
1. Figshare holdout (5 held-out cases, 5,523 windows).
2. Clean locked VitalDB cohort (15 quality-gated unseen participants, 29,199 windows).

Case-level bootstrap B=1000, seed 42, percentiles 2.5/97.5.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from brainsniffer.config import DEFAULT_MIN_SIGNAL_QUALITY, PreprocessConfig, TrainingConfig
from brainsniffer.data.preprocess import load_windows
from brainsniffer.pipeline.baseline import _estimator_parameters, spectral_features
from brainsniffer.pipeline.metrics import prediction_probability
from brainsniffer.pipeline.training import load_checkpoint, predict_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "ativo": "models/brainsniffer_cnn.pt",
    "misto_v2": "models/brainsniffer_corpus_fixed.pt",
}
split = json.loads((ROOT / "reports/vitaldb_new_split.json").read_text())
BENCH = {
    "figshare": [ROOT / f"data/raw/case{c}.mat" for c in (3, 4, 5, 9, 19)],
    "vitaldb": [
        ROOT / "data/vitaldb_external_v2" / f"{c}.npz" for c in split["new_locked_holdout"]
    ],
}


def ewma(x: np.ndarray, span: int) -> np.ndarray:
    a, out, s = 2 / (span + 1), np.empty_like(x), None
    for i, v in enumerate(x):
        s = v if s is None else a * v + (1 - a) * s
        out[i] = s
    return out


def pearson(r: np.ndarray, p: np.ndarray) -> float:
    return float(np.corrcoef(r, p)[0, 1]) if r.size > 2 and p.std() > 0 else float("nan")


def stats(per_case: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    r = np.concatenate([v[0] for v in per_case.values()])
    p = np.concatenate([v[1] for v in per_case.values()])
    return {"mae": float(np.mean(np.abs(r - p))), "pearson": pearson(r, p),
            "pk": float(prediction_probability(r, p))}


def boot(per_case: dict, rng_seed: int = 42, B: int = 1000) -> dict[str, list[float]]:
    rng = np.random.default_rng(rng_seed)
    names = list(per_case)
    vals = {"mae": [], "pearson": [], "pk": []}
    for _ in range(B):
        pick = rng.integers(0, len(names), len(names))
        s = stats({f"{i}_{names[j]}": per_case[names[j]] for i, j in enumerate(pick)})
        for k in vals:
            vals[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
            for k, v in vals.items()}


def _fit_figshare_rf() -> tuple[RandomForestRegressor, PreprocessConfig, float]:
    sidecar = json.loads((ROOT / "models/brainsniffer_cnn.json").read_text(encoding="utf-8"))
    cfg = PreprocessConfig(**{k: v for k, v in sidecar.get("preprocess_config", {}).items()})
    tc = TrainingConfig()
    mq = float(sidecar.get("min_quality", DEFAULT_MIN_SIGNAL_QUALITY))
    train_paths = [ROOT / f"data/raw/{c}.mat" for c in sorted(sidecar["split"]["train_cases"])]
    train_w = load_windows(train_paths, cfg, min_quality=mq)
    features, _ = spectral_features(train_w.signals, cfg.sampling_rate)
    rf = RandomForestRegressor(**_estimator_parameters(tc.seed))
    rf.fit(features, train_w.bis)
    return rf, cfg, mq


def _predict_rf(rf: RandomForestRegressor, signals: np.ndarray, sampling_rate: int) -> np.ndarray:
    features, _ = spectral_features(signals, sampling_rate)
    acc = np.zeros(features.shape[0], dtype=np.float64)
    for est in rf.estimators_:
        acc += est.predict(features)
    return np.clip(acc / len(rf.estimators_), 0.0, 100.0)


def main() -> None:
    torch.set_num_threads(2)
    preds: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
    for mname, mpath in MODELS.items():
        model, config, payload = load_checkpoint(ROOT / mpath, device="cpu")
        mq = float(payload.get("min_quality", DEFAULT_MIN_SIGNAL_QUALITY))
        preds[mname] = {}
        for bname, files in BENCH.items():
            per = {}
            for f in files:
                w = load_windows([f], config, min_quality=mq)
                if not len(w.bis):
                    continue
                y = predict_model(model, w.signals, device="cpu", batch_size=64)
                order = np.argsort(w.start_seconds)
                per[Path(f).stem] = (
                    np.asarray(w.bis, float)[order], np.asarray(y, float)[order])
            preds[mname][bname] = per
            print(mname, bname, len(per), flush=True)

    rf, rf_cfg, rf_mq = _fit_figshare_rf()
    preds["rf_spectral"] = {}
    for bname, files in BENCH.items():
        per = {}
        for f in files:
            w = load_windows([f], rf_cfg, min_quality=rf_mq)
            if not len(w.bis):
                continue
            y = _predict_rf(rf, w.signals, rf_cfg.sampling_rate)
            order = np.argsort(w.start_seconds)
            per[Path(f).stem] = (
                np.asarray(w.bis, float)[order], np.asarray(y, float)[order])
        preds["rf_spectral"][bname] = per
        print("rf_spectral", bname, len(per), flush=True)

    out: dict[str, object] = {
        "retrained": False,
        "note": "no CNN retraining; RF fitted on active train split",
        "bootstrap": {"B": 1000, "seed": 42},
        "results": {},
    }
    all_models = (*MODELS, "rf_spectral")
    for mname in all_models:
        for bname in BENCH:
            per = preds[mname][bname]
            entry = {"n_cases": len(per), "n_windows": int(sum(v[0].size for v in per.values()))}
            for label, span in (("bruto", None), ("span5", 5), ("span10", 10)):
                pc = {c: (v[0], v[1] if span is None else ewma(v[1], span))
                      for c, v in per.items()}
                entry[label] = {**stats(pc), **({"ci95": boot(pc)} if span is None else {})}
            entry["per_case_mae"] = {c: float(np.mean(np.abs(v[0] - v[1]))) for c, v in per.items()}
            out["results"][f"{mname}|{bname}"] = entry  # type: ignore[index]

    paired = {}
    rng = np.random.default_rng(42)
    for bname in BENCH:
        for a, b in (("ativo", "misto_v2"), ("ativo", "rf_spectral")):
            ca, cb = preds[a][bname], preds[b][bname]
            names = [c for c in ca if c in cb]
            d = {
                c: float(
                    np.mean(np.abs(ca[c][0] - ca[c][1]))
                    - np.mean(np.abs(cb[c][0] - cb[c][1]))
                )
                for c in names
            }
            vals = np.array(list(d.values()))
            bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(1000)]
            paired[f"{a}_minus_{b}|{bname}"] = {
                "delta_mae_mean": float(vals.mean()), "ci95": [float(np.percentile(bs, 2.5)),
                                                                 float(np.percentile(bs, 97.5))],
                "cases_b_better": int((vals > 0).sum()), "n": len(vals)}
    out["paired_delta_mae"] = paired
    (ROOT / "reports/mixed_v2_evaluation.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["results"].items():  # type: ignore[union-attr]
        summary = {x: round(v["bruto"][x], 3) for x in ("mae", "pearson", "pk")}
        print(
            k, v["n_cases"], v["n_windows"], summary,
            "span5", round(v["span5"]["mae"], 2), "span10", round(v["span10"]["mae"], 2),
        )
    print(json.dumps(paired, indent=1))


if __name__ == "__main__":
    main()
