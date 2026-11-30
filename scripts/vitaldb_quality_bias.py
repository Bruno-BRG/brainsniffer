"""Quality gates x error and offline x causal replay on the 15 frozen VitalDB cases.

No training. For each checkpoint (active, mixed) and each case this reports:
* the corpus quality-gate audit of the case (it was never applied to the holdout);
* offline predictions (historical protocol: non-finite samples linearly interpolated);
* causal replay in 5 s chunks (windows with non-finite samples are rejected), paired
  with the offline windows of the same start, so coverage and the effect of the
  imputation can be measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from brainsniffer.config import DEFAULT_MIN_SIGNAL_QUALITY
from brainsniffer.data.corpus import audit_corpus_case
from brainsniffer.data.mat_reader import load_case
from brainsniffer.data.preprocess import make_windows
from brainsniffer.pipeline.metrics import compute_metrics, prediction_probability
from brainsniffer.pipeline.realtime import RealtimeEstimator
from brainsniffer.pipeline.training import load_checkpoint, predict_model

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "ativo": ROOT / "models/brainsniffer_cnn.pt",
    "misto": ROOT / "models/brainsniffer_corpus_fixed.pt",
}


def _metrics(ref: list[float], pred: list[float]) -> dict[str, float] | None:
    if len(ref) < 2:
        return None
    r, p = np.asarray(ref, dtype=float), np.asarray(pred, dtype=float)
    out = compute_metrics(r, p)
    return {
        "n": int(r.size),
        "mae": float(out["mae"]),
        "pearson": float(out["pearson_r"]),
        "pk": float(prediction_probability(r, p)),
    }


def main() -> None:
    torch.set_num_threads(2)
    files = sorted((ROOT / "data/vitaldb_external_v2").glob("vitaldb_case*.npz"))
    audits = {}
    for path in files:
        rec = audit_corpus_case(path, role="holdout")
        audits[path.stem] = {
            "gate_status": rec["quality_status"],
            "reasons": rec["exclusion_reasons"],
            "max_gap_s": rec["signal"]["max_nonfinite_gap_seconds"],
            "finite_fraction": rec["signal"]["finite_fraction"],
            "quality_global": rec["signal"]["quality_global"],
            "bis_valid_fraction": rec["bis"]["valid_fraction"],
            "duration_s": rec["duration_seconds"],
        }
        print(path.stem, audits[path.stem], flush=True)

    arrays: dict[str, np.ndarray] = {}
    result: dict[str, object] = {
        "scope": "research_only",
        "retrained": False,
        "min_quality": DEFAULT_MIN_SIGNAL_QUALITY,
        "audits": audits,
        "arms": {},
    }
    for arm, ckpt in CHECKPOINTS.items():
        model, config, _ = load_checkpoint(ckpt, device="cpu")
        window = config.window_seconds
        rows = {}
        for path in files:
            case = load_case(path)
            windows = make_windows(case, config, min_quality=DEFAULT_MIN_SIGNAL_QUALITY)
            preds = predict_model(model, windows.signals, device="cpu", batch_size=64)
            starts = np.rint(windows.start_seconds * case.sampling_rate).astype(int)
            offline = dict(zip(starts.tolist(), (float(x) for x in preds)))
            ref_of = dict(zip(starts.tolist(), (float(x) for x in windows.bis)))
            # Causal replay with a fail-closed gateway: the live path refuses non-finite
            # samples, so a 5 s chunk containing any is dropped and the estimator is
            # reset (mark_stale); the stream then needs a fresh window to resume.
            estimator = RealtimeEstimator(
                model, config, stride_seconds=window,
                min_quality=DEFAULT_MIN_SIGNAL_QUALITY, device="cpu",
            )
            chunk = config.window_samples
            r_ref, r_rep, r_off = [], [], []
            for k in range(case.eeg.size // chunk):
                block = case.eeg[k * chunk : (k + 1) * chunk]
                if not np.isfinite(block).all():
                    estimator.mark_stale()
                    continue
                for p in estimator.push(block):
                    if p.raw_bis is None or k * chunk not in offline:
                        continue
                    r_ref.append(ref_of[k * chunk])
                    r_rep.append(float(p.raw_bis))
                    r_off.append(offline[k * chunk])
            rows[path.stem] = {
                "offline_windows": len(offline),
                "replay_windows": len(r_ref),
                "coverage": len(r_ref) / len(offline) if offline else None,
                "offline_all": _metrics(list(ref_of.values()), list(offline.values())),
                "offline_on_replay_windows": _metrics(r_ref, r_off),
                "replay": _metrics(r_ref, r_rep),
                "max_abs_diff_replay_offline": (
                    float(np.max(np.abs(np.array(r_rep) - np.array(r_off)))) if r_ref else None
                ),
            }
            all_ref, all_off = list(ref_of.values()), list(offline.values())
            arrays[f"{arm}|{path.stem}|offline"] = np.array([all_ref, all_off])
            arrays[f"{arm}|{path.stem}|replay"] = np.array([r_ref, r_off, r_rep])
            print(arm, path.stem, rows[path.stem]["coverage"], flush=True)
        result["arms"][arm] = rows  # type: ignore[index]

    np.savez_compressed(ROOT / "tmp/vitaldb_quality_bias_windows.npz", **arrays)
    out = ROOT / "reports/vitaldb_quality_bias.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
