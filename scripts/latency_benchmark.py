"""Processing-time evidence for the causal chain (CPU only, no training).

Measures, for the mixed checkpoint, (i) per-emission latency of the streaming
estimator with a 1 s stride (filter + window + CNN forward), (ii) the CNN
forward alone, and (iii) the wall time of a causal replay of a whole recording
against its duration. Synthetic noise is used for (i)-(ii) because latency does
not depend on the signal; (iii) uses real Figshare case 19 (never trained on).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from brainsniffer.config import DEFAULT_MIN_SIGNAL_QUALITY
from brainsniffer.data.mat_reader import load_case
from brainsniffer.pipeline.benchmark import benchmark_latency
from brainsniffer.pipeline.realtime import RealtimeEstimator
from brainsniffer.pipeline.training import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models/brainsniffer_corpus_fixed.pt"


def pct(x: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(x), q))


def main() -> None:
    out: dict[str, object] = {
        "scope": "research_only",
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "cpu": platform.processor(),
        "cpu_model": "AMD Ryzen 5 8500G (6 cores / 12 threads), 32 GB RAM",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "runs": {},
    }
    for threads in (1, 4):
        torch.set_num_threads(threads)
        model, config, _ = load_checkpoint(CKPT, device="cpu")
        model.eval()
        # warm-up so the first call does not carry allocator/JIT cost
        benchmark_latency(model, config, iterations=3, stride_seconds=1.0)
        res = benchmark_latency(model, config, iterations=200, stride_seconds=1.0)
        # CNN forward alone on one window
        x = torch.randn(1, 1, config.window_samples)
        fw = []
        with torch.no_grad():
            for _ in range(20):
                model(x)
            for _ in range(500):
                t = time.perf_counter()
                model(x)
                fw.append((time.perf_counter() - t) * 1000)
        # replay of a whole real recording (Figshare case 19), stride 1 s
        case_path = ROOT / "data/raw/case19.mat"
        case = load_case(case_path)
        est = RealtimeEstimator(model, config, stride_seconds=1.0,
                                min_quality=DEFAULT_MIN_SIGNAL_QUALITY, device="cpu")
        step = int(config.sampling_rate)
        emitted = 0
        t0 = time.perf_counter()
        for s in range(0, case.eeg.size - step + 1, step):
            emitted += len(est.push(case.eeg[s : s + step]))
        wall = time.perf_counter() - t0
        dur = case.eeg.size / config.sampling_rate
        out["runs"][f"threads_{threads}"] = {
            "emission_p50_ms": res.prediction_p50_ms,
            "emission_p95_ms": res.prediction_p95_ms,
            "chunk_p50_ms": res.chunk_p50_ms,
            "chunk_p95_ms": res.chunk_p95_ms,
            "budget_fraction_p95_of_1s": res.realtime_budget_fraction_p95,
            "forward_only_p50_ms": pct(fw, 50),
            "forward_only_p95_ms": pct(fw, 95),
            "replay_case": case_path.name,
            "replay_recording_seconds": dur,
            "replay_wall_seconds": wall,
            "replay_speedup_x": dur / wall,
            "replay_emissions": emitted,
            "parameters": int(sum(p.numel() for p in model.parameters())),
        }
        print(threads, json.dumps(out["runs"][f"threads_{threads}"], indent=1), flush=True)
    path = ROOT / "reports/latency_benchmark.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
