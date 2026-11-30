"""Audit the newly downloaded VitalDB cases and split the passing ones (fixed rule).

Rule fixed before any model is evaluated on these cases:
- Existing cases in ``data/vitaldb_train_v2`` and previously locked cases in
  ``data/vitaldb_external_v2`` (excluding the 15 historical ``data/vitaldb`` cases)
  are re-audited under the strengthened ``CorpusQualityConfig`` gates so that
  ``BIS = 0`` / dead-channel outliers are quarantined cleanly (never moving a
  previously locked case into development).
- Newly downloaded candidates in ``data/vitaldb_new`` (``caseid > 168``) are audited
  under the same fixed gates, sorted by ``caseid``, and every third passing case
  (positions 3, 6, 9, ...) goes to the locked holdout while the rest go to
  ``data/vitaldb_train_v2``.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from brainsniffer.data.corpus import audit_corpus_case

ROOT = Path(__file__).resolve().parents[1]


def _case_num(path: Path) -> int:
    return int(re.findall(r"\d+", path.stem)[0])


def main() -> None:
    hist_names = {p.name for p in (ROOT / "data/vitaldb").glob("vitaldb_case*.npz")}
    train2 = ROOT / "data/vitaldb_train_v2"
    ext2 = ROOT / "data/vitaldb_external_v2"
    quarantine_dir = ROOT / "data/vitaldb_quarantined"
    for d in (train2, ext2, quarantine_dir):
        d.mkdir(exist_ok=True)

    # Re-audit existing previously locked cases (keep passing, quarantine outliers).
    existing_locked = sorted(
        (p for p in ext2.glob("vitaldb_case*.npz") if p.name not in hist_names),
        key=_case_num,
    )
    retained_locked: list[Path] = []
    quarantined_locked: list[dict[str, object]] = []
    for path in existing_locked:
        rec = audit_corpus_case(path, role="frozen_external")
        if rec["quality_status"] == "include":
            retained_locked.append(path)
        else:
            quarantined_locked.append(
                {
                    "case": path.stem,
                    "status": rec["quality_status"],
                    "reasons": rec["exclusion_reasons"],
                    "group_id": rec.get("group_id"),
                    "duration_s": rec.get("duration_seconds"),
                    "accepted_windows": rec.get("windows", {}).get("accepted_windows"),
                }
            )
            shutil.move(str(path), str(quarantine_dir / path.name))

    # Audit newly downloaded candidates (caseid > 168) and split 2:1.
    new = sorted(
        (ROOT / "data/vitaldb_new").glob("vitaldb_case*.npz"),
        key=_case_num,
    )
    records, passing = [], []
    for path in new:
        rec = audit_corpus_case(path, role="new_candidate")
        records.append(
            {
                "case": path.stem,
                "status": rec["quality_status"],
                "reasons": rec["exclusion_reasons"],
                "group_id": rec.get("group_id"),
                "duration_s": rec.get("duration_seconds"),
                "accepted_windows": rec.get("windows", {}).get("accepted_windows"),
            }
        )
        if rec["quality_status"] == "include":
            passing.append(path)
        else:
            shutil.copy2(path, quarantine_dir / path.name)

    new_locked = passing[2::3]
    new_dev = [p for p in passing if p not in new_locked]
    for p in new_dev:
        shutil.copy2(p, train2 / p.name)
    for p in new_locked:
        shutil.copy2(p, ext2 / p.name)

    # Also record full current dev pool audit status under the strengthened gates.
    all_dev_audit = []
    for path in sorted(train2.glob("vitaldb_case*.npz"), key=_case_num):
        rec = audit_corpus_case(path, role="development_pool")
        all_dev_audit.append(
            {
                "case": path.stem,
                "status": rec["quality_status"],
                "reasons": rec["exclusion_reasons"],
            }
        )
    all_locked = sorted(
        (p for p in ext2.glob("vitaldb_case*.npz") if p.name not in hist_names),
        key=_case_num,
    )
    out = {
        "batch2_downloaded": len(new),
        "batch2_pass": len(passing),
        "batch2_quarantine": len(new) - len(passing),
        "batch2_dev": [p.stem for p in new_dev],
        "batch2_locked": [p.stem for p in new_locked],
        "batch1_locked_retained": [p.stem for p in retained_locked],
        "batch1_locked_quarantined": quarantined_locked,
        "eligible_dev_vitaldb": [
            r["case"] for r in all_dev_audit if r["status"] == "include"
        ],
        "quarantined_dev_vitaldb": [
            r["case"] for r in all_dev_audit if r["status"] != "include"
        ],
        "new_dev": [
            r["case"] for r in all_dev_audit if r["status"] == "include"
        ],
        "new_locked_holdout": [p.stem for p in all_locked],
        "records": records,
    }
    (ROOT / "reports/vitaldb_new_split.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(
        {
            "batch2_downloaded": len(new),
            "batch2_pass": len(passing),
            "batch2_dev": len(new_dev),
            "batch2_locked": len(new_locked),
            "total_eligible_dev_vitaldb": len(out["eligible_dev_vitaldb"]),
            "total_locked_holdout": len(all_locked),
        }
    )


if __name__ == "__main__":
    main()
