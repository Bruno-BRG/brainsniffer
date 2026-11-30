"""Pre-specified selection of NEW VitalDB cases (no model results consulted).

Rule (fixed before any download or evaluation):
1. Candidates are VitalDB ``caseid`` > ``min_used_caseid`` that have both
   ``BIS/EEG1_WAV`` and ``BIS/BIS`` in the official track index.
2. Cases whose ``subjectid`` appears in any case ``<= min_used_caseid`` are
   dropped, as are repeated subjects inside the candidate list (the first
   caseid of each subject is kept).
3. The first N candidates in ascending ``caseid`` order are selected.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from brainsniffer.data.vitaldb import (
    DEFAULT_BIS_TRACK,
    DEFAULT_EEG_TRACK,
    VITALDB_TRACK_INDEX_URL,
    _open_gzip_text,
    fetch_vitaldb_subject_map,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USED_MAX_CASEID = 168


def main(n: int, used_max_caseid: int = DEFAULT_USED_MAX_CASEID) -> None:
    subjects = fetch_vitaldb_subject_map()
    used_subjects = {
        subjects[str(c)] for c in range(1, used_max_caseid + 1) if str(c) in subjects
    }
    have: dict[int, set[str]] = {}
    with _open_gzip_text(VITALDB_TRACK_INDEX_URL) as text:
        for row in csv.DictReader(text):
            if row["tname"] in (DEFAULT_EEG_TRACK, DEFAULT_BIS_TRACK):
                have.setdefault(int(row["caseid"]), set()).add(row["tname"])
    both = sorted(c for c, t in have.items() if len(t) == 2 and c > used_max_caseid)
    selected, seen = [], set(used_subjects)
    for c in both:
        s = subjects.get(str(c), f"case:{c}")
        if s in seen:
            continue
        seen.add(s)
        selected.append(c)
        if len(selected) == n:
            break
    prev_path = ROOT / "reports/vitaldb_selection.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}
    out = {
        "rule": __doc__,
        "used_max_caseid": used_max_caseid,
        "n": len(selected),
        "caseids": selected,
        "batch1_caseids": prev.get("batch1_caseids") or prev.get("caseids", []),
        "candidates_with_both_tracks_gt_max": len(both),
    }
    prev_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(len(both), selected[:10], "...", selected[-3:], len(selected))


if __name__ == "__main__":
    n_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 140
    max_arg = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_USED_MAX_CASEID
    main(n_arg, max_arg)
