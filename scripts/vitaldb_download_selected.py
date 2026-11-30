"""Download the cases listed in reports/vitaldb_selection.json (index read once)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import brainsniffer.data.vitaldb as v

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ids = json.loads((ROOT / "reports/vitaldb_selection.json").read_text())["caseids"]
    wanted = set(ids)
    names = (v.DEFAULT_EEG_TRACK, v.DEFAULT_BIS_TRACK)
    for attempt in range(6):
        index = {}
        try:
            with v._open_gzip_text(v.VITALDB_TRACK_INDEX_URL) as text:
                for row in csv.DictReader(text):
                    c = int(row["caseid"])
                    if c in wanted and row["tname"] in names:
                        index.setdefault(c, {})[row["tname"]] = v.VitalTrack(
                            case_id=c, name=row["tname"], track_id=row["tid"],
                            subject_id=(row.get("subjectid") or row.get("subject_id") or None),
                        )
                break
        except EOFError:
            print('index truncated, retry', attempt, flush=True)
    else:
        raise SystemExit('index download failed')
    v.list_case_tracks = lambda case_id, *, track_names=names: index[int(case_id)]
    subjects = v.fetch_vitaldb_subject_map()
    out = ROOT / "data/vitaldb_new"
    failed = []
    for c in ids:
        try:
            p = v.download_vitaldb_case(c, out, subject_id=subjects.get(str(c)))
            print("ok", c, p.stat().st_size, flush=True)
        except Exception as e:  # keep going; record failures
            failed.append((c, str(e)))
            print("FAIL", c, e, flush=True)
    print("failed", failed)


if __name__ == "__main__":
    main()
