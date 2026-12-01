"""Run every clip in data/clips -> out/results.csv, then check rep counts
against data/clips/labels.csv if it exists.

    uv run python batch.py [--clips ../data/clips] [--no-spine] [--overlay] [--no-plot]
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import load_config  # noqa: E402
from output.writer import csv_rows, write_csv  # noqa: E402
from pipeline import ROOT, analyze_clip, build_spine_runner  # noqa: E402


def label_rep_counts(labels: Path) -> dict[str, int]:
    if not labels.exists():
        return {}
    with open(labels, newline="", encoding="utf-8") as f:
        c = Counter(row["clip_id"].strip() for row in csv.DictReader(f))
    return dict(c)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=str(ROOT / "data" / "clips"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=str(ROOT / "models" / "pose_landmarker_full.task"))
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--no-spine", action="store_true")
    ap.add_argument("--overlay", action="store_true", help="also render overlay videos (slow)")
    ap.add_argument("--no-plot", action="store_true", help="skip the per-clip signal plots")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    runner = None if a.no_spine else build_spine_runner(cfg)
    clips = sorted(p for p in Path(a.clips).glob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi"})
    if not clips:
        raise SystemExit(f"no clips in {a.clips}")

    rows, counts, failed = [], {}, []
    for clip in clips:
        try:
            res = analyze_clip(clip, cfg, a.model, a.out, spine_runner=runner,
                               overlay=a.overlay, plot=not a.no_plot)
            rows += csv_rows(res["clip_id"], res["_reps"])
            counts[res["clip_id"]] = res["summary"]["reps"]
            print(f"ok   {clip.name}: {res['summary']['reps']} reps, {res['summary']['alerts']} alerts")
        except Exception as e:                       # one bad clip must not kill the batch
            failed.append(clip.name)
            print(f"FAIL {clip.name}: {e}")
            traceback.print_exc(limit=1)

    out_csv = Path(a.out) / "results.csv"
    write_csv(out_csv, rows)
    print(f"\nwrote {out_csv} ({len(rows)} rows)")

    labels = label_rep_counts(Path(a.clips) / "labels.csv")
    if labels:
        print("\nrep count check (pipeline vs labels.csv):")
        bad = 0
        for cid in sorted(set(labels) | set(counts)):
            got, want = counts.get(cid), labels.get(cid)
            mark = "ok" if got == want else "MISMATCH"
            bad += mark != "ok"
            print(f"  {cid:<20} pipeline={got}  labels={want}  {mark}")
        print(f"{bad} mismatches")
    if failed:
        print(f"\nfailed clips: {failed}")


if __name__ == "__main__":
    main()
