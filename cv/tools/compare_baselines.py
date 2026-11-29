"""F-SQ-05 baseline experiment: does the standing baseline help the back metric?

Compares, on the SAME labeled reps:
  * one variant per --variant NAME=OUT_DIR (pipeline JSONs run with a given baseline setting),
    metric = spine_flex / lumbar_flex (bottom bulge MINUS the standing baseline)
  * "no-baseline": the raw bottom bulge (spine_bulge / lumbar_bulge) from the first variant

For each: pooled AUC, AUC within each person, and the person split (threshold picked on
--train-subject only, max Youden J, reported on every other person).
Only reps that have a value in EVERY variant are used, so the rows are comparable.

Run from C:\\dev\\grad\\cv:
  uv run python tools\\compare_baselines.py --variant 3frames=..\\out --variant allframes=..\\out\\exp-baseline-all

Small data: two people, one labeler. This shows which baseline separates better on these
reps; it is not an accuracy result and must not be used to set the final threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_labels import LABEL_CANDIDATES, auc, confusion, norm_back, pct, pick_cut  # noqa: E402

FAMILIES = {"spine (full chain)": ("spine_flex", "spine_bulge"),
            "lumbar chain": ("lumbar_flex", "lumbar_bulge")}


def load_labels(path: Path) -> list[dict]:
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if row.get("clip_id"):
                level, name = norm_back(row["back"])
                out.append({"clip": row["clip_id"], "rep": int(row["rep"]), "back": level,
                            "back_name": name, "subject": row.get("subject", "")})
    seen, uniq = set(), []
    for r in out:                                  # one label per rep (first labeler)
        if (r["clip"], r["rep"]) not in seen:
            seen.add((r["clip"], r["rep"]))
            uniq.append(r)
    return uniq


def load_reps(out_dir: Path, clips: set[str]) -> dict:
    reps = {}
    for clip in clips:
        p = out_dir / f"{clip}.json"
        if not p.exists():
            raise SystemExit(f"missing {p}: run the pipeline on {clip} into {out_dir} first")
        for r in json.loads(p.read_text(encoding="utf-8"))["reps"]:
            reps[(clip, r["rep"])] = r
    return reps


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True, metavar="NAME=OUT_DIR")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--train-subject", default="youssef")
    ap.add_argument("--mild-positive", action="store_true")
    a = ap.parse_args(argv)
    min_level = 1 if a.mild_positive else 2
    labels_path = Path(a.labels) if a.labels else next(p for p in LABEL_CANDIDATES if p.exists())
    labels = load_labels(labels_path)
    clips = {r["clip"] for r in labels}
    variants = []
    for v in a.variant:
        name, _, d = v.partition("=")
        variants.append((name, load_reps(Path(d), clips)))
    print(f"labels: {labels_path.resolve()}   positives = back level >= {min_level}")

    for fam, (flex_key, raw_key) in FAMILIES.items():
        # metric value per (variant name) per labeled rep
        series = {name: {} for name, _ in variants}
        series["no-baseline"] = {}
        raw_mismatch = 0
        for lab in labels:
            key = (lab["clip"], lab["rep"])
            for name, reps in variants:
                p = reps.get(key)
                series[name][key] = None if p is None else p.get(flex_key)
            first = variants[0][1].get(key)
            series["no-baseline"][key] = None if first is None else first.get(raw_key)
            raws = [r[key][raw_key] for _, r in variants
                    if r.get(key) is not None and r[key].get(raw_key) is not None]
            raw_mismatch += bool(raws) and max(raws) - min(raws) > 2e-4
        common = [lab for lab in labels
                  if all(series[n][(lab["clip"], lab["rep"])] is not None for n in series)]
        n_drop = len(labels) - len(common)
        print(f"\n=== F-SQ-05 {fam}: {len(common)} reps with a value in every variant "
              f"({n_drop} labeled reps dropped) " + "=" * 8)
        if raw_mismatch:
            print(f"  WARNING: raw bulge differs between variants on {raw_mismatch} reps "
                  f"(variants were not run on the same keyframes)")
        subjects = sorted({lab["subject"] for lab in common if lab["subject"]})
        others = [s for s in subjects if s != a.train_subject]
        head = f"  {'variant':<12s}{'pooled':>7s}" + "".join(f"{'AUC ' + s:>13s}" for s in subjects)
        print(head + f"   {'cut (' + a.train_subject + ')':>14s}  train rec/prec   "
              + "   ".join(f"{s}: TP FP FN  rec  prec" for s in others))
        for name in series:
            rows = [{**lab, "v": series[name][(lab["clip"], lab["rep"])]} for lab in common]
            pos_fn = lambda r: r["back"] >= min_level  # noqa: E731
            pooled = auc([r["v"] for r in rows if pos_fn(r)], [r["v"] for r in rows if not pos_fn(r)])
            line = f"  {name:<12s}{'n/a' if pooled is None else f'{pooled:.2f}':>7s}"
            for s in subjects:
                sr = [r for r in rows if r["subject"] == s]
                k = auc([r["v"] for r in sr if pos_fn(r)], [r["v"] for r in sr if not pos_fn(r)])
                n_p = sum(pos_fn(r) for r in sr)
                line += f"{('n/a' if k is None else f'{k:.2f}') + f' ({n_p}/{len(sr) - n_p})':>13s}"
            train = [r for r in rows if r["subject"] == a.train_subject]
            cut, _ = pick_cut(train, "v", pos_fn)
            if cut is None:
                print(line + "   no threshold (train needs positives and negatives)")
                continue
            _, _, _, _, trec, tprec = confusion(train, "v", cut, pos_fn)
            line += f"   {cut:>14.4f}  {pct(trec)} / {pct(tprec)}"
            for s in others:
                tp, fp, fn, tn, rec, prec = confusion([r for r in rows if r["subject"] == s], "v", cut, pos_fn)
                line += f"   {s}: {tp:2d} {fp:2d} {fn:2d} {pct(rec)} {pct(prec)}"
            print(line)
    print("\nAUC columns: (positives/negatives). Two people, one labeler: a comparison, not a result.")


if __name__ == "__main__":
    main()
