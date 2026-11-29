"""Compare hand labels (labels.csv) with the pipeline's per-clip JSON.

Reads:
  data/labels-template.csv   one row per rep, judged from the raw video
                             (falls back to data/clips/labels.csv; or pass --labels)
  out/<clip_id>.json         written by pipeline.py / check_real_clip.py
  config/thresholds.yaml     current fault thresholds (via core.config.load_config)

Prints, per fault:
  * how the free-text labels were mapped (so nothing is silently guessed)
  * every rep ranked by the metric, with its label
  * AUC: chance that a random positive rep scores higher than a random negative one
         (0.5 = no better than a coin, 1.0 = perfectly separated, threshold-free),
         pooled over all clips, then within each clip (and within each `setup`, if the
         labels CSV has an optional `setup` column, e.g. selfie_right / selfie_left)
  * recall / precision at the CURRENT warn and danger thresholds
  * a threshold sweep (TP / FP / FN at every useful cut point)
  * Cohen's kappa per field, if a rep has labels from two different labelers
  * person split (optional `subject` column): AUC within each person, and a threshold
    picked on --train-subject's reps only (max Youden J), reported on every other person

Run from C:\\dev\\grad\\cv:
  uv run python tools\\eval_labels.py
  uv run python tools\\eval_labels.py --mild-positive      (count "a bit" as a fault too)

Small data warning: a handful of reps from one person is a smoke test, not a result.
Never pick a threshold from the same reps you report the result on.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

CV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CV_DIR))

from core.config import load_config  # noqa: E402

ROOT = CV_DIR.parent
LABEL_CANDIDATES = [ROOT / "data" / "labels-template.csv",   # C:\\dev\\grad\\data\\labels-template.csv
                    ROOT / "data" / "clips" / "labels.csv"]


# ---------------------------------------------------------------- label vocabulary
# Ordinal: 0 = no fault, 1 = mild, 2 = clear fault.
# "rounded_descent" = rounded during the descent but fine at the bottom. v1 only measures
# the bottom keyframes, so it counts as 0 here and is listed separately.
def norm_back(raw: str) -> tuple[int, str]:
    s = " ".join(raw.lower().split())
    if s.startswith("straig"):                       # also catches the "straignt" typo
        return 0, "straight"
    if "descent" in s or ("beginning" in s and ("okay" in s or "ok" in s or "fine" in s)):
        return 0, "rounded_descent"                  # "rounded_descent" or the free-text version
    if s.startswith("rounded") and ("a bit" in s or "slight" in s or "mild" in s):
        return 1, "mild"
    if s.startswith("rounded"):
        return 2, "rounded"
    if s in ("mild",):
        return 1, "mild"
    raise ValueError(f"unknown back label: {raw!r}")


def norm_lean(raw: str) -> tuple[int, str]:
    s = " ".join(raw.lower().split())
    if s.startswith("norm"):                         # "normal", "norm", "normal a bit"
        return 0, "normal"
    if s.startswith("forward") and ("a bit" in s or "slight" in s or "mild" in s):
        return 1, "mild"
    if s.startswith("forward"):
        return 2, "forward"
    if s in ("mild",):
        return 1, "mild"
    raise ValueError(f"unknown lean label: {raw!r}")


def norm_depth(raw: str) -> tuple[int, str]:
    s = raw.strip().lower()
    if s in ("yes", "y", "ok"):
        return 0, "deep_enough"
    if s in ("no", "n"):
        return 2, "too_shallow"
    raise ValueError(f"unknown depth_ok label: {raw!r}")


FIELDS = {"back": norm_back, "lean": norm_lean, "depth_ok": norm_depth}


# ---------------------------------------------------------------- metrics
def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def confusion(rows, key, thr, positive):
    tp = fp = fn = tn = 0
    for r in rows:
        v = r[key]
        if v is None:
            continue
        pred, true = v >= thr, positive(r)
        tp += pred and true
        fp += pred and not true
        fn += (not pred) and true
        tn += (not pred) and not true
    rec = tp / (tp + fn) if tp + fn else None
    prec = tp / (tp + fp) if tp + fp else None
    return tp, fp, fn, tn, rec, prec


def pct(x):
    return "  n/a" if x is None else f"{100 * x:4.0f}%"


def pick_cut(rows, key, positive):
    """Threshold chosen on TRAIN reps only: max Youden's J (recall + specificity - 1);
    ties -> higher recall, then fewer false alarms. Returns (cut, J) or (None, None)."""
    vals = sorted({r[key] for r in rows})
    if not any(positive(r) for r in rows) or all(positive(r) for r in rows) or len(vals) < 2:
        return None, None
    best = None
    for c in [(x + y) / 2 for x, y in zip(vals, vals[1:])]:
        tp, fp, fn, tn, rec, _ = confusion(rows, key, c, positive)
        j = rec + tn / (tn + fp) - 1
        score = (round(j, 9), rec, -fp)
        if best is None or score > best[0]:
            best = (score, c, j)
    return best[1], best[2]


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


# ---------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=None,
                    help="labels CSV (default: first that exists of " +
                         ", ".join(str(p) for p in LABEL_CANDIDATES) + ")")
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--mild-positive", action="store_true",
                    help='count mild labels ("a bit") as positives')
    ap.add_argument("--train-subject", default="youssef",
                    help="person split: pick each threshold on this subject's reps only and "
                         "report it on every other subject (needs a `subject` column)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    fc = cfg["faults"]
    min_level = 1 if a.mild_positive else 2

    # ---- labels
    if a.labels:
        labels_path = Path(a.labels)
    else:
        labels_path = next((p for p in LABEL_CANDIDATES if p.exists()), LABEL_CANDIDATES[0])
    if not labels_path.exists():
        raise SystemExit(f"labels file not found: {labels_path.resolve()}")
    print(f"labels: {labels_path.resolve()}")
    labels = []
    with open(labels_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if not row.get("clip_id"):
                continue
            rec = {"clip": row["clip_id"], "rep": int(row["rep"]), "labeler": row.get("labeler", ""),
                   "notes": row.get("notes", ""), "setup": row.get("setup", ""),
                   "subject": row.get("subject", "")}
            for fld, fn in FIELDS.items():
                rec[fld], rec[fld + "_name"] = fn(row[fld])
                rec[fld + "_raw"] = row[fld]
            labels.append(rec)

    print("=== label mapping (raw -> level, name) " + "=" * 22)
    seen = set()
    for r in labels:
        for fld in FIELDS:
            k = (fld, r[fld + "_raw"])
            if k not in seen:
                seen.add(k)
                print(f"  {fld:8s} {r[fld + '_raw']!r:<78s} -> {r[fld]} {r[fld + '_name']}")

    # ---- kappa, if two labelers exist for the same reps
    by_rep = defaultdict(dict)
    for r in labels:
        by_rep[(r["clip"], r["rep"])][r["labeler"]] = r
    pairs = [v for v in by_rep.values() if len(v) >= 2]
    if pairs:
        names = sorted({n for v in pairs for n in v})[:2]
        both = [v for v in pairs if all(n in v for n in names)]
        print(f"\n=== Cohen's kappa: {names[0]} vs {names[1]} on {len(both)} reps " + "=" * 10)
        for fld in FIELDS:
            k = cohen_kappa([str(v[names[0]][fld]) for v in both], [str(v[names[1]][fld]) for v in both])
            print(f"  {fld:8s} kappa = {'n/a' if k is None else f'{k:.2f}'}")
    first = {}
    for r in labels:                                   # one label per rep for the metrics below
        first.setdefault((r["clip"], r["rep"]), r)

    # ---- pipeline outputs
    rows, missing = [], []
    for clip in sorted({c for c, _ in first}):
        path = Path(a.out) / f"{clip}.json"
        if not path.exists():
            print(f"\nMISSING {path}: run the pipeline on {clip} first")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        reps = {r["rep"]: r for r in data["reps"]}
        n_lab = sum(1 for c, _ in first if c == clip)
        if len(reps) != n_lab:
            print(f"NOTE {clip}: pipeline {len(reps)} reps vs {n_lab} labeled -> joined on rep number")
        for (c, rep_n), lab in first.items():
            if c != clip:
                continue
            p = reps.get(rep_n)
            if p is None:
                missing.append((clip, rep_n))
                continue
            rows.append({**lab, "lumbar_flex": p.get("lumbar_flex"), "spine_flex": p.get("spine_flex"),
                         "lumbar_angle_deg": p.get("lumbar_angle_deg"),
                         "trunk_incl_deg": p.get("trunk_incl_deg"),
                         "shallowness": None if p.get("depth_ratio") is None else -p["depth_ratio"],
                         "depth_ratio": p.get("depth_ratio"),
                         "faults": ",".join(f"{x['id']}:{x['severity'][0]}" for x in p["faults"]) or "-"})
    if missing:
        print(f"labeled reps with no pipeline rep: {missing}")
    print(f"\njoined reps: {len(rows)}  (positives = level >= {min_level})")

    # ---- per-rep table
    print("\n=== per rep " + "=" * 49)
    print(f"  {'clip':<20s}{'rep':>3s}  {'back':<16s}{'lean':<9s}{'depth':<12s}"
          f"{'lumbar':>7s}{'spine':>7s}{'trunk':>6s}{'depth_r':>8s}  faults")
    def f3(v):
        return "   None" if v is None else f"{v:7.3f}"

    def f1(v):
        return "  None" if v is None else f"{v:6.1f}"

    for r in rows:
        print(f"  {r['clip']:<20s}{r['rep']:>3d}  {r['back_name']:<16s}{r['lean_name']:<9s}"
              f"{r['depth_ok_name']:<12s}{f3(r['lumbar_flex'])}{f3(r['spine_flex'])}"
              f"{f1(r['trunk_incl_deg'])}{f3(r['depth_ratio']):>8s}  {r['faults']}")

    # ---- per fault
    lf = fc.get("F-SQ-05_lumbar_flex", {})
    tl = fc.get("F-SQ-04_trunk_lean", {})
    dp = fc.get("F-SQ-01_depth", {})
    checks = [
        ("F-SQ-05 rounded back", "back", "lumbar_flex",
         {"warn": lf.get("warn"), "danger": lf.get("danger")}),
        ("F-SQ-05 rounded back (full chain)", "back", "spine_flex", {}),
        ("F-SQ-05 rounded back (lumbar angle)", "back", "lumbar_angle_deg", {}),
        ("F-SQ-04 forward lean", "lean", "trunk_incl_deg",
         {"warn": tl.get("warn_deg"), "danger": tl.get("danger_deg")}),
        ("F-SQ-01 too shallow", "depth_ok", "shallowness",
         {"warn": None if dp.get("warn_below") is None else -float(dp["warn_below"]) + 0.0}),
    ]
    for title, fld, key, cur in checks:
        pos_fn = lambda r, fld=fld: r[fld] >= min_level  # noqa: E731
        valid = [r for r in rows if r[key] is not None]
        print(f"\n=== {title}: label '{fld}' vs metric '{key}' " + "=" * max(0, 30 - len(title)))
        if not valid:
            print("  no values (metric is None for every rep)")
            continue
        pos = [r[key] for r in valid if pos_fn(r)]
        neg = [r[key] for r in valid if not pos_fn(r)]
        k = auc(pos, neg)
        print(f"  {len(valid)} reps with a value: {len(pos)} positive, {len(neg)} negative, "
              f"AUC = {'n/a' if k is None else f'{k:.2f}'}  (all clips pooled)")
        # Within one clip the camera, side and person are fixed, so this shows whether the
        # metric ranks reps correctly before any between-setup offset gets in the way.
        for clip in sorted({r["clip"] for r in valid}):
            cr = [r for r in valid if r["clip"] == clip]
            cp = [r[key] for r in cr if pos_fn(r)]
            cn = [r[key] for r in cr if not pos_fn(r)]
            ck = auc(cp, cn)
            med = sorted(r[key] for r in cr)[len(cr) // 2]
            print(f"    within {clip:<20s} AUC {'n/a ' if ck is None else f'{ck:.2f}'} "
                  f"({len(cp)} pos / {len(cn)} neg), median {med:.3f}")
        if len({r["clip"] for r in valid}) > 1:
            groups = sorted({r.get("setup", "") for r in valid})
            if len(groups) > 1:
                for g in groups:
                    gr = [r for r in valid if r.get("setup", "") == g]
                    gk = auc([r[key] for r in gr if pos_fn(r)], [r[key] for r in gr if not pos_fn(r)])
                    print(f"    within setup {g or '(none)':<14s} AUC {'n/a' if gk is None else f'{gk:.2f}'}")
        # ---- person split: threshold from one person, result on the others
        subjects = sorted({r["subject"] for r in valid if r["subject"]})
        if len(subjects) > 1:
            for s in subjects:
                sr = [r for r in valid if r["subject"] == s]
                sp = [r[key] for r in sr if pos_fn(r)]
                sn = [r[key] for r in sr if not pos_fn(r)]
                sk = auc(sp, sn)
                print(f"    within subject {s:<12s} AUC {'n/a' if sk is None else f'{sk:.2f}'} "
                      f"({len(sp)} pos / {len(sn)} neg)")
            train = [r for r in valid if r["subject"] == a.train_subject]
            test = [r for r in valid if r["subject"] and r["subject"] != a.train_subject]
            cut, j = pick_cut(train, key, pos_fn)
            if cut is None:
                print(f"  person split: no threshold (train subject '{a.train_subject}' needs "
                      f"positive and negative reps)")
            else:
                ttp, tfp, tfn, ttn, trec, tprec = confusion(train, key, cut, pos_fn)
                print(f"  person split: cut {cut:.4g} picked on {a.train_subject} "
                      f"({len(train)} reps, max Youden J {j:.2f}): "
                      f"train recall {pct(trec)} precision {pct(tprec)} (TP {ttp} FP {tfp} FN {tfn})")
                for s in [x for x in subjects if x != a.train_subject]:
                    sr = [r for r in test if r["subject"] == s]
                    tp, fp, fn, tn, rec, prec = confusion(sr, key, cut, pos_fn)
                    print(f"                {'':>{len(f'{cut:.4g}')}}    on {s:<12s}"
                          f"({len(sr)} reps): TP {tp} FP {fp} FN {fn} TN {tn}  "
                          f"recall {pct(rec)}  precision {pct(prec)}")
        print("  ranked (highest first):")
        for r in sorted(valid, key=lambda r: -r[key]):
            tag = "POS" if pos_fn(r) else "   "
            extra = " (descent only)" if r.get(fld + "_name") == "rounded_descent" else ""
            print(f"    {r[key]:8.3f}  {tag}  {r[fld + '_name']:<16s}{r['clip']} rep {r['rep']}{extra}")
        for lvl, thr in cur.items():
            if thr is None:
                continue
            tp, fp, fn, tn, rec, prec = confusion(valid, key, thr, pos_fn)
            print(f"  current {lvl:6s} >= {thr:<7g}: TP {tp} FP {fp} FN {fn} TN {tn}  "
                  f"recall {pct(rec)}  precision {pct(prec)}")
        if pos and neg:
            vals = sorted({r[key] for r in valid})
            cuts = [(x + y) / 2 for x, y in zip(vals, vals[1:])]
            print("  sweep (flag if metric >= cut):  cut      TP FP FN  recall precision")
            last = None
            for c in cuts:
                tp, fp, fn, tn, rec, prec = confusion(valid, key, c, pos_fn)
                if (tp, fp) == last:
                    continue
                last = (tp, fp)
                print(f"                                 {c:8.3f}  {tp:2d} {fp:2d} {fn:2d}  "
                      f"{pct(rec)}  {pct(prec)}")

    print("\nReminder: same person, few reps. These numbers show whether a metric CAN separate the\n"
          "labels; they are not accuracy results and must not be used to pick final thresholds.")


if __name__ == "__main__":
    main()
