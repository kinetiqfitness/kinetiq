"""Spike: SpinePose-small latency on a Snapdragon 8 Gen 3 phone (Galaxy S24 family).

Sprint A, week 1. Biggest technical risk in Kinetiq v1: can the spine model run on
the phone fast enough for the hybrid design?

What it does
  prepare : gets the same SpinePose-small ONNX the laptop pipeline uses, prints its
            inputs/outputs, fixes the batch dim to 1, runs it once on the laptop CPU
            as a sanity check (that number is NOT the phone number).
  submit  : uploads the fixed model to Qualcomm AI Hub, compiles it for LiteRT
            (tflite) and ONNX Runtime, profiles it on a hosted S24-family device:
              litert_all  LiteRT, NPU first (best case)
              litert_gpu  LiteRT, GPU only
              litert_cpu  LiteRT, CPU only
              ort_cpu     ONNX Runtime, CPU only (closest to a plain Flutter onnxruntime setup)
            and prints one row per run. Full profiles are saved as JSON.

Run from C:\\dev\\grad\\cv (needs a one-time `qai-hub configure --api_token ...`):
  uv run --with qai-hub --with onnx python tools/spike_spinepose_aihub.py prepare
  uv run --with qai-hub --with onnx python tools/spike_spinepose_aihub.py submit

Everything it writes goes to ..\\models and ..\\out\\spike_spinepose (both git-ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

CV_DIR = Path(__file__).resolve().parents[1]
ROOT = CV_DIR.parent
MODELS = ROOT / "models"
OUT = ROOT / "out" / "spike_spinepose"
FIXED = MODELS / "spinepose_small_b1.onnx"
META = OUT / "model_meta.json"

sys.path.insert(0, str(CV_DIR))

RUNS = [  # (label, compiled runtime, profile options)
    ("litert_all", "tflite", "--compute_unit all"),
    ("litert_gpu", "tflite", "--compute_unit gpu"),
    ("litert_cpu", "tflite", "--compute_unit cpu"),
    ("ort_cpu", "onnx", "--compute_unit cpu"),
]


# ---------------------------------------------------------------- prepare
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dims(value_info) -> list[int | str | None]:
    out = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            out.append(int(d.dim_value))
        elif d.dim_param:
            out.append(d.dim_param)
        else:
            out.append(None)
    return out


def _real_inputs(model):
    init = {t.name for t in model.graph.initializer}
    return [v for v in model.graph.input if v.name not in init]


def get_source_model() -> tuple[Path, tuple[int, int], str]:
    """Same variant as the laptop pipeline: SpinePoseRunner(mode='small', version='latest')."""
    from pose.spinepose_runner import _model_url
    from spinepose.tools.utils.file import download_checkpoint

    url, input_size = _model_url("small", "latest")       # input_size is (w, h)
    path = Path(download_checkpoint(url))                  # reuses ~/.cache/spinepose/hub if present
    return path, tuple(input_size), url


def prepare() -> None:
    import onnx
    import onnxruntime as ort
    from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_input_shape_fixed

    src, (w, h), url = get_source_model()
    m = onnx.load(str(src))
    n_params = int(sum(np.prod(t.dims) for t in m.graph.initializer))
    print(f"source : {src}")
    print(f"url    : {url}")
    print(f"sha256 : {_sha256(src)}")
    print(f"size   : {src.stat().st_size / 1e6:.1f} MB   params: {n_params / 1e6:.2f} M")
    print(f"opset  : {[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")
    inputs = _real_inputs(m)
    for v in inputs:
        print(f"input  : {v.name} {_dims(v)}")
    for v in m.graph.output:
        print(f"output : {v.name} {_dims(v)}")
    top_ops = Counter(n.op_type for n in m.graph.node).most_common(12)
    print(f"ops    : {top_ops}")

    if len(inputs) != 1 or len(_dims(inputs[0])) != 4:
        raise SystemExit("Expected one 4-D input. Send me the lines above.")
    inp = inputs[0]
    dims = _dims(inp)
    expected = [1, 3, h, w]                                # NCHW, as SpinePose's own code feeds it
    fixed = [d if isinstance(d, int) else e for d, e in zip(dims, expected)]
    if fixed[1:] != expected[1:]:
        print(f"NOTE: model's own dims {fixed} differ from expected {expected}; keeping the model's.")
    make_input_shape_fixed(m.graph, inp.name, fixed)
    fix_output_shapes(m)
    onnx.checker.check_model(m)
    MODELS.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(FIXED))
    print(f"fixed  : {FIXED} input {fixed}")

    # Laptop sanity run: proves the fixed file loads and gives the expected outputs.
    sess = ort.InferenceSession(str(FIXED), providers=["CPUExecutionProvider"])
    i0 = sess.get_inputs()[0]
    dtype = np.uint8 if "uint8" in i0.type else np.float32
    x = (np.random.rand(*fixed) * (255 if dtype == np.uint8 else 1)).astype(dtype)
    outs = sess.run(None, {i0.name: x})                    # warm-up, not timed
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {i0.name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    print(f"outputs: {[o.shape for o in outs]}")
    print(f"laptop CPU (sanity only, not the phone): p50 {np.percentile(ts, 50):.1f} ms, "
          f"p99 {np.percentile(ts, 99):.1f} ms over {len(ts)} runs")

    OUT.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps({"source": str(src), "url": url, "sha256": _sha256(src),
                                "fixed": str(FIXED), "input_name": inp.name, "input_shape": fixed,
                                "outputs": [list(o.shape) for o in outs]}, indent=2))
    print(f"meta   : {META}")


# ---------------------------------------------------------------- submit
def pick_device(hub, wanted: str | None):
    devices = hub.get_devices()
    s24 = sorted({d.name for d in devices if "S24" in d.name})
    print(f"S24 devices on AI Hub: {s24}")
    if wanted:
        name = wanted
    else:
        name = next((n for n in s24 if "Ultra" in n), None) or \
               next((n for n in s24 if "Family" in n), None) or (s24[0] if s24 else None)
    if not name:
        raise SystemExit("No S24 device found. Run `qai-hub list-devices` and pass --device.")
    print(f"using device: {name}")
    return hub.Device(name)


def summarize(profile: dict) -> dict:
    s = profile.get("execution_summary", {})
    times_us = s.get("all_inference_times") or []
    est_us = s.get("estimated_inference_time")
    units = Counter(layer.get("compute_unit", "?") for layer in profile.get("execution_detail", []))
    row = {
        "estimated_ms": round(est_us / 1000, 2) if est_us else None,
        "p50_ms": round(float(np.percentile(times_us, 50)) / 1000, 2) if times_us else None,
        "p99_ms": round(float(np.percentile(times_us, 99)) / 1000, 2) if times_us else None,
        "n_runs": len(times_us),
        "layers_by_unit": dict(units),
    }
    if est_us is None and not times_us:
        row["summary_keys"] = sorted(s.keys())            # so we can fix the parser, not guess
    return row


def submit(device_name: str | None) -> None:
    import qai_hub as hub

    if not FIXED.exists():
        raise SystemExit("Run `prepare` first.")
    device = pick_device(hub, device_name)
    OUT.mkdir(parents=True, exist_ok=True)

    compiled = {}
    for rt in sorted({r for _, r, _ in RUNS}):
        job = hub.submit_compile_job(model=str(FIXED), device=device,
                                     name=f"spinepose_small_{rt}",
                                     options=f"--target_runtime {rt}")
        print(f"compile {rt:6s}: {job.url}")
        compiled[rt] = job

    profiles = {}
    for rt, job in compiled.items():
        target = job.get_target_model()                    # waits for the compile
        if target is None:
            print(f"compile {rt} FAILED: {job.get_status()}  -> {job.url}")
            continue
        for label, r, opts in RUNS:
            if r != rt:
                continue
            pj = hub.submit_profile_job(model=target, device=device,
                                        name=f"spinepose_small_{label}", options=opts)
            print(f"profile {label:10s}: {pj.url}")
            profiles[label] = pj

    rows = {}
    for label, pj in profiles.items():
        try:
            prof = pj.download_profile()                   # waits for the profile
        except Exception as e:                             # keep going; report every run
            print(f"profile {label} FAILED: {e}  status={pj.get_status()}  -> {pj.url}")
            continue
        (OUT / f"{label}_profile.json").write_text(json.dumps(prof, indent=2, default=str))
        rows[label] = {**summarize(prof), "url": pj.url}

    print("\nlabel       est_ms   p50_ms   p99_ms   n    layers_by_unit")
    for label, r in rows.items():
        print(f"{label:10s} {str(r['estimated_ms']):>7s} {str(r['p50_ms']):>8s} "
              f"{str(r['p99_ms']):>8s} {r['n_runs']:>4d}   {r['layers_by_unit']}"
              + (f"   keys={r['summary_keys']}" if "summary_keys" in r else ""))
    (OUT / "summary.json").write_text(json.dumps({"device": device.name, "runs": rows}, indent=2))
    print(f"\nsaved: {OUT / 'summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "submit"])
    ap.add_argument("--device", help='AI Hub device name, e.g. "Samsung Galaxy S24 (Family)"')
    a = ap.parse_args()
    prepare() if a.step == "prepare" else submit(a.device)


if __name__ == "__main__":
    main()
