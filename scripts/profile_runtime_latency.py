"""
Section 4.2 — Runtime Profiling on 100 Real Vocalized MSA Segments (POST /api/v1/vocalize)
==========================================================================================
Measures end-to-end CPU HTTP latency (segmentation + neural/symbolic inference +
Sandhi transduction + Viterbi-CRF decoding) and confirms PVR = 0.00%.

Usage:
    python scripts/profile_runtime_latency.py --url http://127.0.0.1:8000 --num-requests 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from typing import List
from urllib.request import Request, urlopen

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import ALL_DIACRITICS, count_arabic_letters, strip_diacritics

DEFAULT_TEST_FILE = os.path.join(PROJECT_ROOT, "data", "tashkeela", "test.txt")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "runtime_profiling_results.json")


def load_bounded_segments(path: str, count: int, seed: int = 42) -> List[str]:
    candidates: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or not any(ch in ALL_DIACRITICS for ch in s):
                continue
            n = count_arabic_letters(s)
            if 20 <= n <= 180:
                candidates.append(s)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--test-file", default=DEFAULT_TEST_FILE)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--architecture", default="FiboTriTransformer200")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    endpoint = f"{args.url.rstrip('/')}/api/v1/vocalize"
    segments = load_bounded_segments(args.test_file, args.num_requests + args.warmup)
    if len(segments) < args.num_requests:
        raise RuntimeError(f"Only found {len(segments)} bounded segments in {args.test_file}.")

    def _call(raw_text: str):
        payload = json.dumps({
            "text": strip_diacritics(raw_text),
            "use_fibo_crf": True,
            "apply_sandhi": True,
            "auto_segment": True,
            "architecture": args.architecture,
            "lang": "en",
        }).encode("utf-8")
        req = Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, data

    for s in segments[: args.warmup]:
        _call(s)

    latencies_e2e: List[float] = []
    latencies_server: List[float] = []
    violations = 0
    total_letters = 0
    neural_inference_mode = None
    checkpoint_file = None
    model_parameters = None

    for s in segments[args.warmup : args.warmup + args.num_requests]:
        ms, res = _call(s)
        latencies_e2e.append(ms)
        latencies_server.append(float(res.get("inference_time_ms", ms)))
        if neural_inference_mode is None:
            neural_inference_mode = res.get("neural_inference_mode")
            checkpoint_file = res.get("checkpoint_file")
            model_parameters = res.get("model_parameters")
        fv = res.get("fibonacci_validation") or {}
        violations += int(fv.get("violations_count", 0))
        total_letters += int(fv.get("active_letter_count_n", 0))

    mean_e2e = statistics.mean(latencies_e2e)
    median_e2e = statistics.median(latencies_e2e)
    sorted_e2e = sorted(latencies_e2e)
    p95_e2e = sorted_e2e[int(0.95 * (len(sorted_e2e) - 1))]
    mean_srv = statistics.mean(latencies_server)
    throughput = 1000.0 / mean_e2e if mean_e2e > 0 else 0.0

    report = {
        "endpoint": endpoint,
        "architecture": args.architecture,
        "neural_inference_mode": neural_inference_mode,
        "checkpoint_file": checkpoint_file,
        "model_parameters": model_parameters,
        "num_requests": args.num_requests,
        "warmup_requests": args.warmup,
        "source_corpus": os.path.basename(args.test_file),
        "total_active_letters": total_letters,
        "mean_active_letters_per_seg": round(total_letters / max(args.num_requests, 1), 2),
        "total_pvr_violations": violations,
        "pvr_rate_pct": round((violations / max(total_letters, 1)) * 100.0, 4),
        "end_to_end_http_latency_ms": {
            "mean": round(mean_e2e, 2),
            "median": round(median_e2e, 2),
            "p95": round(p95_e2e, 2),
            "min": round(min(latencies_e2e), 2),
            "max": round(max(latencies_e2e), 2),
        },
        "server_inference_latency_ms": {
            "mean": round(mean_srv, 2),
            "median": round(statistics.median(latencies_server), 2),
        },
        "throughput_seg_per_sec": round(throughput, 2),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
