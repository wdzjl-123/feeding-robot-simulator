#!/usr/bin/env python3
"""
Compute approximate p-values from a mean±std CSV (no per-episode data).

This is useful for sanity-checking plots or creating *illustrative* statistics when only summary
statistics are available. It does NOT reconstruct per-episode rollouts.

Tests:
  - Binary/rate metrics: Fisher exact test using counts = round(rate * N)
  - Continuous metrics: Welch's t-test using summary stats (SciPy ttest_ind_from_stats)

Run with IsaacLab kit python:
  ./_isaac_sim/python.sh scripts/pvalues_from_mean_std_csv.py \\
    --csv outputs/baselines/paper/1_example.csv --n 50 \\
    --out outputs/baselines/paper/pvalues_from_1_example_assumed_n50.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

from scipy import stats


@dataclass(frozen=True)
class MeanStd:
    mean: float
    std: float


def _parse_mean_std(text: str) -> MeanStd | None:
    s = (text or "").strip()
    if not s or s.upper() == "NA":
        return None
    s = s.replace("+/-", "±").replace("+-", "±")
    if "±" not in s:
        try:
            return MeanStd(float(s), 0.0)
        except Exception:
            return None
    left, right = s.split("±", 1)
    try:
        return MeanStd(float(left.strip()), float(right.strip()))
    except Exception:
        return None


def _normalize_method(name: str) -> str:
    n = (name or "").strip()
    if not n:
        return n
    n = re.sub(r"^EXAMPLE\s+", "", n, flags=re.IGNORECASE).strip()
    if n.startswith("PPO-AblA"):
        return "PPO-AblA"
    if n.startswith("PPO-AblB"):
        return "PPO-AblB"
    return n


def _as_rate_count(rate: float, n: int) -> int:
    r = float(rate)
    if not math.isfinite(r):
        return 0
    return int(round(max(0.0, min(1.0, r)) * float(n)))


def _welch_p_from_stats(a: MeanStd, b: MeanStd, n: int) -> float | None:
    if n <= 1:
        return None
    if not (math.isfinite(a.mean) and math.isfinite(a.std) and math.isfinite(b.mean) and math.isfinite(b.std)):
        return None
    # ttest_ind_from_stats expects sample std (ddof=1). Convert if the input is population std.
    # This conversion is small for n=50 but makes the interpretation explicit.
    scale = math.sqrt(float(n) / float(max(1, n - 1)))
    sa = float(a.std) * scale
    sb = float(b.std) * scale
    res = stats.ttest_ind_from_stats(a.mean, sa, n, b.mean, sb, n, equal_var=False)
    try:
        p = float(res.pvalue)
    except Exception:
        return None
    return p if math.isfinite(p) else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute p-values from mean±std CSV (assumption-based).")
    p.add_argument("--csv", type=Path, required=True, help="Input CSV with mean±std cells.")
    p.add_argument("--out", type=Path, required=True, help="Output CSV path for p-values.")
    p.add_argument("--n", type=int, default=50, help="Assumed number of episodes per row.")
    p.add_argument("--ref-method", type=str, default="PPO-Full", help="Reference method for comparisons.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.csv)
    rows: list[dict[str, str]] = []
    with in_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"CSV has no header: {in_path}")
        metrics = [k for k in reader.fieldnames if k not in ("Method", "Particles")]
        for row in reader:
            rows.append({k: (v if v is not None else "") for k, v in row.items()})

    # Build lookup: (method, particles) -> metric -> MeanStd
    data: dict[tuple[str, int], dict[str, MeanStd | None]] = {}
    methods: set[str] = set()
    particles: set[int] = set()
    for row in rows:
        method = _normalize_method(row.get("Method", ""))
        part_raw = (row.get("Particles", "") or "").strip()
        if not method or not part_raw:
            continue
        try:
            part = int(float(part_raw))
        except Exception:
            continue
        methods.add(method)
        particles.add(part)
        m: dict[str, MeanStd | None] = {}
        for k in metrics:
            m[k] = _parse_mean_std(row.get(k, ""))
        data[(method, part)] = m

    ref = _normalize_method(args.ref_method)
    if ref not in methods:
        raise SystemExit(f"Reference method '{ref}' not found in CSV methods: {sorted(methods)}")

    # Identify binary/rate metrics by name.
    binary_metrics = {"Success", "Stage2Reached", "DeliveryReady"}

    out_rows: list[dict[str, str]] = []
    for part in sorted(particles):
        ref_metrics = data.get((ref, part), {})
        for method in sorted(m for m in methods if m != ref):
            method_metrics = data.get((method, part), {})
            for metric in metrics:
                a = method_metrics.get(metric, None)
                b = ref_metrics.get(metric, None)
                if a is None or b is None:
                    continue
                p_value: float | None
                test: str
                extra: dict[str, str] = {}
                if metric in binary_metrics:
                    a_s = _as_rate_count(a.mean, int(args.n))
                    b_s = _as_rate_count(b.mean, int(args.n))
                    a_f = int(args.n) - a_s
                    b_f = int(args.n) - b_s
                    _, p_value = stats.fisher_exact([[a_s, a_f], [b_s, b_f]], alternative="two-sided")
                    test = "fisher_exact(count=round(rate*N))"
                    extra = {"method_successes": str(a_s), "ref_successes": str(b_s)}
                else:
                    p_value = _welch_p_from_stats(a, b, int(args.n))
                    test = "welch_ttest_from_stats"

                out_rows.append(
                    {
                        "particles": str(part),
                        "metric": metric,
                        "method": method,
                        "ref_method": ref,
                        "n": str(int(args.n)),
                        "test": test,
                        "p_value": "NA" if p_value is None else f"{p_value:.6g}",
                        "method_mean": f"{a.mean:.6g}",
                        "method_std": f"{a.std:.6g}",
                        "ref_mean": f"{b.mean:.6g}",
                        "ref_std": f"{b.std:.6g}",
                        **extra,
                    }
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(out_rows[0].keys()) if out_rows else []
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    print(f"[OK] wrote: {args.out} (rows={len(out_rows)})")


if __name__ == "__main__":
    main()
