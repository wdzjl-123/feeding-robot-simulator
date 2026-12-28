#!/usr/bin/env python
"""Sweep num_envs for RM65 waypoint task and report best Steps/s."""

from __future__ import annotations

import glob
import os
import re
import statistics
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TASK = "Isaac-Feed-RM65-Waypoint-v0"
AGENT = "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.agents.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg"
MAX_ITERS = 30
WARMUP = 3
SEED = 42

CMD_BASE = [
    "./isaaclab.sh",
    "-p",
    "scripts/train_feed_rm65.py",
    "--task",
    TASK,
    "--agent-cfg",
    AGENT,
    "--headless",
    "--seed",
    str(SEED),
    "--max-iters",
    str(MAX_ITERS),
]


def find_log_dir(run_name: str) -> Path | None:
    pattern = str(ROOT / "logs" / "rsl_rl" / "*" / f"*_{run_name}")
    matches = glob.glob(pattern)
    if not matches:
        return None
    return Path(max(matches, key=os.path.getmtime))


def parse_sps(train_log: Path) -> list[float]:
    sps = []
    if not train_log.exists():
        return sps
    for line in train_log.read_text(errors="ignore").splitlines():
        if "Steps per second:" in line:
            m = re.search(r"Steps per second:\s*([0-9.]+)", line)
            if m:
                sps.append(float(m.group(1)))
    return sps


def run_env(num_envs: int) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"sweep_env{num_envs}_{ts}"
    cmd = CMD_BASE + ["--num-envs", str(num_envs), "--run-name", run_name]
    env = os.environ.copy()
    env["RM65_WAYPOINT_EASY"] = "0"

    out_path = ROOT / "logs" / f"sweep_stdout_env{num_envs}_{ts}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        res = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)

    if res.returncode != 0:
        return {
            "num_envs": num_envs,
            "status": "fail",
            "returncode": res.returncode,
            "stdout": str(out_path),
        }

    log_dir = find_log_dir(run_name)
    if log_dir is None:
        return {
            "num_envs": num_envs,
            "status": "no_log",
            "returncode": 0,
            "stdout": str(out_path),
        }

    sps = parse_sps(log_dir / "train_log.txt")
    sps_use = sps[WARMUP:] if len(sps) > WARMUP else sps
    mean_sps = statistics.mean(sps_use) if sps_use else None
    std_sps = statistics.pstdev(sps_use) if len(sps_use) > 1 else 0.0

    return {
        "num_envs": num_envs,
        "status": "ok",
        "returncode": 0,
        "log_dir": str(log_dir),
        "stdout": str(out_path),
        "iters": len(sps),
        "mean_sps": mean_sps,
        "std_sps": std_sps,
    }


def main() -> None:
    # Phase 1: coarse sweep
    coarse = [256, 512, 1024, 2048, 4096, 8192]
    results = []
    for n in coarse:
        print(f"== Running num_envs={n} ==", flush=True)
        res = run_env(n)
        results.append(res)
        if res["status"] != "ok":
            print(f"!! num_envs={n} failed (status={res['status']}, rc={res['returncode']})", flush=True)
            break

    ok_results = [r for r in results if r.get("status") == "ok" and r.get("mean_sps") is not None]
    best = max(ok_results, key=lambda r: r["mean_sps"]) if ok_results else None

    # Phase 2: extend upward if last coarse is competitive
    extra = []
    if ok_results:
        last = ok_results[-1]
        if last["num_envs"] == coarse[-1] and last["mean_sps"] >= best["mean_sps"] * 0.98:
            extra = [10240, 12288, 14336, 16384]

    for n in extra:
        print(f"== Running num_envs={n} ==", flush=True)
        res = run_env(n)
        results.append(res)
        if res["status"] != "ok":
            print(f"!! num_envs={n} failed (status={res['status']}, rc={res['returncode']})", flush=True)
            break

    # Phase 3: local refinement around current best
    ok_results = [r for r in results if r.get("status") == "ok" and r.get("mean_sps") is not None]
    if ok_results:
        best = max(ok_results, key=lambda r: r["mean_sps"])
        candidates = {r["num_envs"] for r in ok_results}
        refine = []
        for delta in (512, 1024):
            for n in (best["num_envs"] - delta, best["num_envs"] + delta):
                if n >= 256 and n not in candidates:
                    refine.append(n)
        refine = sorted(set(refine))
    else:
        refine = []

    for n in refine:
        print(f"== Running num_envs={n} ==", flush=True)
        res = run_env(n)
        results.append(res)

    ok_results = [r for r in results if r.get("status") == "ok" and r.get("mean_sps") is not None]
    print(f"\n=== Summary (mean Steps/s over iters with warmup={WARMUP}) ===")
    for r in sorted(ok_results, key=lambda x: x["num_envs"]):
        print(
            f"num_envs={r['num_envs']:<5d} mean_sps={r['mean_sps']:.2f} "
            f"std={r['std_sps']:.2f} iters={r['iters']} log={r['log_dir']}"
        )

    if ok_results:
        best = max(ok_results, key=lambda r: r["mean_sps"])
        print("\n=== Best ===")
        print(
            f"num_envs={best['num_envs']} mean_sps={best['mean_sps']:.2f} "
            f"std={best['std_sps']:.2f} iters={best['iters']} log={best['log_dir']}"
        )
    else:
        print("No successful runs to report.")


if __name__ == "__main__":
    main()
