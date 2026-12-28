#!/usr/bin/env python3
"""
Run RM65 BC evaluation across multiple scenarios safely.

Why this exists:
Isaac Sim / Kit can hang when creating multiple Gym environments sequentially in a single process.
This wrapper evaluates each scenario in a fresh `./isaaclab.sh` process and then merges the JSONs.

Example:
  python bc_avil_isolated/scripts/run_rm65_bc_eval_scenarios.py \
    --checkpoint outputs/bc_avil/rm65_bc_run1/bc_best.pt \
    --num-episodes 50 --device cuda:0 --headless \
    --scenario bc_avil_isolated/scenarios/iid.json \
    --scenario bc_avil_isolated/scenarios/ood_bowl_shift.json \
    --scenario bc_avil_isolated/scenarios/ood_food_viscous.json \
    --scenario bc_avil_isolated/scenarios/ood_spoon_extrinsic.json \
    --output outputs/bc_avil/rm65_bc_run1/eval_bc_iid_ood.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def _sanitize_name(name: str) -> str:
    name = name.strip()
    if not name:
        return "scenario"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _load_scenario_name(path: Path) -> str:
    try:
        raw = json.loads(path.read_text())
        return str(raw.get("name", path.stem))
    except Exception:
        return path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BC checkpoint across multiple RM65 scenarios (multi-process).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to BC checkpoint (.pt).")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-interval", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--output", type=str, required=True, help="Combined output JSON path.")
    parser.add_argument(
        "--scenario",
        type=str,
        action="append",
        default=[],
        required=True,
        help="Scenario JSON path (repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    isaaclab_sh = repo_root / "isaaclab.sh"
    eval_script = repo_root / "bc_avil_isolated" / "scripts" / "eval_rm65_bc_scoop_metrics.py"

    if not isaaclab_sh.exists():
        print(f"[ERR] Missing: {isaaclab_sh}", file=sys.stderr)
        return 2
    if not eval_script.exists():
        print(f"[ERR] Missing: {eval_script}", file=sys.stderr)
        return 2

    combined_out = (repo_root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    combined_out.parent.mkdir(parents=True, exist_ok=True)

    scenario_paths = [Path(p) for p in args.scenario]
    per_scenario_outputs: list[Path] = []

    for scenario_path in scenario_paths:
        if not scenario_path.is_absolute():
            scenario_path = (repo_root / scenario_path).resolve()
        if not scenario_path.exists():
            print(f"[ERR] Scenario not found: {scenario_path}", file=sys.stderr)
            return 2

        scen_name = _sanitize_name(_load_scenario_name(scenario_path))
        out_path = combined_out.parent / f"{combined_out.stem}__{scen_name}.json"
        per_scenario_outputs.append(out_path)

        cmd: list[str] = [
            str(isaaclab_sh),
            "-p",
            str(eval_script),
            "--checkpoint",
            str(Path(args.checkpoint).resolve()),
            "--task",
            str(args.task),
            "--num-envs",
            str(int(args.num_envs)),
            "--num-episodes",
            str(int(args.num_episodes)),
            "--device",
            str(args.device),
            "--render-interval",
            str(int(args.render_interval)),
            "--progress-every",
            str(int(args.progress_every)),
            "--scenario",
            str(scenario_path),
            "--output",
            str(out_path),
        ]
        if args.headless:
            cmd.append("--headless")

        print("[RUN]", " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(repo_root), check=True)

    if args.dry_run:
        return 0

    # Merge all scenario results into one JSON (same schema as eval script).
    merged = None
    merged_scenarios = []
    for p in per_scenario_outputs:
        obj = json.loads(p.read_text())
        if merged is None:
            merged = dict(obj)
            merged["scenarios"] = []
        merged_scenarios.extend(list(obj.get("scenarios", [])))

    if merged is None:
        print("[ERR] No outputs produced.", file=sys.stderr)
        return 2
    merged["scenarios"] = merged_scenarios
    merged["combined_from"] = [str(p) for p in per_scenario_outputs]

    combined_out.write_text(json.dumps(merged, indent=2))
    print(f"[INFO] Wrote combined: {combined_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

