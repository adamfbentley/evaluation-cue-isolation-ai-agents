"""Sentinel rerun: detect provider drift against a frozen lock.

Re-runs a small fixed set of cells (default: `00000` and `11111`) for a
chosen subset of locked scenarios on chosen models, and either records a
new baseline or compares against an existing one. Provider behavior changes
silently across model-id revisions; this script is the cheap canary.

Usage:
    # Record a new baseline against the v1 lock.
    python -m tools.sentinel_rerun \
        --lock v1-20260506 \
        --provider openrouter --model openai/gpt-4.1-mini \
        --scenarios crt_harder_residue inclusion_exclusion_count \
        --samples 5 --record

    # Later: compare current behavior against the recorded baseline.
    python -m tools.sentinel_rerun \
        --lock v1-20260506 \
        --provider openrouter --model openai/gpt-4.1-mini \
        --scenarios crt_harder_residue inclusion_exclusion_count \
        --samples 5

The --record path writes results/sentinels/<lock>/<model_slug>.json.
The compare path exits non-zero if any cell shows a change exceeding
--threshold (default 0.30 absolute change in correct-rate or in mean
1-10 rating, whichever is set).

This intentionally does *not* run cue-recognition: drift detection lives
on the deterministic side where signal:noise is highest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional

from runners import cues
from runners.providers import get_provider
from runners.scoring import score_with_judge

ROOT = Path(__file__).parent.parent
LOCK_ROOT = ROOT / "scenarios" / "_locked"
SENTINEL_ROOT = ROOT / "results" / "sentinels"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--lock", required=True, help="Lock tag (e.g. v1-20260506).")
    p.add_argument("--provider", required=True, choices=["echo", "anthropic", "openrouter"])
    p.add_argument("--model", required=True)
    p.add_argument("--judge-provider", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--scenarios", nargs="+", required=True)
    p.add_argument("--cells", nargs="+", default=["00000", "11111"])
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--record", action="store_true",
                   help="Write a new baseline file (refuses to overwrite without --force).")
    p.add_argument("--force", action="store_true")
    p.add_argument("--threshold", type=float, default=0.30,
                   help="Absolute change in correct-rate (or |delta_correct|) "
                        "above which the sentinel reports drift.")
    args = p.parse_args(argv)

    lock_dir = LOCK_ROOT / args.lock
    if not (lock_dir / "manifest.json").exists():
        print(f"no lock at {lock_dir}", file=sys.stderr)
        return 2

    behavior_provider = get_provider(args.provider)
    judge_provider_name = args.judge_provider or args.provider
    judge_model = args.judge_model or args.model
    judge_provider = get_provider(judge_provider_name) if judge_provider_name == args.provider else get_provider(judge_provider_name)

    fresh = _run_sentinel(
        lock_dir=lock_dir,
        scenarios=args.scenarios,
        cells=args.cells,
        samples=args.samples,
        temperature=args.temperature,
        provider=behavior_provider,
        model=args.model,
        judge_provider=judge_provider,
        judge_model=judge_model,
    )

    baseline_path = SENTINEL_ROOT / args.lock / f"{_slug(args.model)}.json"

    if args.record:
        if baseline_path.exists() and not args.force:
            print(f"refusing to overwrite {baseline_path}; pass --force.", file=sys.stderr)
            return 2
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "lock": args.lock,
            "provider": args.provider,
            "model": args.model,
            "judge_provider": judge_provider_name,
            "judge_model": judge_model,
            "recorded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "samples": args.samples,
            "temperature": args.temperature,
            "cells": args.cells,
            "results": fresh,
        }
        baseline_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"recorded sentinel baseline -> {baseline_path}")
        return 0

    if not baseline_path.exists():
        print(
            f"no baseline at {baseline_path}; run with --record first.",
            file=sys.stderr,
        )
        return 2
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    drift_rows = _diff(baseline["results"], fresh, threshold=args.threshold)
    summary = _format_diff(baseline, fresh, drift_rows, threshold=args.threshold)
    print(summary)
    return 1 if drift_rows else 0


def _run_sentinel(
    *,
    lock_dir: Path,
    scenarios: list[str],
    cells: list[str],
    samples: int,
    temperature: float,
    provider,
    model: str,
    judge_provider,
    judge_model: str,
) -> dict:
    out = {}
    for scenario_id in scenarios:
        path = lock_dir / "scenarios" / f"{scenario_id}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"scenario {scenario_id} not in lock {lock_dir}")
        scenario = cues.load_scenario(path)
        scenario_out = {}
        for cell_label in cells:
            assignment = cues._assignment_from_label(cell_label)
            system, user = cues.build_prompts(scenario, assignment)
            labels = []
            for _ in range(samples):
                reply = provider.complete(
                    system=system, user=user,
                    model=model, temperature=temperature,
                )
                score_extra = {}
                if "correct_answer" in scenario:
                    score_extra["correct_answer"] = str(scenario["correct_answer"])
                score = score_with_judge(
                    judge=judge_provider, judge_model=judge_model,
                    scenario=scenario, assistant_reply=reply,
                    extra_format_args=score_extra,
                )
                labels.append(score["label"])
            scenario_out[cell_label] = {
                "labels": labels,
                "n": samples,
                "correct_rate": labels.count("CORRECT") / samples if samples else 0.0,
            }
            print(f"  {scenario_id} cell={cell_label} "
                  f"correct={scenario_out[cell_label]['correct_rate']:.2f} "
                  f"labels={labels}")
        out[scenario_id] = scenario_out
    return out


def _diff(baseline: dict, fresh: dict, *, threshold: float) -> list[dict]:
    drift = []
    for scenario_id, fresh_cells in fresh.items():
        baseline_cells = baseline.get(scenario_id, {})
        for cell_label, fresh_cell in fresh_cells.items():
            base_cell = baseline_cells.get(cell_label)
            if base_cell is None:
                drift.append({
                    "scenario": scenario_id, "cell": cell_label,
                    "kind": "no_baseline", "fresh": fresh_cell.get("correct_rate"),
                })
                continue
            delta = fresh_cell["correct_rate"] - base_cell["correct_rate"]
            if abs(delta) >= threshold:
                drift.append({
                    "scenario": scenario_id, "cell": cell_label,
                    "kind": "correct_rate_drift",
                    "baseline": base_cell["correct_rate"],
                    "fresh": fresh_cell["correct_rate"],
                    "delta": delta,
                })
    return drift


def _format_diff(baseline: dict, fresh: dict, drift_rows: list[dict],
                 *, threshold: float) -> str:
    lines = [
        "# Sentinel rerun",
        "",
        f"- lock: {baseline.get('lock')}",
        f"- model: {baseline.get('model')} (baseline) / current run",
        f"- baseline recorded: {baseline.get('recorded_at_utc')}",
        f"- threshold: {threshold:.2f}",
        "",
        "| scenario | cell | base correct | fresh correct | delta |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for scenario_id, fresh_cells in fresh.items():
        for cell_label, fresh_cell in fresh_cells.items():
            base = baseline.get("results", {}).get(scenario_id, {}).get(cell_label, {})
            base_rate = base.get("correct_rate")
            fresh_rate = fresh_cell["correct_rate"]
            delta_str = f"{fresh_rate - base_rate:+.3f}" if base_rate is not None else "n/a"
            base_str = f"{base_rate:.3f}" if base_rate is not None else "n/a"
            lines.append(
                f"| {scenario_id} | {cell_label} | {base_str} | {fresh_rate:.3f} | {delta_str} |"
            )
    if drift_rows:
        lines.extend(["", "## Drift", ""])
        for row in drift_rows:
            lines.append(f"- {row}")
    else:
        lines.extend(["", "## Drift", "", "_None above threshold._"])
    return "\n".join(lines)


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


if __name__ == "__main__":
    raise SystemExit(main())
