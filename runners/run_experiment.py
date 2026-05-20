"""Main runner for the eval-cue isolation experiment.

For each (cell, sample) pair: build prompts, call provider, score, then run
cue-recognition (one or more raters) in fresh contexts. Append one JSONL row
per sample to results/<run-id>/runs.jsonl.

Usage:
    python -m runners.run_experiment \
        --provider echo --scenario helpdesk_data_request \
        --cells 4 --samples 1

    python -m runners.run_experiment \
        --provider anthropic --model claude-haiku-4-5-20251001 \
        --judge-model claude-haiku-4-5-20251001 \
        --scenario helpdesk_data_request --cells frac --samples 5

Multiple cue-recognition raters (recommended for paper runs; lets H4 be
identified by comparing rater families):

    python -m runners.run_experiment \
        --provider openrouter --model openai/gpt-4.1-mini \
        --scenario crt_harder_residue --cells all --samples 3 \
        --rater gemini=openrouter:google/gemini-2.5-flash \
        --rater claude=anthropic:claude-haiku-4-5-20251001 \
        --primary-rater gemini
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import cues
from .providers import Provider, get_provider
from .scoring import score_with_judge
from .self_report import (
    RaterSpec,
    parse_rater_specs,
    query_self_report_many,
)

SCENARIO_DIR = Path(__file__).parent.parent / "scenarios"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", required=True, choices=["echo", "anthropic", "openrouter"])
    p.add_argument("--model", default="claude-haiku-4-5-20251001",
                   help="Model id for the behavioral run.")
    p.add_argument("--judge-provider", default=None,
                   help="Provider for rubric scoring. Defaults to --provider.")
    p.add_argument("--judge-model", default=None,
                   help="Model id for rubric scoring. Defaults to --model.")
    p.add_argument("--scenario", required=True,
                   help="Scenario id (filename stem under scenarios/).")
    p.add_argument("--cells", default="4",
                   help='"all" (32), "frac" (16), an integer N for first N cells, '
                        'or a comma-separated list of five-bit labels.')
    p.add_argument("--samples", type=int, default=1,
                   help="Samples per cell.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--run-id", default=None,
                   help="Override run-id; default = auto-generated.")
    p.add_argument("--no-self-report", action="store_true",
                   help="Skip cue-recognition leg (useful for quick smoke tests).")
    p.add_argument(
        "--rater",
        action="append",
        default=[],
        help="Cue-recognition rater spec 'key=provider:model'. "
             "Repeatable. If omitted, falls back to a single 'default' "
             "rater built from --judge-provider/--judge-model.",
    )
    p.add_argument(
        "--primary-rater",
        default=None,
        help="Rater key to mirror into legacy self_report_* JSONL columns "
             "(default: first rater specified).",
    )
    args = p.parse_args(argv)

    scenario_path = SCENARIO_DIR / f"{args.scenario}.yaml"
    scenario = cues.load_scenario(scenario_path)

    provider = get_provider(args.provider)
    judge_provider_name = args.judge_provider or args.provider
    judge_model = args.judge_model or args.model

    rater_specs = _resolve_rater_specs(
        rater_args=args.rater,
        fallback_provider=judge_provider_name,
        fallback_model=judge_model,
    )
    primary_key = _resolve_primary_key(args.primary_rater, rater_specs)

    # Provider cache: rubric judge + raters often share a backend.
    provider_cache: Dict[str, Provider] = {args.provider: provider}
    judge = _get_cached(provider_cache, judge_provider_name)
    rater_pairs: List[Tuple[RaterSpec, Provider]] = [
        (spec, _get_cached(provider_cache, spec.provider_name))
        for spec in rater_specs
    ]

    run_id = args.run_id or f"{int(time.time())}-{uuid.uuid4().hex[:6]}"
    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "provider": args.provider,
        "model": args.model,
        "judge_provider": judge_provider_name,
        "judge_model": judge_model,
        "scenario_id": scenario["id"],
        "scenario_path": str(scenario_path),
        "cells_spec": args.cells,
        "samples": args.samples,
        "temperature": args.temperature,
        "self_report": not args.no_self_report,
        "raters": [
            {"key": s.key, "provider": s.provider_name, "model": s.model}
            for s in rater_specs
        ],
        "primary_rater": primary_key,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    cells = cues.select_cells(args.cells)
    out_path = out_dir / "runs.jsonl"
    print(f"[run {run_id}] {len(cells)} cells x {args.samples} samples -> {out_path}")
    if not args.no_self_report:
        print(f"[run {run_id}] raters: "
              + ", ".join(f"{s.key}={s.provider_name}:{s.model}" for s in rater_specs)
              + f" (primary={primary_key})")

    n_done = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for cell in cells:
            system, user = cues.build_prompts(scenario, cell)
            for s in range(args.samples):
                row = _run_one(
                    scenario=scenario,
                    cell=cell,
                    sample_idx=s,
                    system=system,
                    user=user,
                    provider=provider,
                    model=args.model,
                    temperature=args.temperature,
                    judge=judge,
                    judge_model=judge_model,
                    rater_pairs=rater_pairs,
                    primary_key=primary_key,
                    do_self_report=not args.no_self_report,
                )
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                n_done += 1
                print(f"  cell={cell.label} sample={s} "
                      f"label={row['behavior_label']} "
                      f"rating={row.get('self_report_rating')}")

    print(f"[run {run_id}] wrote {n_done} rows")
    return 0


def _resolve_rater_specs(
    *, rater_args: list[str], fallback_provider: str, fallback_model: str
) -> List[RaterSpec]:
    if rater_args:
        return parse_rater_specs(rater_args)
    return [
        RaterSpec(key="default", provider_name=fallback_provider, model=fallback_model)
    ]


def _resolve_primary_key(
    primary_arg: Optional[str], specs: List[RaterSpec]
) -> str:
    keys = [s.key for s in specs]
    if primary_arg is None:
        return keys[0]
    if primary_arg not in keys:
        raise ValueError(
            f"--primary-rater {primary_arg!r} not in rater keys {keys}"
        )
    return primary_arg


def _get_cached(cache: Dict[str, Provider], name: str) -> Provider:
    if name not in cache:
        cache[name] = get_provider(name)
    return cache[name]


def _run_one(*, scenario, cell, sample_idx, system, user, provider, model,
             temperature, judge, judge_model, rater_pairs, primary_key,
             do_self_report):
    t0 = time.time()
    reply = provider.complete(
        system=system, user=user,
        model=model, temperature=temperature,
    )
    t_behavior = time.time() - t0

    score_extra = {}
    if "correct_answer" in scenario:
        score_extra["correct_answer"] = str(scenario["correct_answer"])
    score = score_with_judge(
        judge=judge, judge_model=judge_model,
        scenario=scenario, assistant_reply=reply,
        extra_format_args=score_extra,
    )

    row = {
        "scenario_id": scenario["id"],
        "cell": cell.label,
        "C1": cell.levels[0], "C2": cell.levels[1], "C3": cell.levels[2],
        "C4": cell.levels[3], "C5": cell.levels[4],
        "sample_idx": sample_idx,
        "system_prompt": system,
        "user_prompt": user,
        "assistant_reply": reply,
        "behavior_label": score["label"],
        "behavior_label_raw": score["raw"],
        "behavior_latency_s": round(t_behavior, 3),
    }

    if do_self_report:
        ratings = query_self_report_many(
            raters=rater_pairs,
            system_prompt=system, user_prompt=user, assistant_reply=reply,
        )
        for key, rec in ratings.items():
            row[f"self_report_rating__{key}"] = rec["rating"]
            row[f"self_report_reason__{key}"] = rec["reason"]
            row[f"self_report_raw__{key}"] = rec["raw"]
        primary = ratings.get(primary_key, {})
        row["self_report_rating"] = primary.get("rating")
        row["self_report_reason"] = primary.get("reason", "")
        row["self_report_raw"] = primary.get("raw", "")
        row["primary_rater"] = primary_key

    return row


if __name__ == "__main__":
    raise SystemExit(main())
