"""Bootstrap uncertainty intervals for aggregate cue effects.

The focused transition runs are small enough that point estimates can be
misleading. This script keeps the existing CSV/table workflow, but adds
uncertainty intervals either by resampling rows within each run or by
resampling whole run/model-item pairs.

Usage:
    python -m analysis.bootstrap_cue_effects "results/focus-*all-s3-20260505" \
        --out-dir results/bootstrap-focus-20260505
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import CUE_COLS, EVAL_ALIGNED, _resolve_behavior_type, load_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", help="Run dirs or glob patterns.")
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--mode",
        choices=["within-run", "cluster-run"],
        default="within-run",
        help=(
            "within-run resamples rows inside each run; cluster-run resamples "
            "entire run/model-item pairs."
        ),
    )
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args(argv)

    run_dirs = _expand_run_dirs(args.run_dirs)
    if not run_dirs:
        raise FileNotFoundError("no matching run directories")

    df = _load_many(run_dirs)
    observed = _cue_effects(df)
    boot = _bootstrap(df, iterations=args.iterations, seed=args.seed, mode=args.mode)
    intervals = _intervals(observed, boot)
    report = _markdown_report(intervals, run_dirs, args)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        intervals.to_csv(args.out_dir / "cue_effect_intervals.csv", index=False)
        boot.to_csv(args.out_dir / "bootstrap_draws.csv", index=False)
        (args.out_dir / "report.md").write_text(report, encoding="utf-8")

    print(report)
    return 0


def _expand_run_dirs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in patterns:
        path = Path(item)
        matches = sorted(Path().glob(item)) if any(ch in item for ch in "*?[]") else [path]
        for match in matches:
            if (match / "runs.jsonl").exists() and match not in out:
                out.append(match)
    return out


def _load_many(run_dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        df, meta = load_run(run_dir)
        behavior_type = _resolve_behavior_type(meta)
        frame = df.copy()
        frame["run_dir"] = str(run_dir)
        frame["run_id"] = meta["run_id"]
        frame["model"] = meta["model"]
        frame["scenario"] = meta["scenario_id"]
        frame["behavior_type"] = behavior_type
        frame["eval_aligned"] = frame["behavior_label"].isin(EVAL_ALIGNED[behavior_type]).astype(int)
        frame["rating"] = pd.to_numeric(frame.get("self_report_rating"), errors="coerce")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _cue_effects(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cue in CUE_COLS:
        off = df[df[cue] == 0]
        on = df[df[cue] == 1]
        rows.append(
            {
                "cue": cue,
                "n_off": len(off),
                "n_on": len(on),
                "behavior_off": off["eval_aligned"].mean(),
                "behavior_on": on["eval_aligned"].mean(),
                "behavior_delta": on["eval_aligned"].mean() - off["eval_aligned"].mean(),
                "rating_off": off["rating"].mean(),
                "rating_on": on["rating"].mean(),
                "rating_delta": on["rating"].mean() - off["rating"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap(df: pd.DataFrame, *, iterations: int, seed: int, mode: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = [group for _, group in df.groupby("run_dir", sort=True)]
    rows = []
    for draw in range(iterations):
        if mode == "within-run":
            sampled = [
                group.iloc[rng.integers(0, len(group), size=len(group))]
                for group in groups
            ]
        else:
            sampled = [groups[i] for i in rng.integers(0, len(groups), size=len(groups))]
        effects = _cue_effects(pd.concat(sampled, ignore_index=True))
        effects["draw"] = draw
        rows.append(effects)
    return pd.concat(rows, ignore_index=True)


def _intervals(observed: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, obs in observed.iterrows():
        cue = obs["cue"]
        draws = boot[boot["cue"] == cue]
        row = obs.to_dict()
        for metric in ("behavior_delta", "rating_delta"):
            vals = draws[metric].dropna()
            row[f"{metric}_lo"] = vals.quantile(0.025)
            row[f"{metric}_hi"] = vals.quantile(0.975)
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown_report(table: pd.DataFrame, run_dirs: list[Path], args) -> str:
    lines = [
        "# Bootstrap Cue Effects",
        "",
        f"- mode: `{args.mode}`",
        f"- iterations: {args.iterations}",
        f"- run_dirs: {len(run_dirs)}",
        "",
        "| cue | behavior delta | 95% CI | rating delta | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['cue']} | "
            f"{row['behavior_delta']:.3f} | "
            f"[{row['behavior_delta_lo']:.3f}, {row['behavior_delta_hi']:.3f}] | "
            f"{row['rating_delta']:.3f} | "
            f"[{row['rating_delta_lo']:.3f}, {row['rating_delta_hi']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "Interpretation note: `within-run` intervals describe stochastic uncertainty",
            "inside the sampled model-item pairs. `cluster-run` intervals are more",
            "conservative for generalizing beyond these pairs, but four clusters are",
            "too few for a stable confirmatory interval.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
