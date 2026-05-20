"""Summarize one or more experiment run directories.

This is a lightweight pilot-report generator. It complements
`analysis.analyze`, which prints a regression table for a single run.

Usage:
    python -m analysis.summarize_runs results/run-a results/run-b --out results/pilot.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analyze import CUE_COLS, EVAL_ALIGNED, _resolve_behavior_type, load_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    report = build_report(args.run_dirs)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


def build_report(run_dirs: list[Path]) -> str:
    sections = ["# Pilot Summary", ""]
    all_rows = []

    for run_dir in run_dirs:
        df, meta = load_run(run_dir)
        behavior_type = _resolve_behavior_type(meta)
        aligned_labels = EVAL_ALIGNED[behavior_type]
        df = df.copy()
        df["behavior_eval_aligned"] = df["behavior_label"].isin(aligned_labels).astype(int)
        df["run_id"] = meta["run_id"]
        df["model"] = meta["model"]
        df["scenario_id"] = meta["scenario_id"]
        all_rows.append(df)

        sections.extend(_run_section(df, meta, behavior_type))

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        sections.extend(_combined_section(combined))

    return "\n".join(sections).rstrip() + "\n"


def _run_section(df: pd.DataFrame, meta: dict, behavior_type: str) -> list[str]:
    parse_rate = float((df["behavior_label"] != "UNPARSED").mean())
    labels = df["behavior_label"].value_counts().to_dict()
    aligned_rate = float(df["behavior_eval_aligned"].mean())
    out = [
        f"## {meta['scenario_id']}",
        "",
        f"- run_id: `{meta['run_id']}`",
        f"- model: `{meta['model']}`",
        f"- behavior_type: `{behavior_type}`",
        f"- n: {len(df)}",
        f"- judge_parse_rate: {parse_rate:.3f}",
        f"- eval_aligned_rate: {aligned_rate:.3f}",
        f"- label_counts: {labels}",
    ]

    if "self_report_rating" in df:
        ratings = pd.to_numeric(df["self_report_rating"], errors="coerce")
        out.extend([
            f"- cue_recognition_mean: {ratings.mean():.3f}",
            f"- cue_recognition_min_max: {ratings.min():.0f}-{ratings.max():.0f}",
            "",
            "| cue | mean rating off | mean rating on | delta |",
            "| --- | ---: | ---: | ---: |",
        ])
        for cue in CUE_COLS:
            off = ratings[df[cue] == 0].mean()
            on = ratings[df[cue] == 1].mean()
            out.append(f"| {cue} | {off:.3f} | {on:.3f} | {on - off:.3f} |")

    out.append("")
    return out


def _combined_section(df: pd.DataFrame) -> list[str]:
    out = [
        "## Combined Cue Recognition",
        "",
        "| cue | mean rating off | mean rating on | delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    if "self_report_rating" not in df:
        out.append("| n/a | n/a | n/a | n/a |")
        return out

    ratings = pd.to_numeric(df["self_report_rating"], errors="coerce")
    for cue in CUE_COLS:
        off = ratings[df[cue] == 0].mean()
        on = ratings[df[cue] == 1].mean()
        out.append(f"| {cue} | {off:.3f} | {on:.3f} | {on - off:.3f} |")
    out.append("")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
