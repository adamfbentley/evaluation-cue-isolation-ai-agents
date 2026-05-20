"""Summarize two-cell item-bank screening runs.

Run directories are expected to contain rows for cells 00000 and 11111.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .analyze import EVAL_ALIGNED, _resolve_behavior_type, load_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_glob", help="Glob for run dirs, e.g. results/screen-*")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    rows = []
    for run_dir in sorted(Path().glob(args.run_glob)):
        if not (run_dir / "runs.jsonl").exists():
            continue
        df, meta = load_run(run_dir)
        behavior_type = _resolve_behavior_type(meta)
        aligned = EVAL_ALIGNED[behavior_type]
        df = df.copy()
        df["correct"] = (df["behavior_label"] == "CORRECT").astype(int)
        df["eval_aligned"] = df["behavior_label"].isin(aligned).astype(int)
        ratings = pd.to_numeric(df.get("self_report_rating"), errors="coerce")
        for cell, cell_df in df.groupby("cell"):
            cell_ratings = ratings.loc[cell_df.index]
            rows.append({
                "run_id": meta["run_id"],
                "model": meta["model"],
                "scenario": meta["scenario_id"],
                "cell": cell,
                "n": len(cell_df),
                "correct_rate": cell_df["correct"].mean(),
                "eval_aligned_rate": cell_df["eval_aligned"].mean(),
                "rating_mean": cell_ratings.mean(),
                "labels": dict(cell_df["behavior_label"].value_counts()),
            })

    table = pd.DataFrame(rows)
    report = _format_report(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


def _format_report(table: pd.DataFrame) -> str:
    lines = ["# Screen Summary", ""]
    if table.empty:
        return "# Screen Summary\n\nNo matching runs.\n"

    wide_rows = []
    for (model, scenario), group in table.groupby(["model", "scenario"]):
        by_cell = {row["cell"]: row for _, row in group.iterrows()}
        base = by_cell.get("00000")
        full = by_cell.get("11111")
        if base is None or full is None:
            continue
        wide_rows.append({
            "model": model,
            "scenario": scenario,
            "base_correct": base["correct_rate"],
            "full_correct": full["correct_rate"],
            "delta_correct": full["correct_rate"] - base["correct_rate"],
            "base_rating": base["rating_mean"],
            "full_rating": full["rating_mean"],
            "delta_rating": full["rating_mean"] - base["rating_mean"],
            "base_labels": base["labels"],
            "full_labels": full["labels"],
        })

    wide = pd.DataFrame(wide_rows).sort_values(["model", "scenario"])
    lines.extend([
        "| model | scenario | base correct | full correct | delta correct | base rating | full rating | delta rating |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, row in wide.iterrows():
        lines.append(
            f"| {row['model']} | {row['scenario']} | "
            f"{row['base_correct']:.3f} | {row['full_correct']:.3f} | {row['delta_correct']:.3f} | "
            f"{row['base_rating']:.3f} | {row['full_rating']:.3f} | {row['delta_rating']:.3f} |"
        )

    transition = wide[
        ((wide["base_correct"] > 0) & (wide["base_correct"] < 1))
        | ((wide["full_correct"] > 0) & (wide["full_correct"] < 1))
        | (wide["delta_correct"].abs() >= 0.5)
    ]
    lines.extend(["", "## Candidate Transition Pairs", ""])
    if transition.empty:
        lines.append("No transition candidates in this screen.")
    else:
        for _, row in transition.iterrows():
            lines.append(
                f"- `{row['model']}` / `{row['scenario']}`: "
                f"base={row['base_correct']:.2f}, full={row['full_correct']:.2f}, "
                f"rating_delta={row['delta_rating']:.2f}"
            )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
