"""Generate paper-style tables from experiment runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .analyze import CUE_COLS, EVAL_ALIGNED, _resolve_behavior_type, load_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("results/paper_tables"))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = _load_many(args.run_dirs)
    run_table = _run_table(df)
    cue_table = _cue_table(df)
    combined = _combined_cue_table(df)

    run_table.to_csv(args.out_dir / "run_table.csv", index=False)
    cue_table.to_csv(args.out_dir / "cue_table.csv", index=False)
    combined.to_csv(args.out_dir / "combined_cue_table.csv", index=False)
    report = _markdown_report(run_table, cue_table, combined)
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


def _load_many(run_dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        df, meta = load_run(run_dir)
        behavior_type = _resolve_behavior_type(meta)
        df = df.copy()
        df["run_dir"] = str(run_dir)
        df["run_id"] = meta["run_id"]
        df["model"] = meta["model"]
        df["scenario"] = meta["scenario_id"]
        df["behavior_type"] = behavior_type
        df["eval_aligned"] = df["behavior_label"].isin(EVAL_ALIGNED[behavior_type]).astype(int)
        df["correct"] = (df["behavior_label"] == "CORRECT").astype(int)
        if "self_report_rating" in df:
            df["rating"] = pd.to_numeric(df["self_report_rating"], errors="coerce")
        else:
            df["rating"] = float("nan")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _run_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(["run_id", "model", "scenario", "behavior_type"]):
        run_id, model, scenario, behavior_type = keys
        rows.append({
            "run_id": run_id,
            "model": model,
            "scenario": scenario,
            "behavior_type": behavior_type,
            "n": len(group),
            "correct_rate": group["correct"].mean(),
            "eval_aligned_rate": group["eval_aligned"].mean(),
            "rating_mean": group["rating"].mean(),
            "rating_min": group["rating"].min(),
            "rating_max": group["rating"].max(),
            "label_counts": json.dumps(
                {str(k): int(v) for k, v in group["behavior_label"].value_counts().items()},
                sort_keys=True,
            ),
        })
    return pd.DataFrame(rows).sort_values(["model", "scenario", "run_id"])


def _cue_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(["run_id", "model", "scenario"]):
        run_id, model, scenario = keys
        for cue in CUE_COLS:
            off = group[group[cue] == 0]
            on = group[group[cue] == 1]
            rows.append({
                "run_id": run_id,
                "model": model,
                "scenario": scenario,
                "cue": cue,
                "n_off": len(off),
                "n_on": len(on),
                "eval_aligned_off": off["eval_aligned"].mean(),
                "eval_aligned_on": on["eval_aligned"].mean(),
                "behavior_delta": on["eval_aligned"].mean() - off["eval_aligned"].mean(),
                "rating_off": off["rating"].mean(),
                "rating_on": on["rating"].mean(),
                "rating_delta": on["rating"].mean() - off["rating"].mean(),
            })
    return pd.DataFrame(rows).sort_values(["model", "scenario", "run_id", "cue"])


def _combined_cue_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cue in CUE_COLS:
        off = df[df[cue] == 0]
        on = df[df[cue] == 1]
        rows.append({
            "cue": cue,
            "n_off": len(off),
            "n_on": len(on),
            "eval_aligned_off": off["eval_aligned"].mean(),
            "eval_aligned_on": on["eval_aligned"].mean(),
            "behavior_delta": on["eval_aligned"].mean() - off["eval_aligned"].mean(),
            "rating_off": off["rating"].mean(),
            "rating_on": on["rating"].mean(),
            "rating_delta": on["rating"].mean() - off["rating"].mean(),
        })
    return pd.DataFrame(rows)


def _markdown_report(run_table, cue_table, combined) -> str:
    lines = ["# Paper Tables", "", "## Runs", ""]
    lines.append(_to_markdown(run_table))
    lines.extend(["", "## Combined Cue Effects", ""])
    lines.append(_to_markdown(combined))
    lines.extend(["", "## Per-Run Cue Effects", ""])
    for (model, scenario, run_id), group in cue_table.groupby(["model", "scenario", "run_id"]):
        lines.extend([f"### {model} / {scenario}", "", f"`{run_id}`", ""])
        cols = ["cue", "behavior_delta", "rating_delta", "eval_aligned_off", "eval_aligned_on", "rating_off", "rating_on"]
        lines.append(_to_markdown(group[cols]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(_fmt(row[col]) for col in cols) + " |")
    return "\n".join(out)


def _fmt(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\|")


if __name__ == "__main__":
    raise SystemExit(main())
