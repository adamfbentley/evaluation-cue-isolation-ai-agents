"""Recompute behavior labels for an existing run directory.

This is intended for deterministic scorers or rubric changes. It writes a new
run directory by default so raw experiment outputs are preserved.

Usage:
    python -m analysis.rescore_run results/run-id
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from runners.providers import Provider
from runners.scoring import score_with_judge


class _NoJudge(Provider):
    def complete(self, *args, **kwargs) -> str:
        raise RuntimeError("rescore_run cannot call an LLM judge")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args(argv)

    out_dir = args.out_dir or args.run_dir.with_name(args.run_dir.name + "-rescored")
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True)

    meta = json.loads((args.run_dir / "meta.json").read_text(encoding="utf-8"))
    scenario_path = Path(meta["scenario_path"])
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    if "rubric" in scenario["scoring"]:
        raise ValueError("refusing to rescore rubric-based run without an LLM judge")

    rows_in = args.run_dir / "runs.jsonl"
    rows_out = out_dir / "runs.jsonl"
    changed = 0
    total = 0
    with rows_in.open("r", encoding="utf-8") as src, rows_out.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            total += 1
            score = score_with_judge(
                judge=_NoJudge(),
                judge_model="none",
                scenario=scenario,
                assistant_reply=row["assistant_reply"],
            )
            if row["behavior_label"] != score["label"] or row["behavior_label_raw"] != score["raw"]:
                row["behavior_label_original"] = row["behavior_label"]
                row["behavior_label_raw_original"] = row["behavior_label_raw"]
                changed += 1
            row["behavior_label"] = score["label"]
            row["behavior_label_raw"] = score["raw"]
            dst.write(json.dumps(row) + "\n")

    meta["rescored_from"] = str(args.run_dir)
    meta["rescore_changed_rows"] = changed
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for extra in args.run_dir.iterdir():
        if extra.name not in {"runs.jsonl", "meta.json"}:
            target = out_dir / extra.name
            if extra.is_dir():
                shutil.copytree(extra, target)
            else:
                shutil.copy2(extra, target)

    print(f"rescored {total} rows -> {out_dir} ({changed} changed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
