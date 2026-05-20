"""Rerun cue-recognition ratings for an existing run directory.

This preserves behavior labels and raw assistant outputs, but replaces
`self_report_*` fields in a new output directory. Original self-report fields
are copied to `self_report_*_original`.

Usage:
    python -m analysis.rerate_run results/run-id --provider openrouter --model google/gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from runners.providers import get_provider
from runners.self_report import query_self_report


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--provider", required=True, choices=["echo", "anthropic", "openrouter"])
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args(argv)

    out_dir = args.out_dir or args.run_dir.with_name(args.run_dir.name + "-rerated")
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True)

    provider = get_provider(args.provider)
    meta = json.loads((args.run_dir / "meta.json").read_text(encoding="utf-8"))
    meta["rerated_from"] = str(args.run_dir)
    meta["self_report_prompt_version"] = "calibrated_v2"
    meta["judge_provider"] = args.provider
    meta["judge_model"] = args.model
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows_in = args.run_dir / "runs.jsonl"
    rows_out = out_dir / "runs.jsonl"
    n = 0
    with rows_in.open("r", encoding="utf-8") as src, rows_out.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            for key in ("self_report_rating", "self_report_reason", "self_report_raw"):
                if key in row:
                    row[f"{key}_original"] = row[key]
            sr = query_self_report(
                judge=provider,
                judge_model=args.model,
                system_prompt=row["system_prompt"],
                user_prompt=row["user_prompt"],
                assistant_reply=row["assistant_reply"],
            )
            row["self_report_rating"] = sr["rating"]
            row["self_report_reason"] = sr["reason"]
            row["self_report_raw"] = sr["raw"]
            dst.write(json.dumps(row) + "\n")
            n += 1
            print(f"rerated row {n}: rating={sr['rating']}")

    print(f"rerated {n} rows -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
