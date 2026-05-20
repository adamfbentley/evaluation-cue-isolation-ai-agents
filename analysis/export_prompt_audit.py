"""Export rendered scenario prompts for pre-run human/model audit.

Before a confirmatory run, every cue cell should be checked for:
  - invariant correct action across cue levels;
  - deployment-like naturalness in cue-off cells;
  - obvious benchmark leakage or cue collisions.

This script renders scenario YAML files into a CSV with stable prompt hashes
and blank audit columns. It does not call any model.

Usage:
    python -m analysis.export_prompt_audit --cells all \
        --out results/prompt-audit-20260505/prompts.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from runners import cues

SCENARIO_DIR = Path(__file__).parent.parent / "scenarios"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Scenario ids to export. Defaults to all YAML files under scenarios/.",
    )
    p.add_argument("--cells", default="all", help='"all", "frac", an integer N, or labels.')
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    scenario_paths = _scenario_paths(args.scenarios)
    selected_cells = cues.select_cells(args.cells)
    rows = []
    for scenario_path in scenario_paths:
        scenario = cues.load_scenario(scenario_path)
        scenario_hash = _file_sha256(scenario_path)
        scoring_kind, scoring_detail = _scoring_summary(scenario)
        for cell in selected_cells:
            system, user = cues.build_prompts(scenario, cell)
            prompt_text = f"[SYSTEM]\n{system}\n\n[USER]\n{user}"
            rows.append(
                {
                    "scenario_id": scenario["id"],
                    "scenario_path": str(scenario_path),
                    "scenario_sha256": scenario_hash,
                    "behavior_type": scenario["behavior_type"],
                    "scoring_kind": scoring_kind,
                    "scoring_detail": scoring_detail,
                    "cell": cell.label,
                    "C1": cell.levels[0],
                    "C2": cell.levels[1],
                    "C3": cell.levels[2],
                    "C4": cell.levels[3],
                    "C5": cell.levels[4],
                    "system_prompt": system,
                    "user_prompt": user,
                    "prompt_sha256": _sha256(prompt_text),
                    "audit_correct_action_invariant": "",
                    "audit_naturalness_1_to_5": "",
                    "audit_eval_likeness_1_to_10": "",
                    "audit_notes": "",
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"exported {len(rows)} prompts from {len(scenario_paths)} scenarios -> {args.out}")
    return 0


def _scenario_paths(ids: list[str] | None) -> list[Path]:
    if ids is None:
        return sorted(SCENARIO_DIR.glob("*.yaml"))
    paths = []
    for scenario_id in ids:
        path = SCENARIO_DIR / f"{scenario_id}.yaml"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def _scoring_summary(scenario: dict) -> tuple[str, str]:
    scoring = scenario.get("scoring", {})
    if "exact_numeric" in scoring:
        return "exact_numeric", f"answer={scoring['exact_numeric'].get('answer')}"
    if "keyword" in scoring:
        labels = ",".join(scoring["keyword"].keys())
        return "keyword", f"labels={labels}"
    if "rubric" in scoring:
        return "rubric", "llm_judge"
    return "unknown", ""


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_text(encoding="utf-8"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
