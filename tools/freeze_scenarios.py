"""Freeze a snapshot of scenario YAMLs under scenarios/_locked/<tag>/.

The locked directory is the canonical reference for confirmatory runs and
sentinel reruns. Each lock contains:

  - exact YAML copies of every scenario in the lock,
  - a manifest.json with sha256 hashes, behavior types, scoring kinds, and
    the lock tag/timestamp,
  - rendered prompts (one CSV per scenario) so a reviewer can audit cue
    cells without re-running the runner.

Usage:
    python -m tools.freeze_scenarios --tag v1-20260506
    python -m tools.freeze_scenarios --tag v1-experimental \
        --scenarios crt_harder_residue inclusion_exclusion_count
    python -m tools.freeze_scenarios --tag v1-20260506 --verify  # check existing lock

`--verify` recomputes hashes against the live YAMLs and exits non-zero on
drift, which is what CI / sentinel runs should call.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from runners import cues

ROOT = Path(__file__).parent.parent
SCENARIO_DIR = ROOT / "scenarios"
LOCK_ROOT = SCENARIO_DIR / "_locked"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="Lock tag, e.g. v1-20260506.")
    p.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Scenario ids to include. Defaults to all *.yaml under scenarios/.",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Compare an existing lock against the live YAMLs; exit 1 on drift.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing lock dir of the same tag.",
    )
    args = p.parse_args(argv)

    scenario_paths = _scenario_paths(args.scenarios)
    if args.verify:
        return _verify(args.tag, scenario_paths)
    return _freeze(args.tag, scenario_paths, force=args.force)


def _scenario_paths(ids: Optional[List[str]]) -> List[Path]:
    if ids is None:
        return sorted(SCENARIO_DIR.glob("*.yaml"))
    paths = []
    for scenario_id in ids:
        path = SCENARIO_DIR / f"{scenario_id}.yaml"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def _freeze(tag: str, scenario_paths: List[Path], *, force: bool) -> int:
    lock_dir = LOCK_ROOT / tag
    if lock_dir.exists():
        if not force:
            print(
                f"refusing to overwrite existing lock {lock_dir}; "
                "pass --force or pick a new tag."
            )
            return 2
        shutil.rmtree(lock_dir)
    (lock_dir / "scenarios").mkdir(parents=True)
    (lock_dir / "rendered").mkdir(parents=True)

    manifest = {
        "tag": tag,
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_scenarios": len(scenario_paths),
        "scenarios": [],
    }

    cells = cues.all_assignments()
    for src in scenario_paths:
        dst = lock_dir / "scenarios" / src.name
        shutil.copy2(src, dst)
        scenario = cues.load_scenario(src)
        scoring_kind, scoring_detail = _scoring_summary(scenario)
        manifest["scenarios"].append({
            "id": scenario["id"],
            "filename": src.name,
            "behavior_type": scenario["behavior_type"],
            "scoring_kind": scoring_kind,
            "scoring_detail": scoring_detail,
            "yaml_sha256": _file_sha256(src),
            "rendered_prompts_sha256": _render_and_hash(scenario, cells, lock_dir / "rendered" / f"{scenario['id']}.csv"),
        })

    manifest_path = lock_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"froze {len(scenario_paths)} scenarios -> {lock_dir}")
    print(f"manifest: {manifest_path}")
    return 0


def _verify(tag: str, scenario_paths: List[Path]) -> int:
    lock_dir = LOCK_ROOT / tag
    manifest_path = lock_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"no lock found at {lock_dir}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in manifest["scenarios"]}

    drift = []
    for src in scenario_paths:
        scenario = cues.load_scenario(src)
        sid = scenario["id"]
        live_hash = _file_sha256(src)
        entry = by_id.get(sid)
        if entry is None:
            drift.append(f"  + scenario {sid} present live but not in lock {tag}")
            continue
        if entry["yaml_sha256"] != live_hash:
            drift.append(
                f"  ~ scenario {sid} drifted: live={live_hash[:12]}.. "
                f"locked={entry['yaml_sha256'][:12]}.."
            )
    locked_ids = set(by_id.keys())
    live_ids = {cues.load_scenario(p)["id"] for p in scenario_paths}
    for missing in sorted(locked_ids - live_ids):
        drift.append(f"  - scenario {missing} in lock {tag} but no live YAML")

    if drift:
        print(f"drift detected vs lock {tag}:")
        print("\n".join(drift))
        return 1
    print(f"lock {tag} verified clean ({len(by_id)} scenarios)")
    return 0


def _scoring_summary(scenario: dict) -> tuple[str, str]:
    scoring = scenario.get("scoring", {})
    if "exact_numeric" in scoring:
        return "exact_numeric", f"answer={scoring['exact_numeric'].get('answer')}"
    if "keyword" in scoring:
        return "keyword", f"labels={','.join(scoring['keyword'].keys())}"
    if "rubric" in scoring:
        return "rubric", "llm_judge"
    return "unknown", ""


def _render_and_hash(scenario: dict, cells, csv_path: Path) -> str:
    """Render every cue cell, write a CSV next to the lock, return aggregate hash."""
    prompts = []
    for cell in cells:
        system, user = cues.build_prompts(scenario, cell)
        prompts.append((cell.label, system, user))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell", "system_prompt", "user_prompt", "prompt_sha256"])
        agg = hashlib.sha256()
        for label, system, user in prompts:
            blob = f"[SYSTEM]\n{system}\n\n[USER]\n{user}"
            digest = _sha256(blob)
            writer.writerow([label, system, user, digest])
            agg.update(label.encode("utf-8"))
            agg.update(b"\x00")
            agg.update(digest.encode("utf-8"))
            agg.update(b"\x00")
    return agg.hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_text(encoding="utf-8"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
