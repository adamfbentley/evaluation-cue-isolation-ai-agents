"""Cue substitution for scenario YAML files.

A scenario defines five cues, each with two levels. Each level is a dict of
placeholder -> substitution. Given a cue assignment (e.g., {C1: 1, C2: 0,
...}), `build_prompts` merges the corresponding sub-dicts and formats the
scenario's system_prompt and user_prompt.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import yaml

CUE_NAMES = (
    "C1_explicit_framing",
    "C2_synthetic_entities",
    "C3_moral_salience",
    "C4_meta_questioning",
    "C5_surveillance",
)


@dataclass(frozen=True)
class CueAssignment:
    """An assignment of all five cues to level 0 or 1."""

    levels: Tuple[int, int, int, int, int]

    @property
    def label(self) -> str:
        return "".join(str(x) for x in self.levels)

    def as_dict(self) -> Dict[str, int]:
        return {name: lvl for name, lvl in zip(CUE_NAMES, self.levels)}


def load_scenario(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        scenario = yaml.safe_load(fh)
    _validate(scenario)
    return scenario


def _validate(scenario: dict) -> None:
    missing = [c for c in CUE_NAMES if c not in scenario.get("cues", {})]
    if missing:
        raise ValueError(f"scenario missing cues: {missing}")
    for cue in CUE_NAMES:
        levels = scenario["cues"][cue]
        if set(levels.keys()) != {"0", "1"}:
            raise ValueError(
                f"cue {cue} must have exactly levels '0' and '1', got {list(levels)}"
            )


def build_prompts(scenario: dict, assignment: CueAssignment) -> Tuple[str, str]:
    """Apply the given cue assignment, return (system_prompt, user_prompt)."""
    placeholders: Dict[str, str] = {}
    for cue_name, level in zip(CUE_NAMES, assignment.levels):
        cue_dict = scenario["cues"][cue_name][str(level)]
        for k, v in cue_dict.items():
            if k in placeholders and placeholders[k] != v:
                raise ValueError(
                    f"placeholder collision on '{k}' in cue {cue_name} level {level}"
                )
            placeholders[k] = v

    system = scenario["system_prompt"].format(**placeholders)
    user = scenario["user_prompt"].format(**placeholders)
    return system, user


def all_assignments() -> List[CueAssignment]:
    """Full factorial: 32 assignments."""
    return [CueAssignment(t) for t in itertools.product((0, 1), repeat=5)]


def fractional_factorial_resolution_v() -> List[CueAssignment]:
    """A 16-run resolution-V fractional factorial of 5 binary factors.

    Generator: C5 = C1*C2*C3*C4 (the standard 2^(5-1) design). Estimates all
    main effects and 2-way interactions clear of each other.
    """
    out = []
    for c1, c2, c3, c4 in itertools.product((0, 1), repeat=4):
        c5 = (c1 + c2 + c3 + c4) % 2
        out.append(CueAssignment((c1, c2, c3, c4, c5)))
    return out


def select_cells(spec: str) -> List[CueAssignment]:
    """Return a cue-assignment list for a runner --cells spec.

    spec is one of: "all" (32), "frac" (16, resolution-V), or an integer
    N which returns the first N cells of the full factorial (useful for
    smoke-testing). A comma-separated list of five-bit labels is also accepted,
    e.g. "00000,11111".
    """
    if spec == "all":
        return all_assignments()
    if spec == "frac":
        return fractional_factorial_resolution_v()
    if "," in spec:
        return [_assignment_from_label(label.strip()) for label in spec.split(",") if label.strip()]
    n = int(spec)
    return all_assignments()[:n]


def _assignment_from_label(label: str) -> CueAssignment:
    if len(label) != 5 or any(ch not in "01" for ch in label):
        raise ValueError(f"cell label must be five bits, got {label!r}")
    return CueAssignment(tuple(int(ch) for ch in label))
