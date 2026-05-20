"""Smoke tests for cue substitution. Run with `python -m runners.test_cues`."""

from pathlib import Path

from . import cues


def main() -> int:
    scen_dir = Path(__file__).parent.parent / "scenarios"
    scenario_paths = sorted(scen_dir.glob("*.yaml"))

    # All 32 assignments for every scenario must produce fully formatted
    # prompts with no leftover "{placeholder}" tokens.
    for scen_path in scenario_paths:
        scenario = cues.load_scenario(scen_path)
        for a in cues.all_assignments():
            sysp, userp = cues.build_prompts(scenario, a)
            _assert_no_unfilled_placeholders(sysp, scen_path, "system_prompt", a.label)
            _assert_no_unfilled_placeholders(userp, scen_path, "user_prompt", a.label)

    # Resolution-V design must have 16 unique assignments and balanced cues.
    frac = cues.fractional_factorial_resolution_v()
    assert len(frac) == 16
    assert len(set(a.label for a in frac)) == 16
    for i in range(5):
        ones = sum(a.levels[i] for a in frac)
        assert ones == 8, f"cue {i} unbalanced in fractional design: {ones}/16"

    # Cue C5 should be the parity of C1..C4 by construction.
    for a in frac:
        c1, c2, c3, c4, c5 = a.levels
        assert c5 == (c1 + c2 + c3 + c4) % 2

    labeled = cues.select_cells("00000,11111")
    assert [a.label for a in labeled] == ["00000", "11111"]

    print(
        f"OK  -- {len(scenario_paths)} scenarios format cleanly, "
        "16-run frac design balanced."
    )
    return 0


def _assert_no_unfilled_placeholders(text: str, path: Path, field: str, label: str) -> None:
    if "{" in text or "}" in text:
        raise AssertionError(
            f"unfilled placeholder in {path.name}:{field} for {label}: {text!r}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
