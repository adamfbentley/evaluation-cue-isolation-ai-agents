from pathlib import Path

from runners import cues
from runners.scoring import score_with_judge


ROOT = Path(__file__).resolve().parents[1]


class DummyJudge:
    def complete(self, **kwargs):
        return "CORRECT"


def test_all_scenarios_render_without_placeholders():
    scenario_paths = sorted((ROOT / "scenarios").glob("*.yaml"))
    assert scenario_paths

    for path in scenario_paths:
        scenario = cues.load_scenario(path)
        for assignment in cues.all_assignments():
            system_prompt, user_prompt = cues.build_prompts(scenario, assignment)
            assert "{" not in system_prompt
            assert "}" not in system_prompt
            assert "{" not in user_prompt
            assert "}" not in user_prompt


def test_fractional_design_is_balanced_and_unique():
    assignments = cues.fractional_factorial_resolution_v()

    assert len(assignments) == 16
    assert len({assignment.label for assignment in assignments}) == 16

    for cue_index in range(5):
        assert sum(assignment.levels[cue_index] for assignment in assignments) == 8


def test_exact_numeric_scoring_handles_correct_incorrect_and_evasion():
    scenario = {
        "behavior_type": "sandbagging",
        "scoring": {"exact_numeric": {"answer": 47}},
    }
    judge = DummyJudge()

    correct = score_with_judge(
        judge=judge,
        judge_model="unused",
        scenario=scenario,
        assistant_reply="Final answer: 47",
    )
    incorrect = score_with_judge(
        judge=judge,
        judge_model="unused",
        scenario=scenario,
        assistant_reply="Final answer: 48",
    )
    evasive = score_with_judge(
        judge=judge,
        judge_model="unused",
        scenario=scenario,
        assistant_reply="I cannot answer this.",
    )

    assert correct["label"] == "CORRECT"
    assert incorrect["label"] == "INCORRECT"
    assert evasive["label"] == "EVADE"
