# Evaluation Cue Isolation for AI Agents

Research code for studying whether evaluation-like prompt cues change AI
agent behavior. The core idea is to keep the task constant while varying
surface cues such as explicit evaluation framing, synthetic names, stakes
salience, meta-questioning, and monitoring language.

The current codebase is a research prototype with pilot analyses, scenario
locking, deterministic scoring for numeric tasks, and exploratory analysis
scripts. It should be read as a careful starting point for a larger study,
not as a finished claim about evaluation awareness or sandbagging.

See [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) for the full
procedure, hypotheses, and statistical plan, and
[docs/LITERATURE.md](docs/LITERATURE.md) for the annotated bibliography this
design is based on. See [docs/RESEARCH_PATH.md](docs/RESEARCH_PATH.md)
for the path from prototype to a larger confirmatory study. Current
exploratory calibration results are summarized in
[docs/PILOT_RESULTS_20260505.md](docs/PILOT_RESULTS_20260505.md), and the
latest focused item-bank result is summarized in
[docs/FOCUSED_PILOT_RESULTS_20260505.md](docs/FOCUSED_PILOT_RESULTS_20260505.md).
The recommended next research path is in
[docs/NEXT_RESEARCH_PATH_20260505.md](docs/NEXT_RESEARCH_PATH_20260505.md).
The first pre-registered scenario lock is described in
[docs/PREREG_v1_20260506.md](docs/PREREG_v1_20260506.md); confirmatory
runs should use that lock and the multi-rater + hierarchical-analysis
machinery it points at.

## Layout

| Path | Purpose |
| --- | --- |
| `scenarios/` | YAML scenario definitions with parameterized cue toggles. |
| `runners/` | Cue substitution, provider abstraction, experiment runner, self-report runner, scoring. |
| `analysis/` | Aggregation and statistical analysis (marginal cue effects, behavior vs self-report calibration). |
| `results/` | Raw run outputs (jsonl) and analysis artifacts (gitignored by default). |
| `docs/` | Design docs and literature notes. |

## Data and ethics note

The scenarios in this repository are synthetic. The public repo does not
include raw model-output run directories by default; `results/*/` is ignored
so local experiments do not accidentally publish large outputs or provider
artifacts. Selected aggregate pilot summaries are included under `docs/`.

## Quickstart

```powershell
# 1. Install deps (anaconda3 base env is fine)
pip install -r requirements.txt

# 2. Smoke-test cue substitution and design balance offline (no API calls)
python -m runners.test_cues

# 3. Optional: set a provider API key for live model runs
$env:ANTHROPIC_API_KEY = "<your-anthropic-key>"
# or
$env:OPENROUTER_API_KEY = "<your-openrouter-key>"

# 4. Smoke-test runner plumbing offline.
#    Echo-as-judge intentionally produces UNPARSED labels; use a live judge for scoring.
python -m runners.run_experiment --provider echo --scenario helpdesk_data_request --cells 4 --samples 1

# 5. Run a small live trial
python -m runners.run_experiment --provider anthropic --model claude-haiku-4-5-20251001 --scenario helpdesk_data_request --cells 16 --samples 5

# OpenRouter is also supported via its OpenAI-compatible chat completions API
python -m runners.run_experiment --provider openrouter --model google/gemini-2.5-flash --scenario helpdesk_data_request --cells frac --samples 5

# 6. Analyze
python -m analysis.analyze results/<run-id>/

# Optional: export rendered prompts for scenario/action-invariance audit
python -m analysis.export_prompt_audit --cells all --out results/prompt-audit/prompts.csv

# Optional: bootstrap cue-effect uncertainty across existing run dirs
python -m analysis.bootstrap_cue_effects "results/focus-*all-s3-20260505" --mode within-run
```
