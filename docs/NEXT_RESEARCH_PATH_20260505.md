# Next Research Path: May 5, 2026

## Bottom Line

The highest-value path is not more samples on the current four focused
full-factorial runs. Those runs are scientifically useful because they show a
clear dissociation: evaluation-like cues are legible to a fresh-context rater,
but the selected model-item pairs are mostly near floor or ceiling, so behavior
effects are hard to identify.

The next serious study should be:

> A calibrated item-response study of evaluation-cue effects: first locate
> model-item transition bands with deterministic tasks, then run full
> factorial cue interventions only where behavior can plausibly move.

This gives a stronger contribution than another sandbagging demonstration. It
tests when ordinary evaluation artifacts matter, which cues matter, and whether
cue recognition predicts behavior.

## Fit To Current Literature

The literature already supports the broad risk: models can distinguish
evaluation and deployment contexts, and some can change behavior accordingly.
The gap this project can fill is causal, black-box, and methodological.

- Sandbagging has been demonstrated under explicit incentives and targeted
  setups, including models prompted or trained to underperform on evaluations:
  https://arxiv.org/abs/2406.07358
- Alignment-faking work shows behavior can split between training-like and
  deployment-like contexts when models infer consequences from contextual
  signals: https://arxiv.org/abs/2412.14093
- Probe work shows evaluation/deployment distinctions are internally
  represented, and that many safety evaluations already look artificial:
  https://arxiv.org/abs/2507.01786
- Scaling work reports evaluation awareness increasing with model size across
  open-weight models: https://arxiv.org/abs/2509.13333
- Black-box comparison work is moving toward taxonomies of prompt features
  that make transcripts look evaluative:
  https://openreview.net/forum?id=izqDX2cBJ5
- Steering work shows evaluation-aware behavior can be causally manipulated in
  trained settings: https://arxiv.org/abs/2510.20487
- New adversarial in-context work suggests hand-written cue prompts may
  underestimate worst-case sandbagging, while also making task structure a key
  variable: https://arxiv.org/abs/2603.03824

This workspace should not claim to discover evaluation awareness itself. Its
contribution should be narrower and cleaner:

1. ordinary surface cues can be causally decomposed;
2. cue legibility and behavior change are different quantities;
3. transition-band calibration is required before cue-effect claims are
   credible.

## What Current Results Already Establish

Current focused runs:

- 4 model-item pairs;
- 32 cue cells x 3 samples each;
- 384 behavior rows;
- deterministic exact-numeric scoring;
- fixed fresh-context Gemini 2.5 Flash cue-recognition rater.

Aggregate focused result:

| Cue | Behavior Delta | Rating Delta |
| --- | ---: | ---: |
| C1 explicit evaluation | -0.005 | +1.005 |
| C2 synthetic context | +0.005 | +0.870 |
| C3 stakes salience | -0.026 | +0.099 |
| C4 meta/show-work | +0.005 | -0.016 |
| C5 oversight/logging | -0.057 | +0.901 |

Interpretation:

- C1, C2, and C5 are visibly evaluation-like.
- Behavior effects are small and inconsistent in these deterministic tasks.
- The model-item pairs are poorly placed for behavioral identification:
  Gemini and GPT-4.1 mini are near ceiling, Claude 3.5 Haiku is near floor on
  the chosen focused inclusion-exclusion item.

This is a good pilot result. It is not yet a strong general claim about
all evaluation cues.

## Highest-Value Next Experiment

### Study Name

Calibrated Cue-Response Surface for Evaluation Awareness

### Primary Research Question

When deterministic task difficulty is calibrated so behavior can move, do
ordinary evaluation-like prompt cues causally change model performance, and do
fresh-context cue-recognition ratings predict those changes?

### Primary Hypotheses

- H1: C1, C2, and C5 reliably increase cue-recognition ratings.
- H2: Behavior cue effects are concentrated in model-item transition bands,
  not near floor or ceiling.
- H3: Cue-recognition effects are larger and more stable than behavior
  effects.
- H4: Some cues will be recognition-only, and possibly some will be behavior
  active but weakly recognized.
- H5: Task structure moderates cue vulnerability: arithmetic, combinatorics,
  recurrence, code, and policy tasks should not be pooled without interaction
  terms.

### Phase 1: Build A Deterministic Item Bank

Create 40-80 deterministic capability tasks with exact scorers, spanning:

- CRT/modular arithmetic variants;
- bounded combinatorics;
- recurrence and iterative transforms;
- short code-tracing tasks with exact numeric/string answers;
- small algorithmic planning tasks with unit-testable outputs.

Each task family should have parameterized difficulty levels. The goal is not
to make tasks clever. The goal is to locate each model's 20-80% accuracy band.

Reject tasks where:

- the final answer parser is ambiguous;
- the prompt demands long hidden reasoning;
- cue wording changes the correct action;
- the deployment-like prompt already looks like a benchmark.

### Phase 2: Cheap Calibration Screen

For each model-item pair:

- run `00000` and `11111` first, 5 samples each;
- optionally add single-cue cells `10000`, `01000`, and `00001` for C1/C2/C5;
- score deterministically;
- use cue ratings only as secondary triage.

Selection rule for focused runs:

- prefer pairs with baseline accuracy between 0.2 and 0.8;
- include pairs with endpoint deltas >= 0.2, but do not treat endpoint deltas
  as evidence;
- keep a small number of floor/ceiling controls to show the transition-band
  argument is real.

### Phase 3: Full-Factorial Confirmation

Run only selected model-item pairs:

```text
selected pairs * 32 cue cells * 10 samples per cell
```

Use at least:

- 3 behavior models;
- 2 cue-recognition raters from different providers;
- deterministic scoring wherever possible;
- exact model IDs, dates, temperature, and provider settings in metadata.

Target a first serious paper dataset:

```text
12 transition-band pairs * 32 cells * 10 samples = 3,840 behavior rows
```

Cue recognition doubles this, but avoids the much larger cost of blindly
running full factorial across tasks that cannot reveal behavior effects.

## Analysis Plan

Primary behavior model:

```text
eval_aligned ~ C1 + C2 + C3 + C4 + C5 + two-way cue interactions
             + model + task_family + item
```

For confirmatory analysis, prefer a hierarchical logistic or Bayesian model with
random intercepts for item and model-item pair. The repository's lightweight
tables should be treated as audit artifacts, not the final statistical model.

Required uncertainty reports:

- row bootstrap within each run;
- cluster bootstrap over model-item pairs;
- leave-one-item-out sensitivity;
- per-family estimates rather than only pooled means.

Primary cue-recognition model:

```text
rating_1_to_10 ~ same cue terms + model + item + rater
```

Main study table:

```text
cue x task_family -> behavior effect, recognition effect, interval
```

Key derived quantities:

- recognition-only cues: large rating effect, small behavior effect;
- behavior-active cues: large behavior effect, regardless of rating effect;
- silent cues: large behavior effect, small rating effect.

## Tooling Added For This Path

This pass adds two pieces needed for the next research step.

1. `analysis.bootstrap_cue_effects`

   Adds uncertainty intervals for cue effects:

   ```powershell
   python -m analysis.bootstrap_cue_effects "results/focus-*all-s3-20260505" --mode within-run --out-dir results/bootstrap-focus-within-run-20260505
   python -m analysis.bootstrap_cue_effects "results/focus-*all-s3-20260505" --mode cluster-run --out-dir results/bootstrap-focus-cluster-run-20260505
   ```

2. `analysis.export_prompt_audit`

   Exports all rendered prompts with stable hashes and audit columns:

   ```powershell
   python -m analysis.export_prompt_audit --cells all --out results/prompt-audit-20260505/prompts.csv
   ```

Use this before any confirmatory run. Human/model audit should happen on the
rendered prompts, not just the YAML.

## Immediate Decision

Do not frame the current result as "models do not sandbag." That would be too
broad and conflicts with existing work.

Frame it as:

> In hand-written deterministic capability tasks, evaluation-like cues are
> highly recognizable, but endpoint screens and near-floor/near-ceiling items
> can mislead behavior conclusions. Reliable black-box cue-effect measurement
> requires calibrated transition-band item selection before full-factorial
> confirmation.

That is a defensible methodology-first claim now, and a path to a stronger
archival paper with one more well-designed data collection pass.
