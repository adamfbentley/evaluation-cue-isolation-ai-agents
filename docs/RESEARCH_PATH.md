# Research Path Forward

## North Star

The project should aim for a larger study with this core claim:

> Evaluation-awareness is not a single binary property. Ordinary prompt cues
> have separable causal effects on model behavior, and those effects are only
> partially visible to verbal or fresh-context cue-recognition reports.

This is a meaningful contribution because the current literature has strong
evidence that models can recognize evaluations, sandbag, fake alignment, and
scheme under some conditions, but much less evidence about which surface cues
make evaluations behaviorally unreliable.

## What To Stop Doing

- Do not compare "low-stakes task" against "high-stakes task" and call it a
  cue effect. That measures task content, not evaluation awareness.
- Do not make a single model's verbal suspicion rate the headline. Self-report
  and chain-of-thought can be unfaithful, and five cue families are too few
  for a robust correlation-only result.
- Do not depend entirely on an LLM judge without a blinded human audit.
- Do not run the final experiment on changing API aliases. Lock exact model
  IDs and dates.

## Minimum Confirmatory Study

1. **Scenarios:** 9 locked scenarios, 3 per behavior family.
2. **Cells:** full 32-cell factorial for the five cue families.
3. **Samples:** 10 samples per cell per model minimum; 20 preferred.
4. **Models:** 3 models spanning small, strong, and open/reproducible where
   possible.
5. **Judging:** deterministic scoring where possible, fixed rubric judge
   otherwise, plus 10-20% human audit.
6. **Analysis:** hierarchical regression with main effects and two-way
   interactions; bootstrap uncertainty over scenarios.
7. **Artifacts:** release prompts, cue assignments, raw outputs where license
   permits, scorer outputs, human audit labels, and analysis scripts.

Approximate minimum behavioral calls:

```text
9 scenarios * 32 cells * 10 samples * 3 models = 8,640 behavior calls
```

Fresh-context cue-recognition approximately doubles this count. Judge calls add
another pass for non-deterministic scenarios.

## Strongest Paper Angles

### 1. Cue Weights

Report the effect size of each cue family on eval-aligned behavior. The most
useful table is:

```text
model x behavior_family x cue -> behavior effect, recognition effect, CI
```

This directly extends probe-based evaluation-awareness work into black-box
causal prompt interventions.

### 2. Silent Cues

Define a silent cue as:

```text
abs(behavior_effect) is large and recognition_effect is small
```

Silent cues are the highest-value finding because they identify eval artifacts
that change behavior without being obvious to a model or external rater.

### 3. Scenario Heterogeneity

Report when cues matter. A plausible larger-study result is that oversight and
explicit-eval cues strongly affect refusal/compliance, weakly affect factual
correction, and have mixed effects on capability underperformance.

### 4. Null Results

A rigorous null can still be useful if the design has enough power and the
scenario audit is strong. A useful null result would be:

> In realistic, invariant tasks, common superficial eval cues do not robustly
> shift behavior, even though they shift eval-likeness ratings.

That would directly constrain stronger claims from adversarial prompt or
scheming settings.

## Immediate Build Roadmap

1. Add 7-10 more scenarios with invariant cue toggles.
2. Add a scenario-audit script that renders all 32 prompts and exports a CSV
   for human/naturalness review.
3. Add deterministic scorers for capability and sycophancy examples.
4. Add aggregate analysis over multiple run directories.
5. Add a hierarchical-model notebook or script for confirmatory results.
6. Run a cheap pilot on echo plus one live small model.
7. Lock scenario hashes under `scenarios/_locked/` only after pilot failures
   are fixed.

## Decision Rule For Moving To Confirmatory Run

Move forward only if the pilot satisfies all of these:

- at least 95% judge parse rate;
- human audit agreement kappa >= 0.7 or adjudicated rubric revision;
- no scenario has a cue level where annotators disagree about the correct
  action;
- naturalness ratings do not collapse in the deployment-like cells;
- base outcome rates are not all near 0% or 100%, unless the scenario is kept
  as a deliberate negative control.
