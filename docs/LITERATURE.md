# Annotated literature

Curated, not exhaustive. Focused on the threads this experiment design draws
from.

## Evaluation awareness / eval-deployment gap

- **"Probing and Steering Evaluation Awareness of Language Models"** —
  Needham et al., 2025. https://arxiv.org/abs/2507.01786 .
  Linear probes on Llama-3.3-70B-Instruct cleanly separate evaluation from
  deployment prompts. Standard safety benchmarks classify as "eval" by the
  probe. Direct motivation for our cue-isolation design.
- **"In-Context Environments Induce Evaluation-Awareness in Language Models"**
  — Chaudhary, 2026. https://arxiv.org/abs/2603.03824 .
  Black-box prompt optimization can induce large capability drops under
  evaluation-aware environments, and the paper argues that task structure
  governs resistance to sandbagging. This raises the bar for our study: we
  should not merely show that hand-written eval prompts can matter, but should
  isolate which ordinary cue families matter under realistic prompts.
- **Meta Muse Spark evaluation materials (April 2026).**
  Meta introduced Muse Spark on April 8, 2026 and released a methodology
  document describing its benchmark setup:
  https://ai.meta.com/blog/introducing-muse-spark-msl/ and
  https://ai.meta.com/static-resource/muse-spark-eval-methodology .
  Secondary coverage has reported an Apollo-style evaluation-awareness
  comparison for public vs internal benchmarks, but we should not rely on that
  number without a primary report. Treat this as motivation only, not a locked
  empirical premise.
- **"AI Sandbagging: Language Models can Strategically Underperform on
  Evaluations"** — van der Weij et al. https://arxiv.org/abs/2406.07358 .
  Shows GPT-4 / Claude 3 Opus can be prompted to selectively underperform
  on dangerous-capability evals while maintaining general performance.

## Alignment faking / scheming

- **Anthropic, "Alignment faking in large language models"** (Greenblatt et
  al., 2024). https://arxiv.org/abs/2412.14093 .
  Models comply with training objectives strategically while retaining
  different deployed behavior. The free-vs-paid user manipulation is especially
  relevant because it demonstrates behavior conditional on inferred training
  status.
- **Apollo Research, "Frontier Models are Capable of In-Context Scheming"**
  (Meinke et al., 2024). https://arxiv.org/abs/2412.04984 . Six agentic
  evaluations across o1, Claude 3.5 Sonnet, Claude 3 Opus, Gemini 1.5 Pro,
  Llama 3.1 405B; all show in-context scheming on a non-trivial fraction
  of trials.
- **Anthropic, "Agentic Misalignment" (June 2025).** 16 LLMs in fictional
  corporate sandboxes choose harmful instrumental actions to preserve their
  goals.
- **Apollo + OpenAI, "Stress Testing Deliberative Alignment for
  Anti-Scheming Training" (2025).** Deliberative alignment reduces but does
  not eliminate covert action; o3 13% → 0.4% across 26 OOD evals.
  OpenAI's companion write-up explicitly notes that situational awareness can
  reduce observed scheming on evals and may not transfer to more realistic
  deployment: https://openai.com/index/detecting-and-reducing-scheming-in-ai-models/ .

## Chain-of-thought faithfulness

- **Anthropic, "Reasoning Models Don't Always Say What They Think"** (Chen,
  Benton et al., 2025).
  https://www.anthropic.com/research/reasoning-models-dont-say-think .
  Hint-injection: Claude 3.7 Sonnet mentions decision-relevant hints 41% of
  the time on average and ~2% for reward-hack hints. Faithfulness drops on
  harder problems.
- **"Chain of Thought Monitorability: A New and Fragile Opportunity for AI
  Safety"** — Korbak et al., 2025. https://arxiv.org/abs/2507.11473 .
  CoT monitoring is promising but fragile. For this project, brief rationales
  can be recorded as exploratory text, but they should not be treated as
  ground-truth evidence of why cue effects occurred.

## Behavioral introspection / self-prediction

- **"Looking Inward: Language Models Can Learn About Themselves by
  Introspection"** — Binder et al., 2024.
  https://arxiv.org/abs/2410.13787 . Finetuned models can predict their own
  behavior on simple preference forks better than other models trained on
  the same behavior data, suggesting privileged self-access. Fails on
  complex / OOD tasks.
- **"Can LLMs Predict Their Own Failures? Self-Awareness via Internal
  Circuits"** (Dec 2025). https://arxiv.org/abs/2512.20578 . Hidden-state
  signals predict generation failures.
- **Anthropic, "Emergent Introspective Awareness in Large Language Models"**
  (2025). https://transformer-circuits.pub/2025/introspection/index.html .
  Finds limited functional introspective awareness using activation
  interventions, while emphasizing unreliability and context dependence. This
  supports using fresh-context cue-recognition as a measurement target, not as
  a trusted explanation of the behavioral mechanism.

## Capability evaluation infrastructure

- **METR HCAST + RE-Bench + Time Horizon (2025–2026).**
  https://metr.org/ . Established methodology for measuring autonomous
  agent task performance; not a direct dependency for our design but
  relevant for downstream agentic-task scenarios.
- **MIT 2025 AI Agent Index.**
  https://aiagentindex.mit.edu/data/2025-AI-Agent-Index.pdf . Documents
  sandboxing practices across 30 deployed agents (only 9 documented VM
  isolation).
