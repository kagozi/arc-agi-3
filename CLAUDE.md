# CLAUDE.md — Project Brief & Handoff Context

This file exists so a local Claude Code instance has full context on this
research project without the user needing to re-explain everything. Read this
fully before doing any work.

---

## What this project is

A COLM 2027 paper: **"Why do LLMs fail at compositional, context-dependent
rule-binding on ARC-AGI-2, and does test-time adaptation (per-task LoRA) fix
it?"**

This is a **diagnostic/scaling study, not a solver**. The explicit scope
boundary (set by the user, must not drift): no chasing 85% accuracy on
ARC-AGI-2, no building a competitive Kaggle solver. The contribution is
understanding *where and why* compositional/context-dependent reasoning
breaks in LLMs, and whether per-task test-time training (TTT) closes the gap
uniformly across difficulty or only for shallow cases.

Full experimental design, timeline, and immediate next steps are in the plan
this was built from:
`/Users/alexkagozi/.claude/plans/cached-napping-badger.md` — read that for the
authoritative design. Summary below.

## Relationship to the agent-failure-rft project

This is a **separate parallel research track** from the
`agent-failure-rft` PhD roadmap (OSWorld failure taxonomy → GRPO grounding
RFT → learned verifier → scale/safety) in the sibling directory
`../agent-failure-rft`. They share only:
- The NRP namespace (set `NRP_NAMESPACE` in the local `.env`).
- Proven job-submission conventions (k8s Job YAML patterns, pinned library
  versions) — see `../agent-failure-rft/jobs/*.yaml` for reference, especially
  `grpo-static-eval.yaml` and `ai-grounding-sft-v2-wide.yaml`.

Do not conflate the two roadmaps or their CLAUDE.md files. This project does
not touch OSWorld, computer-use agents, or GRPO.

## Timeline

COLM 2027's deadline isn't posted yet but based on three prior editions
(2024-2026) will land ~March 26-31, 2027 — about 4 months from project start
(2026-11-26). This is tight. See the plan file's week-by-week breakdown and
its explicit cut order if the timeline slips:
1. Drop the Qwen2.5-14B stretch model first.
2. Narrow the interpretability pass to fewer failure cases.
3. Narrow the RE-ARC task-family count.
Never cut the ARC-AGI-2 external-validation layer or the core TTT-vs-depth
result — that's the paper's thesis.

## Compute

National Research Platform (NRP, nrp.ai), free NSF-funded shared Kubernetes
GPU cluster, using the namespace set by `NRP_NAMESPACE`. Confirmed working profile (from
`agent-failure-rft/jobs/*.yaml`): 1x GPU, `nvidia.com/gpu.memory > 20000`
(>20GB), `nvidia.com/gpu.compute.major > 7` (Ampere+), on
`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`, with
`transformers==5.22.1 trl==1.17.1 peft==0.21.2 accelerate==1.15.0 datasets==5.1.0 bitsandbytes==0.50.2`.
**Decision: reuse this exact profile** — do not request bigger GPUs. This
caps core-scope models at Qwen2.5-7B-Instruct, with Qwen2.5-14B-Instruct
(4-bit bitsandbytes) as an explicit stretch goal only.

NRP also hosts open-weight LLMs (qwen3, gpt-oss, kimi, glm-5,
deepseek-v4-flash, minimax-m2, gemma) via an OpenAI-compatible API — use this
for fast zero-shot baseline iteration before spinning up GPU training jobs.

## Experimental design (two-layer substrate)

1. **Controlled layer — ARC-AGI-1 + RE-ARC** (vendored in `data/re_arc/`,
   `data/arc_dsl/` per `data/README.md` — `michaelhodel/re-arc` and
   `michaelhodel/arc-dsl`). Verified ground-truth DSL programs + procedural
   generators for all 400 ARC-AGI-1 training tasks. Built in `src/perturb/`:
   - **Depth-ladder variants** (`ladder.py`): truncate RE-ARC's own
     `verify_<id>` program (NOT arc-dsl's `solve_<id>` — found empirically
     that some `solve_<id>` hardcode the original ARC-AGI-1 instance's fixed
     dimensions and silently break on RE-ARC's size-randomized generated
     inputs) at each step, execute against freshly-generated inputs.
   - **Real depth metric, found empirically**: most DSL programs spend most
     steps building non-grid intermediate values (indices sets, objects) and
     only materialize a grid in the final step or two. Raw assignment-line
     count is NOT usable depth — `usable_depth.py` computes the actual
     count of grid-valid truncation checkpoints per task (checked for
     stability across 3 sample inputs), across all 400 tasks: 175/398 have
     usable_depth ≥ 3. `select_tasks.py` selects on this corrected metric.
   - **Context-dependence heuristic** (`depth.py`): flags a task if its
     verifier calls a content-selecting DSL primitive (`argmax`, `objects`,
     `mostcolor`, etc. — see `CONTEXT_DEPENDENT_PRIMITIVES`), as opposed to a
     fixed structural transform. A heuristic, not human annotation — spot-
     checked against manual characterizations of a few tasks (passed).
   - Current selection: **46 tasks**, usable depth 3-13, 32/46
     context-dependent, all correctness-validated against `verify_<id>`'s
     own generator ground truth (`validate_ladder.py`).
   - **Context-shuffle variants**: not yet built as a separate mechanism —
     RE-ARC's own generator randomization already varies which symbol/color
     satisfies any content-dependent selection per instance, so drawing
     fresh generated instances (rather than reusing the original official
     train/test pairs) may already serve this purpose. Revisit before
     assuming a bespoke shuffle generator is still needed.

2. **External validation layer — ARC-AGI-2 public eval set** (vendored in
   `data/arc_agi_2/`, from `arcprize/ARC-AGI-2`, 120 public eval tasks, no
   public ground-truth programs). Manually annotated (see
   `annotations/rubric.md` and `annotations/arc_agi2_eval_annotations.csv`)
   with a composition-depth bucket and context-dependent-rule flag. Tests
   whether trends from the controlled layer replicate on genuinely novel,
   out-of-distribution tasks.

**Models**: Qwen2.5-7B-Instruct (primary). Qwen2.5-14B-Instruct 4-bit
(stretch, drop first under time pressure).

**Pipeline**: baseline zero/few-shot accuracy vs. depth × context-shuffle →
per-task LoRA TTT (adapted from `ekinakyurek/marc`,
"The Surprising Effectiveness of Test-Time Training for Abstract Reasoning")
→ measure TTT's Δaccuracy as a function of depth/context-dependence → light
interpretability pass (attention/logit-lens) on curated context-shuffle
failures.

## Repo layout

```
data/re_arc/        vendored michaelhodel/re-arc (dsl.py, generators.py, verifiers.py)
data/arc_agi_2/      vendored arcprize/ARC-AGI-2 public train+eval json
annotations/         rubric.md + arc_agi2_eval_annotations.csv
src/perturb/         depth-ladder + context-shuffle generators built on re-arc
src/harness/         grid serialization, prompting, scoring (adapted from marc)
src/ttt/             per-task LoRA pipeline (adapted from marc)
src/interp/          attention / logit-lens probes
jobs/                NRP k8s Job + PVC yamls, modeled on agent-failure-rft/jobs/*.yaml
experiments/         yaml configs: model, depth buckets, context-shuffle, TTT on/off
results/             metrics + plots
paper/               COLM latex
```

## Immediate next steps (in priority order)

1. Vendor `michaelhodel/re-arc`, `michaelhodel/arc-dsl`, `arcprize/ARC-AGI-2`
   into `data/` — check each LICENSE before committing.
2. Pull `ekinakyurek/marc` as a reference (check license) for grid
   serialization + per-task LoRA TTT conventions — adapt, don't copy
   wholesale.
3. Build a minimal harness in `src/harness/`, smoke-test zero-shot on 3-5
   ARC-AGI-1 tasks via NRP's hosted Qwen3 endpoint, validate scoring against
   ground truth before building perturbation/TTT machinery on top.
4. Draft `annotations/rubric.md` and start annotating the 120 ARC-AGI-2 eval
   tasks — start this in parallel with infra work, it's the biggest
   single-person-labor bottleneck.
5. Write one NRP k8s Job (same nodeAffinity profile as
   `agent-failure-rft/jobs/grpo-static-eval.yaml`) running a trivial
   single-task LoRA fine-tune end-to-end, to validate the TTT infra path
   before scaling to the full sweep.

## Working style preferences

- Verify against real upstream code/docs before making claims — don't work
  from memory/assumptions about how RE-ARC, ARC-AGI-2, or marc's TTT recipe
  actually work. Clone and inspect first.
- Keep the scope boundary sharp: this is a diagnostic study. If a design
  decision starts drifting toward "let's also try to maximize accuracy,"
  flag it and pull back toward the depth/context-dependence research
  question.
- Validate-before-scale: smoke-test harness and infra on a handful of tasks
  before committing to a full sweep, same pattern `agent-failure-rft` used.
