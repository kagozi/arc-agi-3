# Vendored data

Upstream clones are gitignored (not our code, large, have their own
licenses/history). Re-vendor with:

```bash
git clone --depth 1 https://github.com/michaelhodel/re-arc.git data/re_arc/_upstream
git clone --depth 1 https://github.com/michaelhodel/arc-dsl.git data/arc_dsl/_upstream
git clone --depth 1 https://github.com/arcprize/ARC-AGI-2.git data/arc_agi_2/_upstream
```

## What's in each

- **`re_arc/_upstream`** (MIT, Michael Hodel, 2024) — `dsl.py`, `generators.py`,
  `verifiers.py` for all 400 ARC-AGI-1 training tasks, plus `re_arc.zip`
  (1000 pre-generated verified examples per task + two difficulty metrics).
  This is the controlled layer's substrate: known ground-truth programs let us
  build depth-ladder and context-shuffle perturbations with guaranteed-valid
  targets.
- **`arc_dsl/_upstream`** (MIT, Michael Hodel, 2023) — the DSL primitives
  (`dsl.py`) and reference `solvers.py` that `re_arc` is built on. `re_arc`
  vendors its own copy of `dsl.py`; keep this separate clone around for the
  `solvers.py` reference (hand-written solver programs, one per task, used to
  read off primitive-chain depth) and `arc_dsl_writeup.pdf`.
- **`arc_agi_2/_upstream`** (Apache 2.0, ARC Prize Foundation) —
  `data/training/` (1000 tasks) and `data/evaluation/` (120 tasks), confirmed
  task counts match the public ARC-AGI-2 release. This is the external-
  validation layer — no public ground-truth programs, hence the manual
  annotation in `annotations/`.

## License note

All three upstreams are permissive (MIT / Apache 2.0) and safe to vendor and
build on for a research paper. Keep each upstream's `LICENSE` file alongside
any code excerpted into `src/` if we ever copy rather than just import.
