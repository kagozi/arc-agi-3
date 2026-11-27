# Experiments

- `baseline_sweep.py` -- zero-shot baseline (no TTT) via the NRP-hosted
  endpoint, over the annotated ARC-AGI-2 eval tasks
  (`annotations/arc_agi2_eval_annotations.csv`). No GPU job needed.
  Results: `results/baseline_sweep_<date>.json`.

## Not yet built (see CLAUDE.md / the project plan for the full design)

- A controlled-layer sweep driver that runs baseline + per-task LoRA TTT
  (`src/ttt/train_single_task.py`) across the depth-ladder instances
  produced by `src/perturb/ladder.py` for the 47 selected RE-ARC tasks
  (`src/perturb/selected_tasks.json`) -- this needs an NRP k8s job (not
  the hosted endpoint, since TTT needs real gradient updates on a locally
  loaded model), and memory-safe generation-budget tuning per grid size
  (the single-task smoke test only validated this on the smallest eval
  task -- see `jobs/README.md`'s open caveats before trusting a larger run).
- A TTT sweep across the (currently 18/120) annotated ARC-AGI-2 eval tasks,
  same memory-tuning caveat.
- Depth/context-dependence vs. accuracy analysis + plotting, once both
  sweeps above have real output to analyze.
