# Test-time training on RE-ARC

This repository studies whether per-task test-time training (TTT) helps a language model solve ARC grid puzzles at different levels of composition. It uses RE-ARC generators and executable verifiers to build shallow and deep variants within the same task family. The evaluation compares a frozen model with a fresh LoRA adapter trained on each task’s demonstrations, using the same candidate selector in both conditions.

In the controlled sweep with 4-bit Qwen2.5-7B-Instruct and Product-of-Experts (PoE) scoring, accuracy rose from **10/80 (12.5%) to 18/80 (22.5%)** among completed runs. The observed gain was smaller at deeper checkpoints, a preliminary result. Transfer to ARC-AGI-2 is a separate evaluation.

## Run the controlled sweep

Install the dependencies with `python -m pip install -r requirements.txt` and clone RE-ARC using the instructions in [data/README.md](data/README.md). Run the 4-bit sweep from the repository root on a CUDA GPU:

```bash
python -m src.ttt.controlled_layer_sweep_nrp \
  --selected_tasks src/perturb/selected_tasks.json \
  --output_dir results/controlled-layer-local \
  --use_4bit --selection poe
```

The runner writes per-task baseline and adapted scores to `results.json` in the output directory. See [jobs/](jobs/) for Kubernetes manifests and [jobs/README.md](jobs/README.md) for NRP setup.

- [`src/perturb/`](src/perturb/) builds and validates verifier checkpoints.
- [`src/ttt/`](src/ttt/) runs adaptation, priming, and candidate selection.
- [`src/harness/`](src/harness/) serializes grids, builds prompts, and scores predictions.

To check augmentation and scoring locally, install `pytest` and run:

```bash
python -m pytest -q src/ttt/test_augment.py src/harness/test_serialize_score.py
```
