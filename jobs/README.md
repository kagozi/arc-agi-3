# Running the TTT smoke test on NRP

1. Create the PVCs (once):
   ```bash
   kubectl apply -f jobs/arc-agi2-pvc.yaml
   ```

2. Upload code + the one task file onto `arc-agi2-code-pvc`, via a
   throwaway pod (same pattern as `agent-failure-rft/grpo-pvc.yaml`'s
   comment -- PVCs aren't directly writable from your laptop, so you copy
   through a pod that mounts it):
   ```bash
   kubectl run -n gnimpieba-dts-lab pvc-loader --image=busybox --restart=Never \
     --overrides='{"spec":{"containers":[{"name":"pvc-loader","image":"busybox","command":["sleep","3600"],"volumeMounts":[{"name":"code","mountPath":"/code"}]}],"volumes":[{"name":"code","persistentVolumeClaim":{"claimName":"arc-agi2-code-pvc"}}]}}'
   kubectl wait -n gnimpieba-dts-lab --for=condition=Ready pod/pvc-loader --timeout=60s

   kubectl cp -n gnimpieba-dts-lab src pvc-loader:/code/src
   kubectl cp -n gnimpieba-dts-lab requirements.txt pvc-loader:/code/requirements.txt
   kubectl cp -n gnimpieba-dts-lab data/arc_agi_2/_upstream/data/evaluation \
     pvc-loader:/code/data/arc_agi_2/evaluation

   kubectl delete -n gnimpieba-dts-lab pod pvc-loader
   ```

3. Submit the smoke-test job:
   ```bash
   kubectl apply -f jobs/ttt-single-task-smoke.yaml
   kubectl get -n gnimpieba-dts-lab jobs arc-agi2-ttt-single-task-smoke --watch
   ```

4. Check results once it completes:
   ```bash
   kubectl run -n gnimpieba-dts-lab results-reader --image=busybox --restart=Never \
     --overrides='{"spec":{"containers":[{"name":"results-reader","image":"busybox","command":["sleep","600"],"volumeMounts":[{"name":"results","mountPath":"/results"}]}],"volumes":[{"name":"results","persistentVolumeClaim":{"claimName":"arc-agi2-results-pvc"}}]}}'
   kubectl cp -n gnimpieba-dts-lab results-reader:/results/ttt-smoke ./results/ttt-smoke
   kubectl delete -n gnimpieba-dts-lab pod results-reader
   cat results/ttt-smoke/0934a4d8/result.json
   ```

## Status

`train_single_task.py` has been syntax-checked (`py_compile`) and its
pure-Python augmentation logic (`src/ttt/augment.py`) is unit-tested, but
the full training loop has **not** been run end-to-end -- this laptop has
no CUDA/torch. The actual validation is step 3 above, on NRP. Don't trust
the training script works until that job has actually completed
successfully once.

Known things to watch for on the first real run:
- LoRA rank 128 / 4-bit quant on a 7B model should comfortably fit the
  >20GB GPU profile, but hasn't been measured -- if it OOMs, drop
  `lora_rank` or batch to gradient accumulation of 1 example at a time
  (current script already does this, no batching yet).
- `--use_4bit` is on by default in the smoke-test job; drop it for the real
  sweep once we confirm whether 4-bit quantization measurably hurts TTT
  effectiveness (a real confound worth checking before trusting any
  depth/context result that used it).
