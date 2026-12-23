---
name: slurm-runner
description: Run promera2 on a Slurm GPU cluster, using either native multi-GPU srun inference or resumable one-GPU campaign array shards with budget accounting. Use for Slurm execution, resource sizing or interrupted campaign recovery.
---

# promera2 on Slurm

Use [design-campaign](../design-campaign/SKILL.md) for scientific settings,
budget allocation, selection and refinement planning. This skill launches those
tasks on shared cluster storage with `scripts/run_shard.py` or the native CLI.

## 1. Prepare the shared environment

Inspect the site's partition, account, QoS, GPU availability and wall-time limits.
Use a frozen checkout visible to all nodes and an absolute environment/Python path.
Login nodes do CPU preparation/selection; inference requires an allocated GPU.
Use the site's actual shared paths in place of `/shared/model-assets`:

```bash
export PYTHONDONTWRITEBYTECODE=1
uv sync --frozen
source .venv/bin/activate
export TINYPROT_CACHE=/shared/model-assets/tinyprot-cache
python -m tinyprot.init --download
hf download bjing-div/promera-2 --local-dir /shared/model-assets/weights
export PROMERA2_WEIGHTS=/shared/model-assets/weights
python scripts/download_esmc.py --output /shared/model-assets/esmc_6b
export PROMERA2_ESMC_MODEL=/shared/model-assets/esmc_6b
export HF_HUB_OFFLINE=1
```

Export these variables in jobs. Disable bytecode writes before launching Python to avoid
concurrent `__pycache__` writes on shared storage. Prewarm ESM-C once, record its pinned revision, and initialize
TinyProt taxonomy/CCD before imports; never download models per worker. Record
source, asset/reference hashes, GPU model, CUDA and PyTorch versions. Inputs,
references and outputs must be shared paths, not node-local `/tmp`.

Use explicit JSON files. Design/refinement/scoring use query-only MSA features;
folding requires real MSAs unless explicitly disabled. Private inputs must not
use the public ColabFold service. Default mirror policy is `none`, with structures
and PAEs unsaved. Campaign launches below explicitly enable `trunk`; provide
target CIFs and exact parents as described in design-campaign. Reference-directory
overrides alone do not enable filtering, and must be absolute in submitted plans.
Keep explicit replay seeds out of open-ended budgeted design inputs; native
seed lists override sample counts with one application per listed seed.

## 2. Plan budgeted design

The planner divides aggregate per-target design hours across one-GPU workers,
writes immutable `plan/jobNNNN.json` files and prints the array range. This
example uses eight workers for 64 design H100-hours, half of a 128-hour campaign;
choose worker count from the user's wall-time target, allocation and budget,
without a fixed GPU cap.

```bash
python scripts/run_shard.py plan --command design --input-dir examples/targets/IL7R.json \
  --output campaign/candidates/slurm-design --weights "$PROMERA2_WEIGHTS" --workers 8 \
  --budget-hours-per-target 64 --overrides-json '{"target_structure_dir":"/shared/checkout/examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

Each worker measures complete designs, starts with no guessed cost, and stops
admission when elapsed + 1.25×slowest observed design exceeds its share. Admitted
work finishes; report actual usage and any remainder/overrun. Model loading,
failures and rejected candidates count toward spend.

## 3. Submit the array

Use the planner's exact array range and matching job paths. Each element gets
one GPU, initially four CPU cores and 64 GB host memory; increase memory only
from measured need. Adapt partition/account/time and shared paths to the site:

```bash
#!/bin/bash
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# Add the site's partition/account/time directives above.
export PYTHONDONTWRITEBYTECODE=1
cd /shared/checkout
job=$(printf 'campaign/candidates/slurm-design/plan/job%04d.json' "$SLURM_ARRAY_TASK_ID")
srun --ntasks=1 --gpus-per-task=1 /shared/checkout/.venv/bin/python scripts/run_shard.py run --job "$job"
```

Keep source, inputs, references, weights, worker count and outputs fixed after
submission. Never submit duplicate writers. Native models stay warm within a
shard; all four branches and critic scores must finish for a refinement
application to count complete. Surface/selection work uses no GPU allocation.

## 4. Run smoke and refinement

Prepare the accumulated `campaign/candidates` pool and five-input smoke plan
using design-campaign. Plan the smoke as one warm worker:

```bash
python scripts/run_shard.py plan --command refine --input-dir campaign/smoke-plan/rehab \
  --output campaign/candidates/slurm-smoke --weights "$PROMERA2_WEIGHTS" --workers 1 \
  --overrides-json '{"target_structure_dir":"/shared/checkout/examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

Submit its printed array range with the corresponding plan path. Measure full
application costs in `jobs.jsonl`; exclude the first cold application only from
the cost estimate, while charging all allocated time. After frontier/pick and
budgeted equal-share planning, distribute that round's inputs across workers:

```bash
python scripts/run_shard.py plan --command refine --input-dir campaign/round1/plan/rehab \
  --output campaign/candidates/slurm-r1 --weights "$PROMERA2_WEIGHTS" --workers 8 \
  --overrides-json '{"target_structure_dir":"/shared/checkout/examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

Submit the new plan's range and paths. Keep every stage under the accumulated
candidate root; pool collection recurses into each worker's `candidates/`.
Return to [design-campaign](../design-campaign/SKILL.md#5-select-and-refine-for-k-rounds)
for pool growth, subsequent rounds and its default CDR preclustering policy on
intermediate and final frontiers, with final selection at the user-requested N.

## 5. Account for usage and recover failures

Use `squeue` for live jobs and `sacct -X -j JOBID --format=JobID,State,Elapsed,AllocTRES`
for terminal allocated GPU time. If accounting is unavailable, capture
`scontrol show job -o JOBID` records before the scheduler expires them. Sum
array elements and reconcile with `clock.json`/backup, `jobs.jsonl`, config,
`device.json` and `summary.json`. Report queue delay separately from allocated
runtime; charge loading, failures, rejections and allocation overhead.

Resubmit only failed/incomplete indices with the same manifests. Filesystem
locks prevent duplicate writers; completed work is reused and corrupt artifacts
are retained under `quarantine/` before repair. If the filesystem lacks flock,
enforce a single writer through the scheduler rather than bypassing live locks.
Python failures charge measured time; abrupt death can leave `in_flight=true`.
Confirm the old task stopped, determine unrecorded allocated seconds since
`checkpoint_at`, then resume with `run --job ... --reconcile-seconds SECONDS`.
Do not double-charge an attempt, reset its clock or hide spend in a new run.

Cancel only the user's authorized campaign jobs. Preserve outputs/provenance;
reference or scientific-setting changes require a new plan and reconciliation.
Continue authorized rounds without asking again, and stop new admissions at
the campaign budget boundary.

## Fixed-size native tasks

For fixed counts, use the native CLI with one Slurm task per GPU. Within an
allocated four-GPU job:

```bash
srun --ntasks-per-node=4 python -m promera2 design scoring.mirror_filter.policy=trunk target_structure_dir=examples/targets input=examples/targets/IL7R.json output=campaign/candidates/design sampling.num_designs=100
```

Omitting `srun` with multi-GPU Slurm variables can hang. Let native inference
partition the inputs; do not combine it with competing arrays into the same
output. Native CLI counts are not GPU-hour limits.
