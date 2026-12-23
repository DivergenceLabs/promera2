---
name: modal-runner
description: Run release promera2 design and refinement on Modal using persistent assets, CPU preflight, budgeted warm GPU workers and resumable four-critic outputs. Use for Modal execution or the Modal backend of a budgeted design-and-refine campaign.
---

# promera2 on Modal

Use [design-campaign](../design-campaign/SKILL.md) for scientific settings,
budget allocation and selection. `scripts/modal_inference.py` launches native
tasks through the shared executor `scripts/modal_runtime.py`.

## 1. Stage assets and check the image

Run from a frozen checkout with module-based launches. The image packages the
locked release and explicitly includes `scripts`; weights and caches live in
one v2 Volume (`promera2`, overridden by `PROMERA2_MODAL_VOLUME`).

| Directory | Contents |
|---|---|
| `/data/weights` | Released `generation/` and `heroes/` safetensors directories |
| `/data/tinyprot-cache` | Prewarmed TinyProt taxonomy/CCD/MSA cache |
| `/data/esmc/esmc_6b` | Complete ESM-C model snapshot |
| `/data/bundles` | Content-addressed custom reference files |
| `/data/runs/<run-id>/<shard>` | Candidate outputs, config, clocks, jobs and summary |

Install the Modal extra, configure credentials if needed without printing tokens,
and stage immutable assets before requesting GPUs:

```bash
uv sync --extra modal
source .venv/bin/activate
modal setup
python -m tinyprot.init --download
hf download bjing-div/promera-2 --local-dir weights
modal volume create promera2 --version=2
modal volume put promera2 weights /weights
modal volume put promera2 "$HOME/.cache/tinyprot" /tinyprot-cache
python scripts/download_esmc.py --modal
modal run -m scripts.modal_inference --mode check
```

The ESM-C script downloads, validates and uploads the full pinned snapshot;
record its revision and keep `HF_HUB_OFFLINE=1`. Do not download models per
worker. Use `--volume-name NAME` or
`PROMERA2_MODAL_VOLUME` consistently for custom storage. TinyProt taxonomy/CCD
must exist even for CPU imports. Inspect the CPU check's imports, weight hashes
and source digest. It does not validate target inputs; run/budget launches also
check assets and enabled mirror references before GPU admission.

Set `PROMERA2_MODAL_GPU=H100!` for strict H100, or explicitly record H200 use.
`PROMERA2_MODAL_APP` and JSON `PROMERA2_MODAL_TAGS` identify ownership/billing.
Choose worker count from budget and desired elapsed time, without a fixed
container cap. Functions time out after 24 hours; keep worker shares below that
or reconcile a timed-out attempt before resuming.

## 2. Validate inputs and references

Use explicit target JSON files. Parent templates ship with the image; target
CIFs resolve by input stem inside `target_structure_dir`. Input `structure`
files and individual reference overrides are bundled by content hash, as are
configured target/framework directories. `framework_structure_dir` selects
custom parents; `--parent-framework parent.cif` selects one parent, and
`--framework-structures-json file.json` supplies a name-to-CIF map. For target
references use `--overrides-json '{"target_structure_dir":"examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'`.
Explicit file paths take precedence over directory lookup; no global asset
root is consulted.

Standalone tasks default to mirror policy `none`, with structures and PAEs
unsaved. Campaign commands below explicitly set `trunk` for design, smoke and
every refinement round, requiring target CIFs and exact parents. Other scientific
settings remain the release defaults. CPU surface-pool preparation also needs a
target CIF or a frozen surface list. Private inputs must not use public ColabFold.

## 3. Launch budgeted design

For a B=128 H100-hour campaign on one target, split the 64 design hours across
eight one-GPU workers. Use a fresh run ID for every stage:

```bash
modal run --detach -m scripts.modal_inference --mode budget --command design \
  --input-dir examples/targets/IL7R.json --run-id IL7R-design --containers 8 \
  --gpu-hours-per-target 64 --ledger-dir campaign --overrides-json '{"target_structure_dir":"examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

`--gpu-hours-per-target` is aggregate, so each worker gets B/(2G) hours. No
initial runtime guess is needed: measure complete designs and stop admission
when elapsed + 1.25×slowest observed design exceeds the worker's share. Always
finish admitted work; report unused time or overrun rather than promise a strict
spending ceiling. Loading, failures and rejected candidates count toward spend.

Keep `campaign/modal_IL7R-design.json`, including immutable inputs/settings,
source and asset hashes, worker split and call IDs. Verify each call finishes
successfully before downloading and preparing the pool:

```bash
modal volume get promera2 /runs/IL7R-design campaign/candidates/IL7R-design
python scripts/select_diverse.py prepare campaign/candidates --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv
```

Volume downloads may include another run-name directory. Find worker clocks,
summaries and candidates recursively, and verify the expected shard count.
Keep all downloaded stages under the common candidate tree; never omit parents.

## 4. Measure refinement cost

Select five eligible seeds and plan one four-branch application each. Launch
all five on one warm container to measure steady-state cost:

```bash
python scripts/select_diverse.py select campaign/pool.csv --k 5 \
  --min-diversity 1 --out campaign/smoke_selected.json
python scripts/plan_refinement_round.py --pool campaign/pool.csv \
  --selected campaign/smoke_selected.json --target-json examples/targets/IL7R.json --target-structure-dir examples/targets \
  --smoke --round 0 --out campaign/smoke-plan
modal run --detach -m scripts.modal_inference --command refine \
  --input-dir campaign/smoke-plan/rehab --run-id IL7R-smoke --containers 1 --ledger-dir campaign --overrides-json '{"target_structure_dir":"examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

After completion, download the journals and outputs:

```bash
modal volume get promera2 /runs/IL7R-smoke campaign/candidates/IL7R-smoke
```

Read application `wall_seconds` from `jobs.jsonl`, excluding only the first cold
application from the cost estimate. Charge all smoke/loading usage to the
refinement half, reconciled with provider billing.

## 5. Run planned refinement rounds

Follow design-campaign's prepare → frontier → pick → equal-share planning
sequence, using actual remaining hours divided by rounds remaining. Reserve
per-worker startup/teardown from provider-versus-clock measurements of a
comparable parallel stage; a single warm smoke container can underestimate
cold-pool overhead. Launch planned inputs in disjoint shards; each worker keeps
models warm and completes all four branches and critics before moving on:

```bash
modal run --detach -m scripts.modal_inference --command refine \
  --input-dir campaign/round1/plan/rehab --run-id IL7R-r1 --containers 8 --ledger-dir campaign --overrides-json '{"target_structure_dir":"examples/targets","scoring":{"mirror_filter":{"policy":"trunk"}}}'
```

When every call finishes, download the round and rebuild the accumulated pool:

```bash
modal volume get promera2 /runs/IL7R-r1 campaign/candidates/IL7R-r1
python scripts/select_diverse.py prepare campaign/candidates --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv
```

Reconcile usage before allocating another round. Retain every eligible parent
and offspring; reduce k explicitly if too few CDR leaders exist. Return to
[design-campaign](../design-campaign/SKILL.md#5-select-and-refine-for-k-rounds)
for its default CDR preclustering policy on intermediate and final frontiers,
final selection at the user-requested count N, and handover artifacts.

## 6. Account, resume and clean up

Reconcile each stage's App IDs against provider H100 usage as well as worker
clocks; native `spent_seconds` can omit container startup/teardown. The public
billing report includes resource-level charges:

```bash
modal billing report --for today --resolution h --show-resources --json
modal billing rates --json
```

Filter to the campaign's App IDs and record the H100 rate used to express
resource charges in GPU-hours. Keep `clock.json`/backup, `jobs.jsonl`,
`summary.json`, `device.json`, `task_config.json` and `launch.json` per shard.
Summaries separate application time, other worker time, remaining budget and
overrun. Rejected-but-complete candidates still count as completed work.

There are no automatic retries. Confirm a failed call stopped, then relaunch
the same command/run ID with unchanged source, weights, inputs, settings and
worker count. Outputs resume after each critic; damaged artifacts are preserved
under `quarantine/`. Reload a Volume only before opening files, never with live
TinyProt LMDB handles or between native writes.

Abrupt death can leave an in-flight clock and worker lock. Reconcile unrecorded
billed seconds since `checkpoint_at` using `--reconcile-json` (shard-to-seconds
mapping); never reset missing/corrupt clocks or charge an attempt twice. Only
after confirming the old task stopped, release a stale lock with `--mode unlock
--run-id ID --shard SHARD --confirm-stopped`. Do not unlock active workers.
Source/config/reference changes require a fresh stage ID with spend preserved.

Detached apps survive disconnection. Track calls, stop stale crashing apps, and
clean up only resources authorized for this campaign. Download and verify
artifacts before removing outputs or volumes.
