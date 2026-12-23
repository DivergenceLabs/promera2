---
name: design-campaign
description: Run a budgeted promera2 nanobody design and iterative refinement campaign for one target, with diversity-aware seed selection, equal-share refinement allocation, resumable outputs and GPU-hour accounting. Use for campaign execution or planning; not for folding or a single binder score.
---

# Budgeted design and refinement

Use the release CLI and helpers in `scripts/`. The release YAMLs and implementation
define scientific settings; preserve them and report discrepancies rather than
changing objectives, sampling or filters to improve outcomes.

## 1. Establish the campaign

Before launching, obtain both the GPU-hour budget B and the desired final
number of designs N per target per campaign. Ask the user for whichever is not
already specified; N must be a positive integer and has no implicit default.
Record both alongside the target, GPU model (H100 unless explicitly changed),
backend, desired wall time and a fresh output root. Choose parallelism from the
budget and available hardware, without a fixed GPU cap: G GPUs for T hours spend
G×T GPU-hours. Include the serial smoke stage and scheduler queues in the ETA.
Follow [modal-runner](../modal-runner/SKILL.md) or
[slurm-runner](../slurm-runner/SKILL.md) for launches; the native commands below
also work on an allocated GPU.

Freeze the checkout, weight/framework hashes, target JSON, reference CIFs and
hashes, surface definition, seeds, hardware and overrides before launch. Use
explicit target JSON paths, one target per pool and all 15 packaged frameworks.
Do not modify source records. Predict missing references from exact sequences;
validate full sequence numbering, fixed framework residues/CDR lengths and
normally handed parent geometry.

| Stage | Scientific settings |
|---|---|
| Design | 150-step probs optimization of CDR-ipTM; 50k/54k per-step checkpoint switching; one trunk pass; 50% LM-pair dropout; argmax LM/query/profile; native CDR lengths; no designed cysteine |
| Refinement | 80 steps, four branches, CDR-ipTM; temperature .01 → 1.15 → .01; fork halfway; one-hot initialization scale .8; probability step .1 following temperature |
| Scoring | Configured four critics, four trunk passes, seed 0, no LM dropout or homolog MSAs |
| Campaign mirror filter | Explicit `scoring.mirror_filter.policy=trunk` in design, smoke and every refinement round; all four critics must call normal |
| Artifacts | `scoring.save_structure=false`, `scoring.save_pae=false`; no diffusion or saved structures/PAE matrices |

Do not add epitope conditioning by default. Preserve supplied hotspots unless
an unguided campaign was requested: hotspots condition the model even at zero
epitope weight. Trunk checks require a target CIF and exact parent frameworks;
`target_structure_dir` and `framework_structure_dir` select directories, while
`scoring.mirror_filter.target_structure` and `binder_structure` select CIF files.
Refinement needs `binder.framework` or an explicit parent CIF; a prompt alone
does not identify a parent. The optional `diffusion` policy requires no reference structures and rejects
any mirrored or unresolved sample among five per critic,
without sample-to-trunk agreement. Keep the chosen policy fixed throughout;
policy/reference changes require a fresh run ID and budget reconciliation.
The `diffusion` policy checks backbone phi signs in both the VHH and target
chains without coordinate references. For VHHs, use only the whole-chain >20%
positive-phi rule; target chains retain both the whole-chain and sliding-window rules.

## 2. Spend the design half

Reserve B/2 for design and B/2 for smoke plus refinement. Use
K=max(1,floor(B/64)) refinement rounds; small budgets have one smaller round.
Record deviations. The native CLI has no GPU-hour flag: `sampling.num_designs`
is a count. For a bounded native batch:

```bash
python -m promera2 design scoring.mirror_filter.policy=trunk target_structure_dir=examples/targets input=examples/targets/IL7R.json output=campaign/candidates/design sampling.num_designs=100
```

Backend runners divide the aggregate design budget across workers. Start with
no guessed runtime; after timing complete designs, stop new admissions when
elapsed time plus 1.25 times the slowest observed design no longer fits a
worker's share. Finish admitted work and reconcile any remainder or overrun.
For native batches, measure allocated time and size subsequent batches using
the same reserve rule. Charge loading, failures and rejected candidates too.

Maintain `ledger.jsonl` with stage/round, job/call IDs, start/end times, GPU model
and count, allocated GPU-seconds, complete/rejected/failed counts, output root
and remaining budget. Reconcile scheduler/provider usage with worker clocks;
never count successful candidates alone or reset spend on retry. Resume only
missing work with unchanged inputs/settings and one writer per output.

## 3. Prepare the eligible pool

Keep every stage under `campaign/candidates`. Collect recursively so all eligible
parents and every eligible offspring remain available; lineage never justifies
dropping a candidate. Derive target-only exposed residues (rSASA >= .25) from the
reference CIF named after the target JSON inside the supplied directory:

```bash
python scripts/select_diverse.py prepare campaign/candidates --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv
```

Alternatively pass `--surface-residues surface.json`, a frozen list of
`chain:position` labels in full input numbering. Never substitute all residues
or a predicted footprint for a missing surface. The adapter aligns reference
coordinates to the original construct, excludes unmodeled residues and retains
source geometry at point substitutions.
Optimization/scoring themselves do not need target coordinates, while this
surface policy and the campaign's trunk check do. Scanning also uses
`target_structure_dir`; an input `structure` file takes precedence.

Eligibility requires four complete, non-mirror-rejected critic scores. For each
critic, threshold whole-binder `contacts` at probability >= .7 and intersect
with the surface. Require mean of the six pairwise footprint Jaccards >= .7
and a nonempty consensus present in >=3 critics. Score by arithmetic-mean
CDR-ipTM. Retain the exclusion and surface/provenance reports; do not regenerate
candidates or tune these filters against outcomes.

## 4. Measure refinement cost

Select five eligible seeds and run one four-branch application per seed on one
warm worker. If fewer than five are available, use them all and report the small
cost sample rather than inventing throughput.

```bash
python scripts/select_diverse.py select campaign/pool.csv --k 5 --min-diversity 1 --out campaign/smoke_selected.json
python scripts/plan_refinement_round.py --pool campaign/pool.csv --selected campaign/smoke_selected.json \
  --target-json examples/targets/IL7R.json --target-structure-dir examples/targets --smoke --round 0 --out campaign/smoke-plan
python -m promera2 refine scoring.mirror_filter.policy=trunk target_structure_dir=examples/targets input=campaign/smoke-plan/rehab output=campaign/candidates/smoke
```

Use the selected backend to run the last command/input directory. Measure each
complete application's GPU-seconds, including four branches, critic scores and
mirror checks. Exclude only the first cold application from the steady-state
estimate; charge all smoke/loading time to the refinement half. Read runner
`jobs.jsonl` plus scheduler/provider accounting, or keep equivalent native logs.

## 5. Select and refine for K rounds

Select 128 intermediate refinement parents, independently of the requested
final count N. Rebuild the accumulated pool, then a k=128 epitope-Vendi frontier.

By default, `frontier` first preclusters candidates by CDR sequence in descending
mean four-critic CDR-ipTM order. A candidate joins its nearest retained leader
when their normalized CDR edit distance is <= .4; otherwise it becomes a leader.
The distance aligns each CDR independently, sums the per-CDR Levenshtein
distances, and divides by the sum of the longer length in each CDR pair.
Only leaders enter the frontier,
so retained representatives have pairwise CDR distances > .4. All candidate
files remain intact. CDR-Vendi is reported separately; CDR-max optimization is
disabled by default. The frontier search uses pair-ranked swaps.

This default preclustering applies to both intermediate and final frontiers.
If fewer than 128 leaders exist, record a smaller intermediate k; do not disable
preclustering to fill the panel.

```bash
python scripts/select_diverse.py prepare campaign/candidates --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv
python scripts/select_diverse.py frontier campaign/pool.csv --k 128 --out-prefix campaign/round1/frontier
python scripts/select_diverse.py pick --frontier campaign/round1/frontier_frontier.csv \
  --sets campaign/round1/frontier_sets.json --out campaign/round1
```

Epitope similarity is intersection divided by the smaller footprint, not
Jaccard. `pick` chooses the most diverse feasible rung with mean score >=
max(clustered top-k mean − .05, .85), falling back to top-k if none qualifies.
`--mode top` explicitly selects the high-score tail from the same preclustered
frontier panels; `pick` does not recluster candidates. Direct `select` is for smoke
parents; the main path is prepare → frontier → pick. These are local searches,
not global-optimum proofs. Historical concatenated-CDR calibration does not
validate thresholds for the corrected boundary-aware metric.

Divide the actual remaining refinement budget by rounds remaining, after
charging smoke, failures, loading and prior overruns. The planner floors the
application count to fit the measured cost, allocates equal shares to selected
seeds, then assigns leftovers by score and ID; shares differ by at most one.

```bash
python scripts/plan_refinement_round.py --pool campaign/pool.csv --selected campaign/round1/selected.json \
  --target-json examples/targets/IL7R.json --target-structure-dir examples/targets --cost-rehab MEASURED_SECONDS --budget-hours ROUND_HOURS --round 1 --out campaign/round1/plan
python -m promera2 refine scoring.mirror_filter.policy=trunk target_structure_dir=examples/targets input=campaign/round1/plan/rehab output=campaign/candidates/round1
```

Replace uppercase placeholders with measured values; launch refinement through
the chosen backend. Inputs retain full sequences/prompts, framework identity,
independent deterministic seeds and target references, without old logits NPZs.
Keep inputs immutable and retain `slots.csv` and `plan.json` lineage. If no
application fits, stop and report the remainder. An application is complete
only after all four branches have all critic scores and means, even if rejected.
Resume incomplete work without replacing completed/rejected artifacts.

After each round, reconcile spend, retain all eligible parents/offspring and
rebuild the pool. Pass previous frontier sets via `--warm-start-sets`. Keep the
metric/builder fixed, distribute remaining hours across later rounds and stop
new admissions at the budget boundary.

## 6. Final selection and handover

Rebuild the CDR-preclustered frontier from the entire eligible pool at the user's requested
final count N, then run `pick` with the same scoring/diversity rule. Do not
truncate the 128-parent refinement panel to obtain the final panel. Replace
`FINAL_COUNT` below with N; 128 is the intermediate refinement count, not a
final-count default. If fewer than N eligible CDR leaders exist, report the
shortfall rather than silently changing N, padding the panel or relaxing filters.
Reuse warm-start sets only when they contain N designs; intermediate 128-design
sets do not fit a different final count.

```bash
python scripts/select_diverse.py prepare campaign/candidates --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/final/pool.csv
python scripts/select_diverse.py frontier campaign/final/pool.csv --k FINAL_COUNT --out-prefix campaign/final/frontier
python scripts/select_diverse.py pick --frontier campaign/final/frontier_frontier.csv --sets campaign/final/frontier_sets.json --out campaign/final
```

Keep selected IDs (`selected.json`), the rung/threshold/metrics (`rung.json`), every candidate,
inputs/seeds, surface annotation, ledger, exclusions/provenance, frontier
CSV/sets/builder metadata, slots and lineage plans. Report budget versus actual,
eligible/rejected counts, quality, target/CDR diversity, lineage concentration
and any smaller-k/configuration deviations. Scores are predictions, not evidence
of experimental binding.

Annotate sequence liabilities across the full pool and alongside selected
sequences, especially N-glycosylation sequons and unpaired cysteines. Present
flags to the owner; do not silently remove flagged designs or alter objectives.

## Optional selection metrics

Pose Vendi is an explicit alternative, using whole-binder contact-pair Jaccard
with IMGT numbering, probability >= .7 in >=3 critics. Never substitute CDR-only
contacts. Install the extra, compute features once per sequence and retain the
numbering cache. This final-selection example uses N (`FINAL_COUNT`); use 128
for intermediate refinement-parent selection:

```bash
uv sync --extra pose-selection
python scripts/select_diverse.py --metric pose pose-features campaign/pool.csv \
  --cache campaign/imgt.json --out campaign/pool_pose.csv
python scripts/select_diverse.py --metric pose frontier campaign/pool_pose.csv \
  --k FINAL_COUNT --out-prefix campaign/pose
python scripts/select_diverse.py pick --frontier campaign/pose_frontier.csv \
  --sets campaign/pose_sets.json --out campaign/pose-selection
```

Normalized surface coverage (`--metric coverage`) is also opt-in; preserve
its reference/SASA policy. Metrics are not interchangeable. `score --ids
selected.json` evaluates a specified panel without searching.
