<div align="center">

# Promera-2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face weights](https://img.shields.io/badge/Hugging%20Face-weights-yellow)](https://huggingface.co/bjing-div/promera-2)
[![Built on tinyprot](https://img.shields.io/badge/Built%20on-tinyprot-blue)](https://github.com/bjing2016/tinyprot)

Promera-2 is a biomolecular generative model for structure prediction and design, with a particular focus on VHH (nanobody) design.

Promera-2 was experimentally validated as part of [BenchBench-NanobodyDesign](https://www.benchling.com/benchbench/nanobodydesign), a large-scale SPR benchmark run by [Benchling](https://www.benchling.com) in collaboration with Divergence Labs ([preprint](https://divergencelabs.com/publications/vhh-benchmark.pdf)).

<img src="assets/promera-logo-monochrome.png" alt="Promera-2 logo" width="500">

</div>

---

## Installation

```bash
uv sync
source .venv/bin/activate
python -m tinyprot.init --download
python scripts/download_esmc.py
hf download bjing-div/promera-2 --local-dir weights
export PROMERA2_WEIGHTS="$PWD/weights"
```

For Modal, use `uv sync --extra modal` instead of `uv sync`. For ANARCII-numbered pose selection, use `uv sync --extra pose-selection` (not required in the default pipeline).

## Running inference

Quick-start commands are below. The agent skills document complete workflows: [design-campaign](.agents/skills/design-campaign/SKILL.md), [modal-runner](.agents/skills/modal-runner/SKILL.md) and [slurm-runner](.agents/skills/slurm-runner/SKILL.md).

> [!WARNING]
> Design, refinement, scoring and selection have been tested only for VHHs against single-chain protein targets. Other configurations may require adaptation; correctness is not guaranteed. Co-folding supports general biomolecular complexes.

> [!NOTE]
> Some design/scoring configurations require target and parent-framework structures. Supplied structures are in [`examples/targets/`](examples/targets/) and [`examples/frameworks/`](examples/frameworks/).

## Co-folding

Prepare a directory of tinyprot JSON schemas ([example](examples/fold/lysozyme_nanobody.json)), then (optionally) fetch MSAs before inference:

```bash
python -m tinyprot.mmseqs2 --input examples/fold --url https://api.colabfold.com --msa_dir msas
python -m promera2 fold input=examples/fold output=predictions msa_dir=msas
```

Each seed produces five diffusion samples by default, with CIFs and confidence JSONs containing pTM, ipTM, chain-pair ipTM and ipSAE. Confidence uses the PAE head conditioned on each sampled structure; there is no pLDDT head. `save_full_confidence=true` adds PAE matrices. Override settings from [`cofolding.yaml`](promera2/inference/cofolding.yaml), for example `num_seeds=3 recycling_steps=10`.

> [!NOTE]
> By default, the script will raise errors for protein chains without pre-fetched MSAs. Set `assert_msa=False` to disable this behavior and (optionally) include per-chain `use_msa: true` and `use_msa: false` in the schema JSON for fine-grained control.

## Nanobody design

Design new VHH sequences by optimizing CDR amino-acid probabilities against a target while keeping the parent framework fixed.

```bash
python -m promera2 design input=examples/targets/IL7R.json output=designs sampling.num_designs=10
```

Targets contain protein chains under any IDs except `B`, reserved for the VHH ([example](examples/targets/lysozyme.json)). Design uses no MSA. Each candidate randomly picks one of 15 [frameworks](examples/frameworks/vhh_frameworks.csv).

Outputs are `designs/<target>/sample<i>/design.json`, with sequence, seed, settings, per-model scores and means, plus optional PAE files (`scoring.save_pae=true`) and structures (`scoring.save_structure=true`).

See [`nanobody_design.yaml`](promera2/inference/nanobody_design.yaml) for all design, epitope and scoring options.

### Mirror filtering

We observed that occasionally, high trunk scores can correspond to "mirrored" sequences whose trunk predictions are satisfied only by inverted VHH structures. Mirror filtering is **disabled by default** in design, refinement and scoring (`scoring.mirror_filter.policy=none`), so no reference structures are required. Two algorithms are available as opt-ins:

- **Trunk:** `scoring.mirror_filter.policy=trunk` is a fast, trunk-only heuristic that compares proper/reflected contact-patch fits using both target and framework structures. It needs the folder of target structures: `target_structure_dir=examples/targets` for the supplied targets.

- **Diffusion:** `scoring.mirror_filter.policy=diffusion` checks VHH and target backbone phi angles in five samples per critic, without reference structures. The VHH check uses the whole-chain positive-phi fraction (>20%); target chains additionally use the sliding-window rule. Any mirrored chain in any sample from any critic marks the sequence as mirrored.

Rejected candidates retain scores and requested artifacts; inspect `mirror_filter.rejected` in the output json.

### Epitope conditioning

To condition on specific epitopes, add hotspot labels such as `"hotspots": ["A:35", "A:42"]` ([example](examples/hotspots/lysozyme_hotspots.json)) to the target JSON. Then run design with one of the following modes:

- `epitope.mode=hotspot_restricted`: compute the ipTM objective against hotspots only.
- `epitope.mode=contact_nll epitope.weight=0.5`: retain whole-target ipTM and add a hotspot contact-probability penalty.
- `epitope.mode=contact_ce epitope.weight=0.5`: use ColabDesign's categorical contact penalty, which also favors concentrated distance predictions within the contact bins.

Both contact modes use a 12 Å cutoff and the five best binder partners per hotspot. Residue labels use one-based input numbering.

### Frameworks

By default, design uses the 15 shipped templates in [`vhh_frameworks.csv`](examples/frameworks/vhh_frameworks.csv). Each design seed picks a row at random; its framework residues and CDR lengths stay fixed while CDR identities are optimized. Use `sampling.framework_pool=my_frameworks.csv` for custom templates.

## Refinement

Refinement re-optimizes mutable positions (marked with `#`) of an existing VHH to increase binding confidence. See [refinement input example](examples/refine/IL7R.json) and [`nanobody_refine.yaml`](promera2/inference/nanobody_refine.yaml) for input and configuration details.

```bash
python -m promera2 refine input=examples/refine/IL7R.json output=refined
```

Hotspots work as in design. When enabling mirror filtering, supply `binder.framework` and ensure the framework structure is available.

## Scoring and filtering

Design/refinement already score every output. To score external sequences the same way, run

```bash
python -m promera2 score input=examples/score/IL7R.json output=scores
```

See the [scoring input example](examples/score/IL7R.json) and [`nanobody_score.yaml`](promera2/inference/nanobody_score.yaml) for input and configuration details.

Four critics evaluate the full target without MSAs, with four trunk iterations. Scores include ipTM, CDR-ipTM, ipSAE and CDR-ipSAE, all computed from the **trunk PAE** head. When enabling mirror filtering, supply `binder.framework` and ensure the framework structure is available.

> [!NOTE]
> No diffusion is run, and structures are **not saved by default** (`scoring.save_structure=false`) in design, refinement or scoring. Set `scoring.save_structure=true` to predict one sample per critic and save it as `structure_<checkpoint>.cif` next to the candidate JSON.

## Diversity-aware selection

To select intermediate designs for refinement and final designs for experimental validation, we provide an option to pick optimal panels trading off diversity for in-silico design quality.

**1. Prepare an eligible pool.** Collect completed candidates for one target, calculate its exposed surface from the supplied CIF, and retain designs whose four critics agree on the epitope.

```bash
python scripts/select_diverse.py prepare campaign/candidates \
  --target examples/targets/IL7R.json --target-structure-dir examples/targets --out campaign/pool.csv
```

**2. Precluster by CDR sequence and build the score/diversity frontier.** Search for alternative 128-design panels across epitope Vendi diversity requirements. Each panel maximizes predicted quality subject to its diversity requirement.

```bash
python scripts/select_diverse.py frontier campaign/pool.csv --k 128 --out-prefix campaign/final
```

This writes `final_frontier.csv` (panel quality/diversity), `final_sets.json` (IDs for each panel) and `final_builder.json` (search settings).

**3. Pick the campaign panel automatically.** Choose the most diverse feasible frontier panel whose **mean** CDR-ipTM is at least `max(clustered top-128 mean − 0.05, 0.85)`. If no panel meets that floor, fall back to the highest-scoring panel.

```bash
python scripts/select_diverse.py pick --frontier campaign/final_frontier.csv \
  --sets campaign/final_sets.json --out campaign/selection
```
**Diversity metrics.** The commands above use **epitope Vendi** by default. Optional **pose Vendi** (`--metric pose`) also considers which IMGT-numbered VHH positions contact each target residue.

## Full design campaign


A campaign alternates broad generation with focused refinement, keeping earlier candidates available throughout. The campaign skill explicitly enables `scoring.mirror_filter.policy=trunk` for design and every refinement stage, including smoke, while keeping `scoring.save_structure=false`. This requires target and parent-framework CIFs; standalone pipeline defaults remain unchanged.

1. **Generate candidates.** Spend half the GPU-hour budget on independent designs. Every candidate is immediately scored by all four critics, with mirror checks if enabled.
2. **Build the pool.** Apply the surface-contact agreement filter above, then balance score and diversity when choosing refinement parents.
3. **Measure refinement cost.** Run five parents on one warm GPU, producing four branches each. Exclude only the first cold application from the throughput estimate; charge all actual time.
4. **Refine in rounds.** Split the remaining budget across rounds, allocate applications equally among selected parents, and add eligible offspring to the pool. Re-select from parents and offspring after every round.
5. **Select the final panel.** Rebuild the score/diversity frontier, choose the experimental panel and report sequences, lineage, scores, diversity and actual GPU-hours. Annotate sequence liabilities before ordering.

The [design-campaign skill](.agents/skills/design-campaign/SKILL.md) gives the exact selection, planning and accounting protocol. Follow [modal-runner](.agents/skills/modal-runner/SKILL.md) or [slurm-runner](.agents/skills/slurm-runner/SKILL.md) for backend setup, budgeted execution and recovery.

## License

Code/weights: [MIT](LICENSE). Derived model code retains its licenses; see [NOTICE](NOTICE) for Boltz, alphafold3-pytorch, ESM and PyTorch3D. Dependencies have separate terms, including NVIDIA cuEquivariance and ESM-C 6B.
