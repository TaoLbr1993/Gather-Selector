# Gather-Selector (GS) V2

**Recover a single corrupted side of a chemical reaction record.** The input is an anomalous `reactants>>products` string. The system must identify the side to change and return one complete reaction, keeping the other side fixed. GS uses pretrained ReactionT5v2 models and RDKit, with no additional training.

[中文说明](README.zh-CN.md) · [Datasets and provenance](data/README.md) · [Reference counts](results/reference_counts.csv) · [Selection rules](gsv2/core.py)

## What is evaluated?

| Panel | Noisy inputs | Distinct original reactions | GS V2 exact recovery | Candidate coverage |
|---|---:|---:|---:|---:|
| AnomaChem · FREA GR subset | 249 | 246 | 114 / 249 (45.8%) | 130 / 249 (52.2%) |
| FREA-corpus · primary sample | 1,000 | 1,000 | 425 / 1,000 (42.5%) | 500 / 1,000 (50.0%) |
| FREA-corpus · five-way paired sample | 1,000 | 200 | 551 / 1,000 (55.1%) | 649 / 1,000 (64.9%) |

**AnomaChem** contributes the historical development set. We use 249 single-step anomalies from the FREA generated-reaction subset. Experts assessed feasibility of the inputs. The original reactions were recovered by unique matching on the unchanged side. This panel participated in method selection.

**The 2,000 additional FREA-corpus inputs** form two disjoint evaluations. The primary panel samples one perturbation per original, preserving an uneven distribution of error types. The paired panel takes five different perturbations (RA, RR, NC, FT and ET) for each of 200 other originals. Predictions are independent. Group comparisons by original reaction and report the panels separately. Requiring all five perturbations changes which originals qualify. These references were not individually expert-reviewed.

The repository includes **row indexes**, a pinned corpus revision, checksum checks and a reconstruction script. The indexes contain reference pointers and are for dataset preparation only. Prediction receives just `case_id,input`. No raw corpus, model weights, API responses or private environment files are bundled.

## Get started

Python 3.12 and CPU inference were used for the archived experiments. Install into a clean environment from the repository root.

```bash
python -m pip install -e ".[inference]"
python -m gsv2 repair "CCO.O>>CC=O"
```

The example illustrates the API. Its output is a model hypothesis. The first run downloads pinned [forward](https://huggingface.co/sagawa/ReactionT5v2-forward-USPTO_MIT/tree/260cf4aa7e6f55b1a9db1e328f48701cd3fd7cfc) and [retro](https://huggingface.co/sagawa/ReactionT5v2-retrosynthesis-USPTO_50k/tree/7b16838295ddb6174481105bc78bd699181acf1f) snapshots. To use local files, pass `--model-dir /path/to/models` with `forward/` and `retro/` subdirectories containing the original tokenizers, configs and `model.safetensors`. The loader checks weight hashes. Use `--threads` to change the CPU thread count (default 4).

### Reproduce the evaluations

Download the original [FREA-corpus test.csv](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus/resolve/e20326e8804ab6d5c7d42184e2da84051cd6a89e/test.csv) without editing it. This one file reconstructs all three panels, including the 249 historical inputs that occur in the corpus. [Dataset details](data/README.md) include source attribution, counts by perturbation, filtering rules and checksums.

```bash
python scripts/prepare_data.py --test-csv /path/to/test.csv
python -m gsv2 predict --input data/processed/anomachem249.inputs.csv --method all --out outputs/anomachem249.predictions.csv
python -m gsv2 score --predictions outputs/anomachem249.predictions.csv --answers data/processed/anomachem249.answers.csv
```

Repeat the last two commands with `frea1000` and `frea_paired1000` replacing `anomachem249` in all paths. The original FREA run batched both panels together. Small numerical differences in beam search are possible across batches, machines and dependency versions. The commands refuse to overwrite existing files. Use fresh output paths to repeat a run.

For a new dataset, create a CSV with exactly `case_id,input` columns and one unique ID per record. The expected format is a two-sided SMILES reaction without atom mapping, reagent field or wildcards. Default prediction returns `case_id,v2,candidates`. The last column is a JSON list of candidate reactions. `--method all` adds a prediction column for each shared-model baseline. The scorer also accepts `case_id,prediction` from an external system.

## How GS works

```mermaid
flowchart LR
    I["Observed R → P"] --> F["Forward · predict P′ from R"]
    I --> B["Retro · predict R′ from P"]
    F --> G["Validate and deduplicate"]
    B --> G
    B --> K["Retain compatible input components"]
    K --> G
    G --> S["Choose side by bidirectional likelihood"]
    S --> T["Choose within side by RDKit similarity"]
    T --> O["One reaction or ABSTAIN"]
```

1. **Gather.** Decode with beam width 5, keeping only the first raw output in each direction. An invalid first output is discarded without promotion. The retro hypothesis can yield a third candidate by matching replacement components and retaining compatible surplus molecules from the input. [Retention and identity rules](gsv2/chem.py)
2. **Select the side.** For each candidate, compute the forward and reverse mean target-token log probabilities `lf` and `lr` by teacher forcing. Include EOS and exclude padding. The highest `exp((lf + lr) / 2)` determines which side to edit.
3. **Select the reaction.** Within that side, maximize Tanimoto similarity between the original and proposed whole-side Morgan fingerprints (radius 2, 2,048 bits, chirality enabled). Likelihood ties use similarity, then generation order. If a required likelihood is missing for any candidate, fall back to V1 across the pool. Empty pool means `ABSTAIN`.

**Exact recovery** requires the canonical multiset of molecules on each side to match the reference. It ignores order and atom-map IDs, retaining multiplicity, stereochemistry, charge and isotopes. Invalid outputs and abstentions stay in the denominator. **Coverage** only requires that the reference occurs in the candidate pool. It is an upper bound on selection from that pool. For fixed-direction runs, only the requested direction is decoded. Use `--method all` for the shared pool in the table.

## Baselines and reference results

Each entry is the number of complete recoveries. These methods share ReactionT5v2. The first two only use a single direction. The remaining comparisons change the selection rule over the same candidates.

| CLI method | Decision | AnomaChem 249 | FREA primary 1,000 | FREA paired 1,000 |
|---|---|---:|---:|---:|
| `forward` | First forward hypothesis | 71 | 285 | 278 |
| `retro` | First retro hypothesis | 29 | 113 | 342 |
| `v1` | Highest RDKit similarity | 64 | 268 | 333 |
| `roundtrip` | Greedy back-prediction, then similarity | 103 | 417 | 532 |
| `forward_ll` | Forward likelihood | 108 | 415 | 542 |
| `retro_ll` | Reverse likelihood | 51 | 215 | 506 |
| `both_ll` | Bidirectional likelihood | 90 | 351 | **566** |
| `forward_side` | Forward likelihood for side, then RDKit | **117** | **431** | 535 |
| `retro_side` | Reverse likelihood for side, then RDKit | 77 | 305 | 494 |
| **`v2`** | **Bidirectional likelihood for side, then RDKit** | **114** | **425** | **551** |

The V2 selector recovers 157 and 218 more records than V1 on the two FREA panels. The strongest shared-pool rule varies by panel. The fixed-direction and likelihood rules are ablations, not independent replications of the FREA feasibility model.

### Independent balancing baseline

[SynRBL adapter](scripts/synrbl_baseline.py) uses `synrbl==1.0.5` in a separate environment. It receives no GS candidates or scores. Run this command in that environment, then return to the GS environment for scoring.

```bash
python scripts/synrbl_baseline.py --input data/processed/anomachem249.inputs.csv --out synrbl.predictions.csv
python -m gsv2 score --predictions synrbl.predictions.csv --answers data/processed/anomachem249.answers.csv
```

The historical SynRBL balancing run recovered 0/249 originals. This metric evaluates recovery of a specific record. A different balanced alternative can still be chemically plausible. No full 2,000-input SynRBL result is claimed here.

### Verification

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The offline tests require RDKit but no model downloads. They cover reaction identity, component retention, the two-stage selector, fallback and tie handling, input separation, index checks and scoring. [Reference counts](results/reference_counts.csv) come from the frozen experiments. During packaging we replayed cached beams and scores for 2,249 inputs and ran fresh CPU inference on 12 of them, checking all 10 shared-model decisions per input.

## Sources

- [FREA expert benchmark](https://huggingface.co/datasets/FREA-benchmark/FREA-benchmark) and [FREA-corpus](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus) supply the source records. See the [FREA paper](https://arxiv.org/abs/2610.06614) and the [panel construction notes](data/README.md).
- [ReactionT5v2](https://github.com/sagawatatsuya/ReactionT5v2) provides the forward and retrosynthesis checkpoints. [RDKit](https://www.rdkit.org/) supplies the chemical representation and fingerprints.
- [SynRBL](https://pypi.org/project/synrbl/1.0.5/) is an optional third-party baseline. Refer to the upstream projects for their respective terms and citation guidance.
