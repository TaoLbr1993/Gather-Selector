# GS evaluation datasets

The three indexes fix the exact examples and order for the historical study and the two FREA-corpus panels. They contain IDs and source row numbers only. The same pinned CSV can reconstruct all three panels because every selected AnomaChem input also occurs verbatim in FREA-corpus.

| Panel | Inputs | Distinct parent reactions | Intended use |
|---|---:|---:|---|
| [anomachem249](anomachem249.index.csv) | 249 | 246 | Historical expert-labeled anomalies. Used during method development. |
| [frea1000](frea1000.index.csv) | 1,000 | 1,000 | Primary evaluation. One perturbation per parent, with no quota by type. |
| [frea_paired1000](frea_paired1000.index.csv) | 1,000 | 200 | Paired analysis. Each parent contributes one input of each of the five types. |

The two FREA-corpus panels contain 2,000 inputs from 1,200 distinct parents. None of their parents appear in the historical panel. Report the two panels separately. Requiring all five types selects a different population of parents. Group paired analyses and uncertainty estimates by parent.

## Rebuild locally

1. Download the original [FREA-corpus test.csv](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus/resolve/e20326e8804ab6d5c7d42184e2da84051cd6a89e/test.csv) at revision `e20326e8804ab6d5c7d42184e2da84051cd6a89e`. Use the original bytes, without re-saving in a spreadsheet. The file is 160,770,953 bytes. SHA-256 is `0f9b6a74ba5ed5fcdc35212227ead8291d02f975383aba9f8065d9ebcd15fcb4`.
2. From the repository root, run the following command using only the Python standard library. Point `--test-csv` at the downloaded file. Choose a fresh output directory for another run.

```bash
python scripts/prepare_data.py --test-csv /path/to/test.csv --out data/processed
```

The script verifies the source and index digests, panel counts, parent disjointness, changed sides and five-way grouping. It preserves the original reaction strings and case IDs. Each panel yields two CSVs.

- `<panel>.inputs.csv` has `case_id,input`. Give only these columns to the repair system. Each input is an independent single-step reaction, with one side affected and the side unknown to the model.
- `<panel>.answers.csv` has `case_id,reference,noise,side,parent_line`. Keep it and the index files separate from prediction. Freeze predictions before scoring. Join by `case_id`, never by row position.

The indexes use one-based CSV record numbers, including the header at 1. `input_line` identifies the generated row and `parent_line` the reconstructed reference row in the same source file. `rxn_id` identifies the historical AnomaChem row when applicable. The historical IDs contain intentional gaps.

## How the panels were constructed

**References.** The public corpus supplies reactants, product, method and feasibility labels without explicit links from generated reactions to parents. For each eligible perturbation, match the unchanged side to positive records in the test split and require a unique matching original. Compare component multisets on that side, retaining multiplicity. A successful recovery reproduces that specific original. Missing the original alone does not establish that a predicted alternative is chemically infeasible.

**AnomaChem.** The local AnomaChem collection combines 751 [FREA expert records](https://huggingface.co/datasets/FREA-benchmark/FREA-benchmark) and 1,000 URSA records. This panel uses only the FREA generated-reaction (GR) subset. Of 289 GR records, experts judged 256 infeasible. A unique positive match existed for 251. Excluding two cases marked as requiring separate steps left 249 single-step inputs. Expert labels describe input feasibility. The references come from the matching procedure above. URSA is outside this evaluation.

**FREA-corpus.** For the expansion study we excluded expert-related parents, inputs whose other side could also match a positive, prior development samples, overlength records and known reference conflicts. For the primary panel we selected one eligible perturbation per parent and used a deterministic hash ordering to sample 1,000 of 75,855 parents. For the paired panel we selected one record per method per eligible parent and chose 200 other parents with all five methods. These are existing corpus perturbations. They were not individually expert-adjudicated. The committed indexes reproduce the selections without rerunning the large-pool filtering or sampling.

| Method | Changed side | Perturbation | Historical | Primary | Paired |
|---|---|---|---:|---:|---:|
| RA | Reactants | Add an atom near the reaction center | 50 | 191 | 200 |
| RR | Reactants | Replace the reactant set | 53 | 272 | 200 |
| NC | Reactants | Change the disconnection center | 53 | 138 | 200 |
| FT | Products | Modify the product with a forward template | 38 | 118 | 200 |
| ET | Products | Modify the product with an elementary template | 55 | 279 | 200 |
| FT;ET | Products | Two labels for one record | 0 | 2 | 0 |

For source terms and attribution, see the [FREA-corpus release](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus/tree/e20326e8804ab6d5c7d42184e2da84051cd6a89e) and [FREA paper](https://arxiv.org/abs/2610.06614).
