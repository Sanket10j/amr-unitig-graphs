# Antimicrobial resistance prediction with unitig graphs

Sanket M. Chaudhary, Priyal Visavadiya, Srimanta Mandal and Dhaval Patel  
Dhirubhai Ambani University and Gujarat Biotechnology University

This study examines how the choice of graph changes predictions of ciprofloxacin resistance in *Escherichia coli* and *Salmonella*. It also asks whether repeated runs that agree on a genome’s classification assign importance to the same features.

The repository reproduces the **aggregate analysis** of eight completed experiments. It contains the reported results, consistency checks, plotting code and study documentation. It does not include model training, sequence analysis, trained weights or individual genome records.

## Study design

A unitig represents a contiguous DNA segment in a compacted de Bruijn graph. A binary profile records which unitigs occur in each genome. The study used the same type of profile in three ways.

1. **XGBoost** classified each genome from its own profile. SHAP contributions described which features influenced a score.
2. **Genome GCNs** treated genomes as nodes. Two models used the same 78 features and the same split, changing how neighbours were defined. One used Jaccard similarity and the other used distances along a Mash-derived tree.
3. **Shared unitig GraphSAGE** treated unitigs as nodes. Each genome supplied a different presence pattern on a fixed graph. The model combined information from neighbouring unitigs and pooled it into one prediction per genome.

[Shared graph workflow](docs/shared-graph.png) · [Methods and evaluation](docs/methods.md) · [Bibliography](docs/references.bib)

## Main results

| Organism | Model | Evaluation set | Correct | Accuracy | AUROC |
|---|---|---|---:|---:|---:|
| *E. coli* | XGBoost | Test | 38/40 | 95.00% | 0.9725 |
| *E. coli* | GCN, Jaccard | Test | 34/40 | 85.00% | 0.9600 |
| *E. coli* | GCN, Mash tree | Test | 32/40 | 80.00% | 0.8975 |
| *E. coli* | GraphSAGE | Test | 34/40 | 85.00% | 0.9275 |
| *Salmonella* | GraphSAGE | Test | 370/385 | 96.10% | 0.9878 |
| *Salmonella* | XGBoost | Validation | 373/385 | 96.88% | 0.9865 |

The two *E. coli* GCNs disagreed on six genomes. Jaccard classified four of those correctly and the Mash tree classified two correctly. This small difference leaves the relative performance of the two graph definitions uncertain.

The two *Salmonella* scores come from different records. The XGBoost archive contains validation predictions only. Although the denominators match, these scores cannot establish which model performed better on the test set.

### Do stable predictions imply stable explanations?

Across three GraphSAGE starts, the *Salmonella* models made the same decisions on all 385 test records, including 15 common errors. Only 20 features occurred in all three top-100 validation rankings. For *E. coli*, the models agreed on 10 of 40 test decisions and shared no features across all three lists.

![Agreement in test decisions and overlap of validation rankings](Figures/stability.png)

The two panels measure different outcomes. A repeated prediction does not establish the reliability of an individual feature as a biomarker.

## Reproduce the analysis

Run these commands from the repository root. The count checks, CSV export and tests use only the Python standard library. Figure generation requires the packages listed in `requirements.txt`. The analysis was tested with Python 3.12.

```sh
python analysis/check_aggregates.py
python analysis/export_results.py
python -m unittest discover -s tests -v
python -m pip install -r requirements.txt
python analysis/plot_figures.py
```

The [results table](results/performance.csv) includes both pilots, confusion counts, average precision, AUROC and archived uncertainty intervals. The plotting script regenerates the [model schematic](Figures/representation.svg), [paired GCN comparison](Figures/paired_gcn.svg) and [agreement plot](Figures/stability.svg) in SVG, PDF and PNG formats. No data download is needed.

## Scope and data availability

The study team identified ciprofloxacin as the endpoint. The saved configurations leave the drug unspecified. Primary susceptibility records, interpretation criteria and the upstream accession list remain unverified. The results describe agreement with the supplied labels on random splits. Independent lineage and external validation remain open questions.

The [aggregate records](analysis/aggregate_results.json) support verification of count-based measures. Recalculating AUROC, average precision or bootstrap limits independently would require the underlying prediction records. The repository contains no raw sequences or sample identifiers.

## Project context

This work forms part of *Bio-AI for One Health*, supported by the Department of Science and Technology, Government of Gujarat. The project poster for the AI for Biology Track at ACM CODS 2026 was titled *Machine Learning-Driven Prediction and Discovery of Antimicrobial Resistance Biomarkers in Bacterial Genomes*. The [study notes](docs/methods.md) explain the differences between the poster and the archived results.
