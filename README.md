# Antimicrobial resistance prediction with unitig graphs

Sanket M. Chaudhary, Priyal Visavadiya, Srimanta Mandal and Dhaval Patel  
Dhirubhai Ambani University and Gujarat Biotechnology University

Can a genomic profile predict ciprofloxacin resistance? Can a model also show which parts of that profile influenced its decision? We examined these questions in 200 *Escherichia coli* and 1,923 *Salmonella* genomes.

The study began with a tree classifier for individual genomes. We then compared two ways to connect similar genomes. The final model changed the graph itself. Each node represented a DNA segment, allowing the model to combine information from connected segments before making a prediction for a genome.

## Study design

A unitig represents a contiguous DNA segment in a compacted de Bruijn graph. A binary profile records which unitigs occur in each genome. The study used the same type of profile in three ways.

1. **XGBoost** classified each genome from its own profile. SHAP contributions described which features influenced a score.
2. **Genome GCNs** treated genomes as nodes. Two models used the same 78 features and the same split, changing how neighbours were defined. One used Jaccard similarity and the other used distances along a Mash-derived tree.
3. **Shared unitig GraphSAGE** treated unitigs as nodes. Each genome supplied a different presence pattern on a fixed graph. The model combined information from neighbouring unitigs and pooled it into one prediction per genome.

### Shared unitig graph

![Shared unitig GraphSAGE workflow for E. coli](docs/shared-graph.png)

The diagram shows the *E. coli* experiment. Each genome supplies its own pattern of present and absent unitigs. The connections stay fixed. Two GraphSAGE layers combine information from neighbours. Gates weight unitigs within a region, and attention weights regions when forming one genome score.

Integrated Gradients and region masking describe how inputs influenced the fitted model. A high attribution alone cannot establish that a DNA segment causes resistance.

[Methods and evaluation](docs/methods.md) · [Bibliography](docs/references.bib)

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

### GraphSAGE test results

| Organism | Nodes | Edges | Train / validation / test | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| *E. coli* | 15,782 | 12,220 | 140 / 20 / 40 | 90.00% | 80.00% |
| *Salmonella* | 13,004 | 10,955 | 1,345 / 193 / 385 | 94.82% | 97.40% |

![GraphSAGE test confusion matrices by organism](Figures/graphsage_test.png)

Each cell gives the number of genomes and the percentage within the recorded class. At the 0.5 threshold, GraphSAGE missed 2 of 20 resistant *E. coli* records and 10 of 193 resistant *Salmonella* records. The difference between organisms cannot be attributed to the architecture alone.

## Original evaluation code

The following modules preserve the scoring and reporting functions from the original project pipelines. They operate on existing binary labels and prediction scores. The training and genomic feature discovery workflows are outside this release.

| Source | Functions included |
|---|---|
| [XGBoost and GCN](analysis/xgboost_gcn_evaluation.py) | Classification metrics, bootstrap intervals, ROC and precision–recall plots, confusion matrix, calibration and report export |
| [GraphSAGE](analysis/graphsage_evaluation.py) | Classification metrics, bootstrap intervals, held-out curves and validation loss plots |

The tests use artificial labels and scores to exercise these functions. The aggregate study results cannot reconstruct the original probabilities or calibration curves. Keep prediction tables outside version control. The original XGBoost and GCN export function writes all columns from the supplied table to a local TSV.

## Evaluation notebooks

These notebooks extract the original scoring functions from the study notebooks and apply them to the archived confusion counts. They reproduce the threshold metrics without raw data. They contain no model fitting or sequence analysis.

| Notebook | Question |
|---|---|
| [01 · XGBoost](notebooks/01_XGBoost_evaluation.ipynb) | Which scores come from validation and which come from testing? |
| [02 · Genome GCNs](notebooks/02_GCN_evaluation.ipynb) | Which errors changed between the two genome graphs? |
| [03 · Shared GraphSAGE](notebooks/03_GraphSAGE_evaluation.ipynb) | How many positives and negatives did the model classify correctly? |

## Reproduce the analysis

Run these commands from the repository root. The count checks and CSV export use the Python standard library. Install the evaluation, test and plotting dependencies listed in `requirements.txt`. The analysis was tested with Python 3.12.

```sh
python analysis/check_aggregates.py
python analysis/export_results.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis/plot_figures.py
```

The [results table](results/performance.csv) includes both pilots, confusion counts, average precision, AUROC and archived uncertainty intervals. The plotting script regenerates the [model schematic](Figures/representation.svg), [paired GCN comparison](Figures/paired_gcn.svg) and [GraphSAGE confusion matrices](Figures/graphsage_test.svg) in SVG, PDF and PNG formats. Open the notebooks in a Jupyter environment using the same dependencies. Run from the repository root or the notebooks directory. No data download is needed.


## Project context

This work forms part of *Bio-AI for One Health*, supported by the Department of Science and Technology, Government of Gujarat. The project poster for the AI for Biology Track at ACM CODS 2026 was titled *Machine Learning-Driven Prediction and Discovery of Antimicrobial Resistance Biomarkers in Bacterial Genomes*. The [study notes](docs/methods.md) explain the differences between the poster and the archived results.
