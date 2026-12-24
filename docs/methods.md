# Methods and evaluation

## Cohorts and partitions

Counts in parentheses indicate positive labels. The primary evaluation uses one random partition per cohort. The two model families assigned different proportions of the development data to training.

| Cohort | Models | Training | Validation | Test | Original unitigs |
|---|---|---:|---:|---:|---:|
| *E. coli* | XGBoost and GCNs | 120 (60) | 40 (20) | 40 (20) | 1,816,146 |
| *E. coli* | GraphSAGE | 140 (70) | 20 (10) | 40 (20) | 1,816,146 |
| *Salmonella* | XGBoost | 1,153 (578) | 385 (193) | 385 (193) | 1,759,364 |
| *Salmonella* | GraphSAGE | 1,345 (674) | 193 (97) | 385 (193) | 1,759,364 |

All six *E. coli* runs reused the same test records. GraphSAGE used 20 additional training records from the earlier validation set. Of the 385 *Salmonella* XGBoost validation records, 192 entered GraphSAGE training and 193 remained in validation. No XGBoost test predictions were released for that cohort.

## How the graph changes the question

![Tabular profiles, genome nodes and unitig nodes](../Figures/representation.svg)

A genome graph lets similar genomes contribute to a prediction. A unitig graph lets neighbouring sequence segments contribute to a representation of one genome. In the first case the model produces one output per node. In the second it produces one output for the graph with that genome’s presence pattern.

### Shared unitig graph

![Supplied workflow for the E. coli experiment](shared-graph.png)

The supplied illustration describes the *E. coli* study. Its graph sizes and sample counts apply to that cohort alone. The study represented a subset of the original unitigs. The main graphs contained 15,782 nodes in *E. coli* and 13,004 in *Salmonella*. The optional sequence features shown in the illustration were absent from these runs.

The genome identifier selects a presence profile. It does not enter the learned representation. Each node has a genome-specific presence indicator, graph characteristics, training prevalence and a learned representation of unitig identity. An absent node remains part of the topology.

Two residual GraphSAGE layers combine each node’s representation with the mean representation of its neighbours. Learned gates weight nodes within each graph region. Attention then weights the region summaries to form one genome representation. The classifier converts this representation into a probability.

Integrated Gradients and region masking were evaluated after fitting. The former assigns contributions to a change in model score relative to a reference input. The latter measures sensitivity to a change in a region’s inputs. Neither establishes a causal effect. The repository reports aggregate agreement across fits.

## Paired evaluation

![Paired GCN outcomes and AUROC intervals](../Figures/paired_gcn.svg)

The two main GCNs shared the same inputs, partitions and model settings. Both were correct on 30 genomes and wrong on four. Four disagreements favoured Jaccard and two favoured Mash. The exact two-sided conditional McNemar reference probability is 0.6875. Related genomes and shared graph edges may violate independence. The data establish neither superiority nor equivalence.

Scores use a threshold of 0.5, with ties positive. The main neural models average probabilities over starts 42, 52 and 62. Their 95% percentile intervals resample individual records conditional on the fitted models and omit uncertainty from retraining. The graph structures incorporated information from across each cohort, so the evaluation is transductive.

## Reading the archive

| Key | Evaluation |
|---|---|
| `ec_xg`, `sa_xg` | XGBoost test and validation results, respectively |
| `ec_j`, `ec_m` | Matched Jaccard and Mash GCNs |
| `ec_w` | Wide GCN pilot with a different filter and training budget |
| `ec_p` | Initial GraphSAGE pilot with all-negative classifications |
| `ec_s`, `sa_s` | Main shared-graph studies |

The JSON field `auprc` contains average precision. Undefined precision and Matthews correlation appear as null in JSON and empty cells in CSV. The GCN paired counts use Jaccard as the left model. Feature agreement measures three-way membership in a list of 100 features and ignores ordering.

## Reconciliation and limitations

- The revised poster prints 0.8980 for the Mash GCN AUROC. The saved scores yield 0.8975, which is used here.
- The larger GraphSAGE archive retained an inconsistent species field. Its matrix fingerprint and aligned labels match the *Salmonella* XGBoost archive. Independent taxonomic confirmation remains pending.
- In *Salmonella*, 167 of 385 test profiles matched a training profile on the retained features. Fourteen of the 15 errors were among the remaining 218 records. Equality on selected features does not prove that genomes are duplicates.
- The graph models used different features and training budgets from XGBoost. Only the matched GCN comparison isolates the change in graph definition. Neither model performance nor attribution overlap confirms a biological mechanism.
