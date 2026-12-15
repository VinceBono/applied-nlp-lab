# Held-out intent routing on CLINC150

An intent router decides which supported action a query belongs to, or abstains if confidence is too low. The experiment compares two representations through a linear SVM classifier. The first combines word unigram/bigram and within-word character 3–5-gram TF-IDF. The second uses a frozen all-MiniLM-L6-v2 encoder on CPU, with attention-mask mean pooling, L2 normalization, and a 128-token limit. The benchmark fits each classifier and the TF-IDF vocabulary on training data.

## Dataset and decision rule

| Partition | Supported queries used | Unsupported queries used | Role |
| --- | ---: | ---: | --- |
| Training | 14,995 | 0 | Fit classifiers and the lexical representation |
| Validation | 3,000 | 100 | Set each model's routing threshold |
| Test | 4,500 | 1,000 | Measure routing and abstention once the thresholds are fixed |

The loader preserves the official split priority when it finds identical normalized text. It normalizes Unicode, folds case, and collapses whitespace for duplicate checks. It removed five training examples with matching validation or test text. The official 100 unsupported training examples are excluded from training. The archive and encoder files are downloaded on demand and verified by SHA-256.

The score is the gap between the top two classifier decision scores. The validation gate selects the lowest observed unsupported score threshold that keeps accepted unsupported validation examples within the 5% budget. A score must strictly exceed the threshold, so a tie at the cutoff results in abstention. The score is a classifier margin. The plot sweeps held-out scores descriptively and marks the validation-selected operating points.

## Reference results

| Test metric | TF-IDF | Frozen MiniLM |
| --- | ---: | ---: |
| Supported top-1 accuracy before abstention | 92.7% | 95.3% |
| Supported queries routed correctly | 3,056/4,500 (67.9%) | 3,495/4,500 (77.7%) |
| Supported queries routed to a wrong intent | 23 | 17 |
| Supported queries abstained | 1,421 | 988 |
| Unsupported queries falsely routed | 29/1,000 (2.9%) | 37/1,000 (3.7%) |
| Unsupported false route rate, 95% Wilson interval | 2.0–4.1% | 2.7–5.1% |
| Supported/unsupported ranking AUROC | 0.921 | 0.936 |

MiniLM correctly routed 439 more supported queries and produced eight more unsupported false routes at the validation-selected operating points. Each model routed 5 of 100 unsupported validation queries. A gate chosen on that sample can behave differently on other sets, particularly when requests include organizations, languages, or user intents absent from CLINC150. Test intervals summarize sampling uncertainty at the fixed thresholds. Measuring user satisfaction and the effects of routing decisions requires a workflow study.

## Sources

- CLINC150 is a public intent-classification corpus described by Larson et al. (2019). The UCI catalog indicates CC BY 4.0. The accompanying archive includes a CC BY 3.0 Unported license. This repository provides download instructions and publishes aggregate metrics. [UCI dataset and DOI](https://doi.org/10.24432/C5MP58) · [Original paper](https://aclanthology.org/D19-1131/)
- The frozen encoder is the Apache-2.0 all-MiniLM-L6-v2 release. [Pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
