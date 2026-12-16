# Evaluate intents outside a product's supported domains

CLINC150 publishes ten domains with 15 intents each. This experiment removes one whole domain from supervised training at a time, so the classifier supports 135 intents. The original test split contains both held-out domain questions and the corpus's general out-of-scope questions.

```bash
python fetch_assets.py --encoder
python evaluate_scope_shift.py --model-dir assets/all-MiniLM-L6-v2
```

Use the original [CPU environment](intent-routing-benchmark.md). The script downloads and verifies the published domain taxonomy. Leave out `--model-dir` for the lexical-only run. [Published domain metadata](https://github.com/clinc/oos-eval/blob/976178879e5afa9952f60a1f8d3c834f47a25cee/data/domains.json)

## Two validation conditions

The generic gate fits its margin threshold using only the 100 generic out-of-scope validation queries. A second gate uses those queries plus the validation examples for the withheld domain. In both cases the 5% validation budget applies to the selected calibration population, and the thresholds are evaluated on held-out test questions.

## Unweighted means across the ten domain exclusions

| Features | Gate calibration | Supported questions correctly routed | Withheld-domain questions falsely routed | Generic unsupported questions falsely routed |
| --- | --- | ---: | ---: | ---: |
| TF-IDF | Generic | 70.3% | 4.3% | 3.6% |
| TF-IDF | Generic plus withheld domain | 73.0% | 4.7% | 4.7% |
| Frozen MiniLM | Generic | 79.0% | 6.9% | 4.0% |
| Frozen MiniLM | Generic plus withheld domain | 77.1% | 5.8% | 4.2% |

Generic-only MiniLM routed 15.8% of requests from the withheld meta domain, compared with 1.6% from banking. Generic-only TF-IDF routed 15.6% of the withheld utility domain. The degree of novelty differs by domain and representation. The same generic test queries recur across folds, so these domain means summarize the benchmark and do not provide independent repeated tests. The plot and JSON preserve the individual folds.
