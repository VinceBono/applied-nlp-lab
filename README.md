# Applied NLP Lab

Evaluate whether an intent classifier should route a request or abstain. The benchmark compares TF-IDF and frozen MiniLM on CLINC150, fitting the routing thresholds on validation data and measuring the resulting decisions on 5,500 held-out queries.

## Run the lexical benchmark

```bash
python -m pip install -r requirements.txt -c constraints-py312-linux.txt
python fetch_assets.py
python evaluate_intents.py
python -m pytest -q
```

Use Python 3.12 on Linux for the pinned reference run. To add the frozen encoder, install the optional CPU dependencies and run both models locally.

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements-encoder.txt -c constraints-encoder-py312-linux.txt
python fetch_assets.py --encoder
python evaluate_intents.py --model-dir assets/all-MiniLM-L6-v2
```

Both runs write `evaluation.json` and `intent-routing.png` under `artifacts/intent-routing/`. On the test split, TF-IDF and MiniLM correctly routed 67.9% and 77.7% of supported queries, respectively. They falsely routed 2.9% and 3.7% of unsupported queries. `python demo.py` runs the original fictional maintenance-ticket example.

[Protocol, metrics, and attribution](docs/intent-routing-benchmark.md)

Run `python evaluate_scope_shift.py --model-dir assets/all-MiniLM-L6-v2` to withhold
each of the ten published CLINC150 domains in turn and measure how often the router
accepts requests from it. [Domain holdout protocol and results](docs/domain-holdout.md).
