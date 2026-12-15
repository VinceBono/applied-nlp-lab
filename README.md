# applied-nlp-lab

TF-IDF and Naive Bayes maintenance-ticket classification on a tiny fictional corpus. Metrics are smoke-test examples, not generalization estimates. Transformers and NER are planned.

## Run

```bash
python -m venv .venv
# Activate the environment before installing dependencies.
pip install -r requirements.txt
python -m pytest -q
python demo.py
```

CI configured; results require verification. MIT license. AI-assisted educational prototype.
