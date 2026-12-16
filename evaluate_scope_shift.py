"""Test intent routing when a published CLINC150 domain is outside the product scope."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

from clinc150 import ARCHIVE_SHA256, UNKNOWN, load_dataset
from fetch_assets import DATA_PATH, MODEL_ID, MODEL_REVISION, fetch_file, verify_encoder
from intent_routing import (
    MiniLMEncoder,
    Scores,
    calibrate_gate,
    lexical_classifier,
    linear_head,
)

matplotlib.use("Agg")

DOMAIN_REVISION = "976178879e5afa9952f60a1f8d3c834f47a25cee"
DOMAIN_URL = (
    f"https://raw.githubusercontent.com/clinc/oos-eval/{DOMAIN_REVISION}/data/domains.json"
)
DOMAIN_SHA256 = "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a"


def check_domains(domains: dict, labels: np.ndarray) -> None:
    intents = [intent for values in domains.values() for intent in values]
    if (
        len(domains) != 10
        or any(len(values) != 15 for values in domains.values())
        or len(set(intents)) != len(intents)
        or set(intents) != set(labels)
    ):
        raise ValueError("Domain metadata must partition the 150 supported intents.")


def fold_masks(
    labels: np.ndarray, withheld: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generic = labels == UNKNOWN
    near = np.isin(labels, withheld)
    return ~(near | generic), near, generic


def rates(scores: Scores, truth: np.ndarray, withheld: list[str], cutoff: float) -> dict:
    supported, near, generic = fold_masks(truth, withheld)
    accepted = scores.margins > cutoff
    result = {}
    for name, mask in (
        ("supported_correctly_routed", supported),
        ("withheld_domain_falsely_routed", near),
        ("generic_unsupported_falsely_routed", generic),
    ):
        match = accepted & mask
        if name == "supported_correctly_routed":
            match &= scores.labels == truth
        numerator, denominator = int(match.sum()), int(mask.sum())
        result[name] = {
            "count": numerator,
            "total": denominator,
            "rate": numerator / denominator,
        }
    return result


def evaluate_family(
    classifier,
    features: tuple[np.ndarray, np.ndarray, np.ndarray],
    labels: tuple[np.ndarray, np.ndarray, np.ndarray],
    withheld: list[str],
    budget: float,
) -> dict:
    train, valid, test = features
    train_y, valid_y, test_y = labels
    known_train, _, _ = fold_masks(train_y, withheld)
    classifier.fit(train[known_train], train_y[known_train])
    valid_known, valid_near, valid_generic = fold_masks(valid_y, withheld)
    valid_values = Scores.from_classifier(classifier, valid[~valid_known]).margins
    valid_is_generic = valid_generic[~valid_known]
    test_scores = Scores.from_classifier(classifier, test)
    return {
        "training_rows": int(known_train.sum()),
        "training_intents": len(np.unique(train_y[known_train])),
        "validation_generic_unknown": int(valid_generic.sum()),
        "validation_withheld_domain": int(valid_near.sum()),
        "gates": {
            label: {
                "threshold": threshold,
                **rates(test_scores, test_y, withheld, threshold),
            }
            for label, threshold in (
                ("generic_only", calibrate_gate(valid_values[valid_is_generic], budget)),
                ("generic_and_withheld", calibrate_gate(valid_values, budget)),
            )
        },
    }


def evaluate(
    data_path: Path, taxonomy_path: Path, model_dir: Path | None, budget: float
) -> dict:
    data = load_dataset(data_path)
    splits = (data.train, data.validation, data.test)
    labels = tuple(np.array([item.intent for item in split]) for split in splits)
    texts = tuple(np.array([item.text for item in split]) for split in splits)
    # Fetch verifies an existing local file as well as a newly downloaded copy.
    fetch_file(DOMAIN_URL, taxonomy_path, DOMAIN_SHA256)
    domains = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    check_domains(domains, labels[0])

    representations = {"tfidf": (lexical_classifier, texts)}
    versions = {key: version(key) for key in ("numpy", "scikit-learn")}
    if model_dir is not None:
        verify_encoder(model_dir)
        encoder = MiniLMEncoder(model_dir, threads=2, batch_size=64)
        representations["minilm"] = (
            linear_head,
            tuple(encoder.encode(x.tolist()) for x in texts),
        )
        versions.update({key: version(key) for key in ("torch", "transformers")})

    modes = ("generic_only", "generic_and_withheld")
    folds = {
        domain: {
            name: evaluate_family(factory(), features, labels, intents, budget)
            for name, (factory, features) in representations.items()
        }
        for domain, intents in sorted(domains.items())
    }
    metrics = (
        "supported_correctly_routed",
        "withheld_domain_falsely_routed",
        "generic_unsupported_falsely_routed",
    )
    macro = {
        model: {
            gate: {
                metric: float(
                    np.mean(
                        [fold[model]["gates"][gate][metric]["rate"] for fold in folds.values()]
                    )
                )
                for metric in metrics
            }
            for gate in modes
        }
        for model in representations
    }
    provenance = {
        "dataset": "CLINC150 full",
        "archive_sha256": ARCHIVE_SHA256,
        "taxonomy_revision": DOMAIN_REVISION,
        "taxonomy_sha256": DOMAIN_SHA256,
        "validation_unsupported_budget": budget,
        "versions": versions,
    }
    if model_dir is not None:
        provenance["encoder"] = {"id": MODEL_ID, "revision": MODEL_REVISION}
    return {**provenance, "folds": folds, "unweighted_domain_means": macro}


def save_figure(report: dict, destination: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    domains = list(report["folds"])
    models = list(report["unweighted_domain_means"])
    figure, axes = plt.subplots(
        1,
        len(models),
        squeeze=False,
        figsize=(5.2 * len(models), 5.2),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for axis, model in zip(axes[0], models, strict=True):
        for gate, name, color, marker in (
            ("generic_only", "Generic validation", "#9a4529", "o"),
            ("generic_and_withheld", "Domain-aware validation", "#236d82", "D"),
        ):
            rates = [
                report["folds"][domain][model]["gates"][gate]["withheld_domain_falsely_routed"][
                    "rate"
                ]
                for domain in domains
            ]
            axis.scatter(
                rates, range(len(domains)), label=name, color=color, marker=marker, s=40
            )
        axis.set_yticks(
            range(len(domains)), [name.replace("_", " ").capitalize() for name in domains]
        )
        axis.set_title("TF-IDF" if model == "tfidf" else "Frozen MiniLM")
        axis.set_xlabel("Withheld-domain requests routed")
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(left=0)
    axes[0, -1].legend(loc="lower right", frameon=False, fontsize=8)
    figure.suptitle("CLINC150 out-of-scope routing by held-out domain", fontweight="bold")
    figure.savefig(destination, dpi=170, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--domains", type=Path, default=Path("assets/domains.json"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("artifacts/scope-shift"))
    args = parser.parse_args()
    result = evaluate(args.data, args.domains, args.model_dir, args.budget)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_figure(result, args.output / "scope-shift.png")
    print(json.dumps(result["unweighted_domain_means"], indent=2))


if __name__ == "__main__":
    main()
