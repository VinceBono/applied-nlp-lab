"""Evaluate supported intent routing and abstention on the CLINC150 full split."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

from clinc150 import ARCHIVE_SHA256, DATA_SHA256, OFFICIAL_COUNTS, UNKNOWN, load_dataset
from fetch_assets import DATA_PATH, MODEL_ID, MODEL_REVISION, verify_encoder
from intent_routing import (
    MAX_TOKENS,
    MiniLMEncoder,
    Scores,
    calibrate_gate,
    lexical_classifier,
    linear_head,
    routing_curve,
    routing_metrics,
)

matplotlib.use("Agg")


def evaluate_model(classifier, train, train_y, validation, validation_y, test, test_y, budget):
    classifier.fit(train, train_y)
    validation_scores = Scores.from_classifier(classifier, validation)
    threshold = calibrate_gate(validation_scores.margins[validation_y == UNKNOWN], budget)
    test_scores = Scores.from_classifier(classifier, test)
    return {
        "threshold": threshold,
        "validation": routing_metrics(validation_y, validation_scores, threshold),
        "test": routing_metrics(test_y, test_scores, threshold),
        "descriptive_test_curve": routing_curve(test_y, test_scores),
    }


def evaluate(
    data_path: Path, model_dir: Path | None, budget: float, threads: int, batch_size: int
):
    data = load_dataset(data_path)
    train_y, validation_y, test_y = [
        np.array([example.intent for example in split])
        for split in (data.train, data.validation, data.test)
    ]
    train, validation, test = [
        [example.text for example in split]
        for split in (data.train, data.validation, data.test)
    ]
    versions = {name: version(name) for name in ("numpy", "scikit-learn", "matplotlib")}
    models = {
        "tfidf": evaluate_model(
            lexical_classifier(), train, train_y, validation, validation_y, test, test_y, budget
        )
    }
    if model_dir is not None:
        verify_encoder(model_dir)
        encoder = MiniLMEncoder(model_dir, threads, batch_size)
        models["minilm"] = {
            "encoder": {"id": MODEL_ID, "revision": MODEL_REVISION, "max_tokens": MAX_TOKENS},
            **evaluate_model(
                linear_head(),
                encoder.encode(train),
                train_y,
                encoder.encode(validation),
                validation_y,
                encoder.encode(test),
                test_y,
                budget,
            ),
        }
        versions.update(
            {name: version(name) for name in ("torch", "transformers", "safetensors")}
        )
    return {
        "dataset": {
            "name": "CLINC150 full",
            "doi": "10.24432/C5MP58",
            "archive_sha256": ARCHIVE_SHA256,
            "data_sha256": DATA_SHA256,
            "official_split_counts": OFFICIAL_COUNTS,
            "evaluated_split_counts": data.split_counts,
            "intent_count": len(np.unique(train_y)),
        },
        "validation_false_route_budget": budget,
        "acceptance_rule": "top decision score minus runner-up score > validation threshold",
        "versions": versions,
        "models": models,
    }


def plot_report(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = {"tfidf": "TF-IDF", "minilm": "Frozen MiniLM"}
    colors = {"tfidf": "#226b8d", "minilm": "#9f3d20"}
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "text.color": "#172c42", "axes.labelcolor": "#172c42"}
    )
    fig, (frontier, breakdown) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    fig.suptitle("CLINC150 held-out intent routing", fontsize=16, fontweight="bold")
    models = report["models"]
    for name, result in models.items():
        curve, held_out = result["descriptive_test_curve"], result["test"]
        frontier.step(
            curve["unsupported_false_route_rate"],
            curve["supported_correct_route_rate"],
            where="post",
            color=colors[name],
            linewidth=2,
            label=labels[name],
        )
        frontier.scatter(
            held_out["unsupported_false_route_rate"],
            held_out["supported_correct_route_rate"],
            color=colors[name],
            edgecolor="white",
            linewidth=1.2,
            s=96,
            zorder=3,
        )
    budget = report["validation_false_route_budget"]
    upper = min(
        1,
        max(
            0.15,
            budget * 1.4,
            *(r["test"]["unsupported_false_route_rate"] * 1.2 for r in models.values()),
        ),
    )
    frontier.axvline(budget, color="#687c8c", linewidth=1, linestyle="--")
    frontier.text(
        0.98,
        0.03,
        f"Dashed line marks the {budget:.1%} validation budget",
        transform=frontier.transAxes,
        ha="right",
        fontsize=8,
        color="#405568",
    )
    frontier.set(
        title="Test tradeoff with validation-selected markers",
        xlabel="Unsupported queries routed",
        ylabel="Supported queries routed correctly",
        xlim=(0, upper),
        ylim=(0, 1),
    )
    frontier.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    frontier.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    frontier.legend(loc="upper left", frameon=False)
    frontier.grid(alpha=0.2)

    segments = (
        ("supported_correctly_routed", "Correct route", "#206b60"),
        ("supported_routed_to_wrong_intent", "Wrong route", "#ab4528"),
        ("supported_abstained", "Abstained", "#a4b6c9"),
    )
    for y, (name, result) in enumerate(models.items()):
        test = result["test"]
        offset = 0.0
        for key, label, color in segments:
            fraction = test[key] / test["supported"]
            breakdown.barh(
                y,
                fraction,
                left=offset,
                color=color,
                height=0.46,
                label=label if y == 0 else None,
            )
            if fraction >= 0.12:
                breakdown.text(
                    offset + fraction / 2,
                    y,
                    f"{fraction:.1%}",
                    ha="center",
                    va="center",
                    color="white" if key == "supported_correctly_routed" else "#13293d",
                    fontweight="bold",
                    fontsize=9,
                )
            offset += fraction
    breakdown.set(
        title="Supported test query outcomes", xlabel="Share of supported queries", xlim=(0, 1)
    )
    breakdown.set_yticks(range(len(models)), [labels[name] for name in models])
    breakdown.set_ylim(len(models) - 0.30, -0.7)
    breakdown.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    breakdown.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncols=3, frameon=False)
    breakdown.grid(axis="x", alpha=0.2)
    for axes in (frontier, breakdown):
        axes.spines[["top", "right"]].set_visible(False)
        axes.set_axisbelow(True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument(
        "--model-dir", type=Path, help="Include the verified local MiniLM encoder."
    )
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("artifacts/intent-routing"))
    args = parser.parse_args()
    if not 0 <= args.budget < 1 or args.threads < 1 or args.batch_size < 1:
        parser.error("Use a budget in [0, 1) and positive threads and batch size.")
    report = evaluate(args.data, args.model_dir, args.budget, args.threads, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_report(report, args.output / "intent-routing.png")
    for name, result in report["models"].items():
        test = result["test"]
        print(
            f"{name}: {test['supported_correct_route_rate']:.1%} supported correctly routed, "
            f"{test['unsupported_false_routes']}/{test['unsupported']} unsupported routed"
        )


if __name__ == "__main__":
    main()
