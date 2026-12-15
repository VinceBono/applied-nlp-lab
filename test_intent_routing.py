import numpy as np
import pytest

from clinc150 import UNKNOWN, canonical_text, prepare_splits
from intent_routing import (
    Scores,
    calibrate_gate,
    lexical_classifier,
    routing_curve,
    routing_metrics,
)


def test_split_priority_and_label_conflicts():
    data = prepare_splits(
        {
            "train": [
                ["lamp", "lights"],
                [" LAMP  ", "lights"],
                ["my schedule", "calendar"],
                ["set timer", "timer"],
                [" shared query", "timer"],
                ["only val", "calendar"],
                ["conflict", "timer"],
            ],
            "val": [["Shared query", "calendar"], ["Only\u00a0val", "calendar"]],
            "test": [
                ["ＳＨＡＲＥＤ QUERY", "timer"],
                ["Conflict", "timer"],
                ["conflict ", "calendar"],
            ],
            "oos_val": [["cannot help", UNKNOWN]],
            "oos_test": [["unrelated", UNKNOWN]],
        }
    )
    assert [row.intent for row in data.train] == ["lights", "calendar", "timer"]
    assert [row.intent for row in data.validation] == ["calendar", UNKNOWN]
    assert [row.intent for row in data.test] == ["timer", UNKNOWN]
    assert data.split_counts["train"]["cross_split_removed"] == 3
    assert data.split_counts["train"]["within_split_duplicate_removed"] == 1
    assert data.split_counts["validation"]["cross_split_removed"] == 1
    assert data.split_counts["test"]["within_split_conflict_removed"] == 2
    sets = [
        {canonical_text(row.text) for row in split}
        for split in (data.train, data.validation, data.test)
    ]
    assert not sets[0] & sets[1] and not sets[1] & sets[2] and not sets[0] & sets[2]


def test_threshold_uses_strict_acceptance_at_ties():
    tied = np.array([0.2, 0.5, 0.8, 0.8])
    threshold = calibrate_gate(tied, 0.25)
    assert threshold == 0.8
    assert (tied > threshold).sum() == 0
    separated = np.array([0.2, 0.5, 0.8, 1.0])
    threshold = calibrate_gate(separated, 0.25)
    assert (separated > threshold).sum() == 1
    assert calibrate_gate(separated, 0) == 1.0
    with pytest.raises(ValueError):
        calibrate_gate(np.array([]), 0.05)


def test_metrics_keep_wrong_routes_distinct_from_abstentions():
    truth = np.array(["lights", "timer", "lights", UNKNOWN, UNKNOWN])
    scores = Scores(
        np.array(["lights", "lights", "lights", "timer", "timer"]),
        np.array([0.9, 0.7, 0.2, 0.7, 0.2]),
    )
    result = routing_metrics(truth, scores, 0.5)
    assert result["supported_top1_correct"] == 2
    assert result["supported_correctly_routed"] == 1
    assert result["supported_routed_to_wrong_intent"] == 1
    assert result["supported_abstained"] == 1
    assert result["unsupported_false_routes"] == 1
    assert result["unsupported_false_route_rate"] == 0.5
    curve = routing_curve(truth, scores)
    assert curve["unsupported_false_route_rate"] == [0, 0, 0.5, 1]
    assert curve["supported_correct_route_rate"] == [0, 1 / 3, 1 / 3, 2 / 3]


def test_lexical_classifier_supports_a_two_intent_fixture():
    samples = [
        "turn light on",
        "turn the light off",
        "schedule a meeting",
        "meeting on the calendar",
    ]
    classifier = lexical_classifier().fit(samples, ["lights", "lights", "calendar", "calendar"])
    scores = Scores.from_classifier(classifier, ["turn light on", "schedule a meeting"])
    assert scores.labels.tolist() == ["lights", "calendar"]
    assert (scores.margins > 0).all()
