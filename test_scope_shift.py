import numpy as np

from evaluate_scope_shift import evaluate_family, fold_masks


class DummyClassifier:
    def fit(self, features, labels):
        self.classes_ = np.unique(labels)
        assert self.classes_.tolist() == ["a", "b"]

    def decision_function(self, features):
        return features


def test_domain_exclusion_rejects_no_labels_as_supported_by_accident():
    actual = np.array(["a", "c", "oos", "b"])
    known, near, generic = fold_masks(actual, ["c"])
    assert known.tolist() == [True, False, False, True]
    assert near.tolist() == [False, True, False, False]
    assert generic.tolist() == [False, False, True, False]


def test_domain_gate_uses_only_validation_examples_and_keeps_test_cohorts_distinct():
    train_y = np.array(["a", "b", "c"])
    validation_y = np.array(["oos", "c", "a"])
    test_y = np.array(["a", "c", "oos"])
    result = evaluate_family(
        DummyClassifier(),
        (
            np.ones((3, 2)),
            np.array([[0.1, 0], [0.7, 0], [0.9, 0]]),
            np.array([[0.9, 0], [0.6, 0], [0.2, 0]]),
        ),
        (train_y, validation_y, test_y),
        ["c"],
        0.0,
    )
    assert result["training_intents"] == 2
    assert result["gates"]["generic_only"]["threshold"] == 0.1
    assert result["gates"]["generic_and_withheld"]["threshold"] == 0.7
    assert result["gates"]["generic_only"]["withheld_domain_falsely_routed"]["count"] == 1
    assert (
        result["gates"]["generic_and_withheld"]["withheld_domain_falsely_routed"]["count"] == 0
    )
