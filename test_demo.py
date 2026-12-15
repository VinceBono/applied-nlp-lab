from demo import train


def test_predictions():
    assert train().predict(["battery voltage", "hydraulic oil"]).tolist() == [
        "electrical",
        "hydraulic",
    ]
