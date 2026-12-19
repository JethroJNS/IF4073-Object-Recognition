from dataclasses import dataclass

from objrec.common.metrics import FAIL
from scripts.tune_rps_yolo import predict_ids


@dataclass
class Sample:
    image_path: object
    class_id: int


@dataclass
class FakeResult:
    label: str | None
    time_ms: float


class FakeDetector:
    def __init__(self, labels):
        self.labels = iter(labels)

    def predict(self, image):
        return FakeResult(next(self.labels), 1.0)


def test_failed_detection_counts_as_wrong_prediction(monkeypatch):
    monkeypatch.setattr("scripts.tune_rps_yolo.read_image", lambda path: None)
    names = ["paper", "rock", "scissors"]
    samples = [Sample("a", 1), Sample("b", 2), Sample("c", 0)]
    y_true, y_pred, times = predict_ids(FakeDetector(["rock", None, "rock"]), samples, names)
    assert y_true == [1, 2, 0]
    assert y_pred == [1, FAIL, 1]
    assert len(times) == 3
