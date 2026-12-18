from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from object_recognition.adapters import CardsClassicAdapter, RpsClassicAdapter, YoloAdapter
from object_recognition.application import RecognitionService, RecognizerRegistry
from object_recognition.domain import Method, ModelUnavailableError, Problem, Recognizer, Result


class _DummyRecognizer:
    def __init__(self, label: str):
        self.label = label
        self.calls = 0

    def predict(self, image: np.ndarray) -> Result:
        self.calls += 1
        return Result(label=self.label, confidence=0.99, time_ms=1.0)


def test_registry_caches_and_reloads():
    created = []

    def factory():
        rec = _DummyRecognizer("rock")
        created.append(rec)
        return rec

    registry = RecognizerRegistry({(Problem.RPS, Method.CLASSIC): factory})
    service = RecognitionService(registry)

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    r1 = service.recognize_image(Problem.RPS, Method.CLASSIC, img)
    r2 = service.recognize_image(Problem.RPS, Method.CLASSIC, img)

    assert r1.label == "rock"
    assert r2.label == "rock"
    assert len(created) == 1
    assert isinstance(created[0], Recognizer)

    service.reload_models()
    service.recognize_image(Problem.RPS, Method.CLASSIC, img)
    assert len(created) == 2


def test_missing_models_raise_model_unavailable(tmp_path: Path):
    with pytest.raises(ModelUnavailableError):
        RpsClassicAdapter(tmp_path / "missing.joblib")
    with pytest.raises(ModelUnavailableError):
        CardsClassicAdapter(tmp_path / "missing.joblib")
    with pytest.raises(ModelUnavailableError):
        YoloAdapter(Problem.RPS, tmp_path / "missing.pt")


@pytest.mark.parametrize(
    ("problem", "method"),
    [
        (Problem.RPS, Method.CLASSIC),
        (Problem.RPS, Method.YOLO),
        (Problem.CARDS, Method.CLASSIC),
        (Problem.CARDS, Method.YOLO),
    ],
)
def test_all_four_models_integrate_end_to_end(problem: Problem, method: Method):
    service = RecognitionService()
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    result = service.recognize_image(problem, method, img)
    assert isinstance(result, Result)
    assert result.time_ms >= 0.0
    assert isinstance(result.details, list)


def test_tkinter_gui_registry_supports_all_four_combinations():
    from objrec.gui.recognizers import METHODS, PROBLEMS, create_recognizer

    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    for problem in PROBLEMS:
        for method in METHODS:
            rec = create_recognizer(problem, method)
            out = rec.recognize(img)
            assert out.headline
            assert out.time_ms >= 0.0
