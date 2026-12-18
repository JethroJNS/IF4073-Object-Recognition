from __future__ import annotations

import numpy as np

from object_recognition.domain.models import Method, Problem, Result
from object_recognition.domain.ports import Recognizer

from .registry import RecognizerRegistry, create_default_registry


class RecognitionService:
    """Application use-case facade decoupling presentation (GUI/CLI) from model implementations."""

    def __init__(self, registry: RecognizerRegistry | None = None):
        self._registry = registry or create_default_registry()

    def get_recognizer(self, problem: Problem, method: Method) -> Recognizer:
        return self._registry.get(problem, method)

    def recognize_image(self, problem: Problem, method: Method, image: np.ndarray) -> Result:
        recognizer = self._registry.get(problem, method)
        return recognizer.predict(image)

    def get_realtime_recognizer(self, problem: Problem) -> Recognizer:
        return self._registry.get(problem, Method.YOLO)

    def reload_models(self) -> None:
        self._registry.clear()
