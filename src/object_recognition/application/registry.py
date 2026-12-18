from __future__ import annotations

from collections.abc import Callable

from object_recognition.adapters import CardsClassicAdapter, RpsClassicAdapter, YoloAdapter
from object_recognition.domain.models import Method, ModelUnavailableError, Problem
from object_recognition.domain.ports import Recognizer

RecognizerFactory = Callable[[], Recognizer]


class RecognizerRegistry:
    """Lazy-loading, cached registry mapping (Problem, Method) to a Recognizer."""

    def __init__(self, factories: dict[tuple[Problem, Method], RecognizerFactory] | None = None):
        self._factories: dict[tuple[Problem, Method], RecognizerFactory] = dict(factories or {})
        self._cache: dict[tuple[Problem, Method], Recognizer] = {}

    def register(self, problem: Problem, method: Method, factory: RecognizerFactory) -> None:
        self._factories[(problem, method)] = factory
        self._cache.pop((problem, method), None)

    def get(self, problem: Problem, method: Method) -> Recognizer:
        key = (problem, method)
        if key not in self._cache:
            factory = self._factories.get(key)
            if factory is None:
                raise ModelUnavailableError(
                    f"Kombinasi '{problem.display_name}' + '{method.display_name}' tidak terdaftar."
                )
            self._cache[key] = factory()
        return self._cache[key]

    def clear(self) -> None:
        self._cache.clear()


def create_default_registry() -> RecognizerRegistry:
    registry = RecognizerRegistry()
    registry.register(Problem.RPS, Method.CLASSIC, lambda: RpsClassicAdapter())
    registry.register(Problem.RPS, Method.YOLO, lambda: YoloAdapter(Problem.RPS))
    registry.register(Problem.CARDS, Method.CLASSIC, lambda: CardsClassicAdapter())
    registry.register(Problem.CARDS, Method.YOLO, lambda: YoloAdapter(Problem.CARDS))
    return registry
