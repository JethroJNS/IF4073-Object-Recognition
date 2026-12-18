from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from object_recognition.classic.rps.pipeline import features, segment
from object_recognition.common.paths import RPS_MODEL
from object_recognition.common.types import Box, Result


class RpsClassifier:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path: Path = RPS_MODEL) -> "RpsClassifier":
        return cls(joblib.load(path))

    def save(self, path: Path = RPS_MODEL) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def predict(self, image: np.ndarray) -> Result:
        start = perf_counter()
        hand = segment(image)
        if hand is None:
            return Result(None, None, (perf_counter() - start) * 1000)
        probs = self.model.predict_proba(features(hand.crop)[None])[0]
        index = int(np.argmax(probs))
        label, confidence = str(self.model.classes_[index]), float(probs[index])
        x, y, w, h = hand.box
        s = 1 / hand.scale
        box = Box(int(x * s), int(y * s), int((x + w) * s), int((y + h) * s), label, confidence)
        return Result(
            label,
            confidence,
            (perf_counter() - start) * 1000,
            [box],
            {"mask": hand.mask, "crop": hand.crop},
        )
