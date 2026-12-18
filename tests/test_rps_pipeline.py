import cv2
import numpy as np

from object_recognition.classic.rps.pipeline import CROP_SIZE, features, segment


def test_segment_finds_skin_blob_and_features_have_fixed_size():
    image = np.full((480, 640, 3), (200, 80, 40), np.uint8)
    cv2.circle(image, (320, 240), 80, (140, 170, 220), -1)
    hand = segment(image)
    assert hand is not None
    assert hand.crop.shape == (CROP_SIZE, CROP_SIZE)
    assert features(hand.crop).shape == (1764,)


def test_segment_returns_none_without_skin():
    image = np.full((480, 640, 3), (200, 80, 40), np.uint8)
    assert segment(image) is None
