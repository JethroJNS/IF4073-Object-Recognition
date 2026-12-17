import pytest


def test_missing_model(tmp_path):
    from objrec.classic.cards.classifier import ModelNotFoundError, load_artifact

    with pytest.raises(ModelNotFoundError):
        load_artifact(tmp_path / "tidak_ada.joblib")
