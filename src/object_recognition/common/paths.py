from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "IF4073-Tugas4-Dataset"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RPS_CLASSES = ("paper", "rock", "scissors")
RPS_MODEL = MODELS / "classic" / "rps" / "svm.joblib"


def yolo_weights(problem: str) -> Path:
    return MODELS / "yolo" / problem / "best.pt"
