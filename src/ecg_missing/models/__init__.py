from .bilstm import BiLSTMClassifier
from .cnn1d import CNN1DClassifier

MODEL_REGISTRY = {
    "cnn1d": CNN1DClassifier,
    "bilstm": BiLSTMClassifier,
}


def build_model(name: str, num_classes: int = 2):
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[key](num_classes=num_classes)
