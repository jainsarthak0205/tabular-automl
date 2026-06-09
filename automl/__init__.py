"""automl — generic tabular AutoML baseline with auto type detection + gradient boosting."""

from .dataset import (
    load_csv,
    load_bundled_classification,
    load_bundled_regression,
    detect_feature_types,
    FeatureTypes,
)
from .model import TabularModel, ModelConfig
from .training import train, evaluate, TrainResult

__all__ = [
    "load_csv",
    "load_bundled_classification",
    "load_bundled_regression",
    "detect_feature_types",
    "FeatureTypes",
    "TabularModel",
    "ModelConfig",
    "train",
    "evaluate",
    "TrainResult",
]
__version__ = "0.1.0"
