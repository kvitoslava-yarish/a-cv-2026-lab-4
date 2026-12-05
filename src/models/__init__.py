from .abmil import ABMIL
from .base import MILModel
from .linear import LogisticRegression

MIL_MODELS = {"abmil": ABMIL}

__all__ = ["ABMIL", "MILModel", "LogisticRegression", "MIL_MODELS"]
