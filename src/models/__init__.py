from .linear import LogisticRegression
from .mil import ABMIL, DTFD

MIL_MODELS = {"abmil": ABMIL, "dtfd": DTFD}

__all__ = ["LogisticRegression", "ABMIL", "DTFD", "MIL_MODELS"]
