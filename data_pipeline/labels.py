"""One place that turns each source's labels into this repo's: 0 = human, 1 = AI."""

import pandas as pd

HUMAN = 0
AI = 1

# MAGE is the other way round: 0 = machine-generated, 1 = human-written.
_MAGE = {0: AI, 1: HUMAN}


def _strict_map(values: pd.Series, mapping: dict[int, int], source: str) -> pd.Series:
    numbers = pd.to_numeric(values, errors="coerce")
    unknown = ~numbers.isin(list(mapping))
    if unknown.any():
        raise ValueError(f"{source}: unknown labels {sorted(set(values[unknown].astype(str)))[:5]}")
    return numbers.astype(int).map(mapping).astype("int8")


def from_repo(values: pd.Series) -> pd.Series:
    """The original dataset's `generated` column, already 0 = human and 1 = AI."""
    return _strict_map(values, {HUMAN: HUMAN, AI: AI}, "base")


def from_mage(values: pd.Series) -> pd.Series:
    return _strict_map(values, _MAGE, "MAGE")


def from_raid(model: pd.Series) -> pd.Series:
    """RAID has no label column: `model` is "human" or the name of the generator."""
    if model.isna().any() or (model.astype(str).str.strip() == "").any():
        raise ValueError("RAID: rows without a model name")
    return (model != "human").astype("int8")
