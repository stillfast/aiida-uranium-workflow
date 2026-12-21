"""Numerical conventions shared by live runs and archive readers."""

import numpy as np


def scaled_threshold(
    per_atom: float | None, count: int, overrides: dict | None = None
) -> float | None:
    """Return the SCF override for a cell, or None to retain its base input."""
    if per_atom is None:
        return None
    explicit = (overrides or {}).get("scf_thr")
    return (
        float(explicit) if explicit is not None else float(f"{per_atom * count:.12g}")
    )


def ionic_component(forces: list, movable: list | None = None) -> float:
    """Maximum absolute Cartesian force on free axes (eV/Å), ABACUS relax_new."""
    values = np.asarray(forces, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected N x 3 forces")
    if movable is not None:
        mask = np.asarray(movable, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError("Constraint flags do not match forces")
        values = values[mask]
    if not values.size or not np.isfinite(values).all():
        raise ValueError("No valid movable forces")
    return float(np.abs(values).max())
