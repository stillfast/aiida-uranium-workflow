"""ABACUS equation-of-state (EOS) WorkChain.

Determines the ground-state (equilibrium) volume / lattice constant of a
structure by the standard EOS scan:

1. ``generate_structures`` — scale the input cell uniformly so the scan
   volumes are spaced by a **relative volume step** (``step`` = ΔV/V,
   e.g. 0.01 → 1% volume steps; the lattice scale factors are
   ``(1 + ΔV/V)^(1/3)`` around the central ``guess``).
2. ``submit_scfs`` — one fixed-lattice ``AbacusBaseWorkChain`` (SCF +
   total energy) per scaled cell.
3. ``inspect_scfs`` — report failed scaled-cell SCFs; the run is not
   aborted, the failed points are simply excluded from the fit.
4. ``collect_fit`` — fit the energy–volume curve (Birch-Murnaghan by
   default, via :mod:`ase.eos`) on the **per-atom** energies / volumes
   of the successful points and expose ``output_parameters``
   (``volume_gs`` / ``bulk_modulus`` / ``bulk_deriv`` / ``energy_gs_ev``
   / per-point table) plus ``optimized_structure`` scaled to the
   equilibrium volume.

The ABACUS SCF base (``base`` namespace) is assembled by
:class:`aiida_uranium_workflow.input_builders.eos.abacus.AbacusEosAdapter`
from ``parameters/abacus/scf.yml``; the EOS scan settings come from
``parameters/eos.yml``.
"""

from __future__ import annotations

from .base import (
    _equilibrium_structure,
    EosScan,
    EV_PER_A3_TO_GPA,
    fit_eos,
    MIN_EOS_POINTS,
    scale_structure,
)
from aiida.engine import calcfunction
from aiida.plugins import WorkflowFactory


@calcfunction
def _fit_eos(energies, volumes, scales, structure, fit_type=None):
    """Fit abacus energies (eV) and volumes (Å³)."""
    return fit_eos("abacus", energies, volumes, scales, structure, fit_type)


class AbacusEosWorkChain(EosScan):
    """EOS scan using abacus.base."""

    child = WorkflowFactory("abacus.base")
    namespace = "abacus"
    output_port = "misc"
    energy_key = "total_energy"
    fit_function = staticmethod(_fit_eos)

    @staticmethod
    def scales(points: int, step: float, guess: float) -> list[float]:
        """Return linear factors for the geometric volume grid."""
        mid = (points - 1) / 2
        return [guess * ((1 + step) ** (i - mid)) ** (1 / 3) for i in range(points)]
