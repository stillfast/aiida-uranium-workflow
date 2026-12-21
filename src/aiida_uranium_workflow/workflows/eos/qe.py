"""QE (pw.x) equation-of-state (EOS) WorkChain.

Determines the ground-state (equilibrium) volume / lattice constant of a
structure by the standard EOS scan (same methodology as the ABACUS and
FLEUR EOS workflows):

1. ``generate_structures`` — scale the input cell uniformly by the
   factors ``guess ± k·step``.
2. ``submit_scfs`` — one fixed-lattice ``PwBaseWorkChain`` (SCF + total
   energy) per scaled cell.
3. ``inspect_scfs`` — report failed scaled-cell SCFs; failed points are
   skipped, not fatal.
4. ``collect_fit`` — fit the energy–volume curve (Birch-Murnaghan by
   default, via :mod:`ase.eos`) on the **per-atom** energies / volumes
   of the successful points and expose ``output_parameters`` plus an
   ``optimized_structure`` scaled to the equilibrium volume.

The pw SCF base comes from the shared ``parameters/qe/scf.yml`` presets
(assembled by
:class:`aiida_uranium_workflow.input_builders.eos.qe.QeEosAdapter`); the
EOS scan settings come from ``parameters/eos.yml``.

Note on energies: aiida-qe reports ``output_parameters['energy']`` in
**eV** (converted from Ry inside the parser); no Hartree factor is
applied here (the FLEUR path converts, the QE / ABACUS values are used
as-is).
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
    """Fit qe energies (eV) and volumes (Å³)."""
    return fit_eos("qe", energies, volumes, scales, structure, fit_type)


class QeEosWorkChain(EosScan):
    """EOS scan using quantumespresso.pw.base."""

    child = WorkflowFactory("quantumespresso.pw.base")
    namespace = "pw"
    output_port = "output_parameters"
    energy_key = "energy"
    fit_function = staticmethod(_fit_eos)

    @staticmethod
    def scales(points: int, step: float, guess: float) -> list[float]:
        """Return linear factors for the linear lattice grid."""
        start = guess - (points - 1) / 2 * step
        return [start + i * step for i in range(points)]
