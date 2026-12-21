"""ABACUS phonon WorkChain (frozen-phonon, phonopy post-processing).

Computes the phonon band structure and DOS of a structure with the
finite-displacement method:

1. ``prepare`` — build the phonopy ``PreProcessData`` (supercell matrix,
   primitive-cell reduction, displacement generation) through the
   aiida-phonopy calcfunction helpers (provenance-safe).
2. ``run_supercells`` — submit one fixed-lattice ``AbacusBaseWorkChain``
   (SCF + forces, ``cal_force=1``) per displaced supercell.
3. ``inspect_forces`` — fail fast if any SCF child failed.
4. ``run_phonopy`` — collect the per-supercell forces (eV/Å) into a
   ``PhonopyData`` and submit the ``phonopy.phonopy`` CalcJob that fits
   the force constants and computes bands / DOS.
5. ``gather_results`` — forward the phonopy outputs (``phonon_bands``,
   ``total_phonon_dos``, ``force_constants``, ``phonopy_data``) and a
   ``output_parameters`` summary.

The ABACUS SCF base (``base`` namespace) is assembled by
:class:`aiida_uranium_workflow.input_builders.phonopy.abacus.AbacusPhonopyAdapter`
from ``parameters/abacus/scf.yml``; the phonopy-specific settings come
from ``parameters/phonopy.yml``.
"""

from __future__ import annotations

from .base import FiniteDisplacementWorkChain
from aiida import orm
from aiida.engine import calcfunction
from aiida.plugins import WorkflowFactory

import numpy as np


class AbacusPhonopyWorkChain(FiniteDisplacementWorkChain):
    """Finite-displacement phonons with Abacus forces."""

    backend = "abacus"
    child = WorkflowFactory("abacus.base")

    @staticmethod
    def force_inputs(base, supercell):
        """Attach a displaced cell without mutating shared inputs."""
        return dict(base, abacus=dict(base["abacus"], structure=supercell))

    @staticmethod
    def read_forces(child, supercell):
        """Read forces in eV/Å in displaced-cell order."""
        return _extract_forces(misc=child.outputs.misc)


@calcfunction
def _extract_forces(misc):
    """Extract ``final_forces`` (eV/Å) from an ABACUS misc Dict into an ArrayData."""
    forces = misc.get_dict().get("final_forces")
    if forces is None:
        raise ValueError(
            "ABACUS misc output has no 'final_forces' — make sure the SCF "
            "input enables force calculation (cal_force=1)."
        )
    array = orm.ArrayData()
    array.set_array("forces", np.asarray(forces, dtype=float))
    return array
