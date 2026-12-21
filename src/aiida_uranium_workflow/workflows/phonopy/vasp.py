"""VASP phonon WorkChain (frozen-phonon, phonopy post-processing).

Computes the phonon band structure and DOS of a structure with the
finite-displacement method, using VASP forces:

1. ``prepare`` — build the phonopy ``PreProcessData`` (supercell matrix,
   primitive-cell reduction, displacement generation) through the
   aiida-phonopy calcfunction helpers (provenance-safe).
2. ``run_supercells`` — submit one **force-only** ``vasp.v2.vasp``
   (``VaspWorkChain``) per displaced supercell. The INCAR is a static run
   (``IBRION=-1`` / ``NSW=0`` / ``ISIF=2``, injected by the input builder
   from the ``vasp.incar`` block of ``parameters/phonopy.yml``): VASP then
   computes the forces (and the stress tensor) in the single electronic
   loop and writes them to ``vasprun.xml``, which aiida-vasp exposes as
   ``misc['forces']`` (eV/Å, one row per atom).
3. ``inspect_forces`` — fail fast if any SCF child failed.
4. ``run_phonopy`` — collect the per-supercell forces (eV/Å) into a
   ``PhonopyData`` and submit the ``phonopy.phonopy`` CalcJob that fits
   the force constants and computes bands / DOS.
5. ``gather_results`` — forward the phonopy outputs (``phonon_bands``,
   ``total_phonon_dos``, ``force_constants``, ``phonopy_data``) and a
   ``output_parameters`` summary.

The VASP SCF base (``base`` namespace) is assembled by
:class:`aiida_uranium_workflow.input_builders.phonopy.vasp.VaspPhonopyAdapter`
from ``parameters/vasp/scf.yml``; the phonopy-specific settings come from
``parameters/phonopy.yml``.

Note: the finite-displacement method expands the potential around a
*relaxed* structure — feed a relaxed cell (e.g. the output of a
``uranium.relax.vasp`` run), otherwise the acoustic branches will not
vanish at Γ.
"""

from __future__ import annotations

from .base import FiniteDisplacementWorkChain
from aiida import orm
from aiida.engine import calcfunction
from aiida.plugins import WorkflowFactory

import numpy as np


class VaspPhonopyWorkChain(FiniteDisplacementWorkChain):
    """Finite-displacement phonons with Vasp forces."""

    backend = "vasp"
    child = WorkflowFactory("vasp.v2.vasp")

    @staticmethod
    def force_inputs(base, supercell):
        """Attach a displaced cell without mutating shared inputs."""
        return dict(base, structure=supercell)

    @staticmethod
    def read_forces(child, supercell):
        """Read forces in eV/Å in displaced-cell order."""
        return _extract_forces(
            misc=child.outputs.misc, n_atoms=orm.Int(len(supercell.sites))
        )


@calcfunction
def _extract_forces(misc, n_atoms):
    """Extract the forces (eV/Å) of a VASP run into an ArrayData.

    aiida-vasp stores the last ionic step's forces in ``misc['forces']``
    (OUTCAR / vasprun.xml ``<varray name="forces">``). A static run
    (``IBRION=-1`` / ``NSW=0``) still writes them, which is what the
    frozen-phonon supercells rely on.
    """
    misc_dict = misc.get_dict()
    forces = misc_dict.get("forces")
    if forces is None:
        raise ValueError(
            "VASP misc output has no 'forces' — the displaced-supercell run "
            "must calculate atomic forces (static run: IBRION=-1, NSW=0, "
            "ISIF=2). Check the INCAR the workflow sent and the retrieved "
            "OUTCAR."
        )
    array = np.asarray(forces, dtype=float)
    expected = int(n_atoms.value)
    if array.ndim != 2 or array.shape != (expected, 3):
        raise ValueError(
            f"VASP forces have shape {array.shape}, expected ({expected}, 3) "
            f"for the supercell with {expected} atoms."
        )
    result = orm.ArrayData()
    result.set_array("forces", array)
    return result
