"""FLEUR phonon WorkChain (frozen-phonon, phonopy post-processing).

Computes the phonon band structure and DOS of a structure with the
finite-displacement method, using FLEUR forces:

1. ``prepare`` — build the phonopy ``PreProcessData`` (supercell matrix,
   primitive-cell reduction, displacement generation).
2. ``run_supercells`` — submit one ``FleurScfWorkChain`` per displaced
   supercell. The SCF runs in **density** mode with the geometry
   optimisation switched on explicitly (``l_f="T"`` via an inpxml
   change): FLEUR computes atomic forces only when the geometry
   optimisation is active (fleur.md §4.5: "all force contributions are
   only calculated if a structural optimization of the atom positions is
   activated"), and aiida-fleur exposes them per SCF iteration in
   ``out.xml`` as ``output_parameters['force_atoms']`` (per atom
   ``[fx, fy, fz]`` in Htr/bohr).

   aiida-fleur's ``mode='force'`` is *not* used here: it declares
   convergence only once the underlying run produced a ``relax.xml``
   (relax_parameters), which a fixed-lattice run (``qfix``) never
   writes — it would spin until ``fleur_runmax`` and exit 362. Density
   mode converges the SCF and returns, and the forces are already in
   ``force_atoms``.

   Because FLEUR only reports forces for the *representative* atom of
   each symmetry group (``totalForcesOnRepresentativeAtoms``), every
   displaced supercell is first passed through ``_break_fleur_symmetry``:
   each atom receives its own species (fractional atomic number, e.g.
   ``92.1``, ``92.2``, ..., fleur.md §3.6), so the input generator builds
   one atom group per atom and only the identity symmetry operation
   survives (P1). Otherwise a symmetry-reduced supercell yields fewer
   force rows than atoms and phonopy fails with "Shape mismatch between
   displacements and forces".
3. ``inspect_forces`` — fail fast if any SCF child failed.
4. ``run_phonopy`` — collect the per-supercell forces (converted to
   eV/Å) into a ``PhonopyData`` and submit the ``phonopy.phonopy``
   CalcJob that fits the force constants and computes bands / DOS.
5. ``gather_results`` — forward the phonopy outputs (``phonon_bands``,
   ``total_phonon_dos``, ``force_constants``, ``phonopy_data``) and a
   ``output_parameters`` summary.

The FLEUR SCF base (``base`` namespace) is assembled by
:class:`aiida_uranium_workflow.input_builders.phonopy.fleur.FleurPhonopyAdapter`
from ``parameters/fleur/scf.yml`` (its ``wf_parameters`` keep density
mode and gain an ``l_f`` inpxml change so each displaced supercell
returns atomic forces); the phonopy-specific settings come from
``parameters/phonopy.yml``.
"""

from __future__ import annotations

from .base import FiniteDisplacementWorkChain
from aiida import orm
from aiida.engine import calcfunction
from aiida.plugins import WorkflowFactory

import numpy as np

HA_TO_EV = 27.211386245988
#: Å per Bohr.
BOHR_TO_ANG = 0.529177210903
#: eV/Å per Htr/bohr (FLEUR forces in relax.xml are Htr/bohr).
HTR_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG


class FleurPhonopyWorkChain(FiniteDisplacementWorkChain):
    """Finite-displacement phonons with Fleur forces."""

    backend = "fleur"
    child = WorkflowFactory("fleur.scf")

    @staticmethod
    def force_inputs(base, supercell):
        """Attach a displaced cell without mutating shared inputs."""
        keys = (
            "fleur",
            "wf_parameters",
            "calc_parameters",
            "inpgen",
            "options",
            "options_inpgen",
        )
        return dict(
            structure=_break_fleur_symmetry(structure=supercell),
            **{key: base[key] for key in keys if key in base},
        )

    @staticmethod
    def read_forces(child, supercell):
        """Read forces in eV/Å in displaced-cell order."""
        return _extract_fleur_forces(
            output_parameters=child.outputs.last_calc.output_parameters
        )


@calcfunction
def _break_fleur_symmetry(structure):
    """Return a copy of the structure with a distinct kind per atom (P1).

    FLEUR groups symmetry-equivalent atoms into atom groups and writes
    the forces only for the *representative* atom of each group (out.xml
    ``totalForcesOnRepresentativeAtoms``, see fleur.md §3.6). A
    symmetry-reduced supercell therefore yields fewer force rows than
    atoms and phonopy fails with "Shape mismatch between displacements
    and forces".

    Phonopy needs the forces of every atom of each displaced supercell,
    so the FLEUR symmetry has to be broken. The documented way to make
    all atoms of the same element inequivalent is to give them different
    species via fractional atomic numbers (e.g. ``92.1``, ``92.2``, ...):
    the input generator then creates one atom group per atom and only the
    identity symmetry operation survives (P1). The atom order is
    preserved, so the returned force rows still match the phonopy
    supercell order.
    """
    new = orm.StructureData(cell=structure.cell)
    new.pbc = structure.pbc
    for i, site in enumerate(structure.sites, start=1):
        symbol = structure.get_kind(site.kind_name).symbol
        new.append_atom(
            position=site.position,
            symbols=[symbol],
            name=f"{symbol}{i}",
        )
    return new


def _parse_force_atoms(last_iter):
    """Adaptively parse one ``force_atoms`` iteration into an (n, 3) array.

    Accepts the common layouts seen from masci-tools / older FLEUR output:
    ``[(atomType, [fx, fy, fz]), ...]``, ``[[fx, fy, fz], ...]``,
    ``[atomType, [fx, fy, fz], atomType, ...]`` (flat alternating) and
    ``[atomType, fx, fy, fz]`` rows. Integer entries (atom-type markers)
    are skipped.
    """
    rows = []
    for entry in last_iter:
        if not isinstance(entry, (list, tuple)):
            continue  # flat atom-type marker
        if (
            len(entry) == 2
            and isinstance(entry[1], (list, tuple))
            and len(entry[1]) >= 3
        ):
            rows.append(entry[1][:3])  # (atomType, [fx, fy, fz])
        elif len(entry) == 3:
            rows.append(entry)  # [fx, fy, fz]
        elif len(entry) >= 4:
            rows.append(entry[1:4])  # [atomType, fx, fy, fz, ...]
        else:
            raise ValueError(
                f"unexpected force_atoms[-1] entry {entry!r} "
                f"(type {type(entry).__name__}, len {len(entry)})"
            )
    if not rows:
        raise ValueError("force_atoms[-1] contains no force entries")
    return np.asarray(rows, dtype=float)


@calcfunction
def _extract_fleur_forces(output_parameters):
    """Extract the forces (eV/Å) from a FLEUR calculation's ``output_parameters``.

    The FleurCalculation parser runs ``outxml_parser`` over ``out.xml`` and
    stores the result as ``output_parameters``; its ``force_atoms`` entry is
    per SCF iteration the per-atom forces (Htr/bohr — FLEUR's
    ``totalForcesOnRepresentativeAtoms``; with the symmetry broken these are
    all atoms). The last iteration's forces are converted to eV/Å and stored
    as an ArrayData ``forces`` array.

    .. note::
        ``relax.xml``'s ``posforces`` (a previous data source) only tracks
        the *representative* atoms of each symmetry group, so its atom count
        can be smaller than the supercell — phonopy then fails with a
        "Shape mismatch between displacements and forces".
    """
    para = output_parameters.get_dict()
    force_atoms = para.get("force_atoms")
    if not force_atoms:
        raise ValueError(
            "FLEUR output_parameters has no 'force_atoms' — make sure the "
            "SCF runs in 'force' mode (l_f=True, see fleur.md §4.5)."
        )
    forces = _parse_force_atoms(force_atoms[-1])
    forces = forces * HTR_PER_BOHR_TO_EV_PER_ANG  # Htr/bohr → eV/Å

    array = orm.ArrayData()
    array.set_array("forces", forces)
    return array
