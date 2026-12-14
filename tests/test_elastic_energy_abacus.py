"""Tests for the ABACUS energy-method elastic workchain.

The workflow itself only submits fixed-lattice SCFs; what has to hold is
that (a) the strain set it is given is rich enough for the least-squares
fit to recover an orthorhombic tensor, and (b) the class is registered
with the inputs the repro scripts pass.
"""

import numpy as np
import pytest

from aiida_uranium_workflow.utils.elastic import (
    COMBINED_STRAIN_MODES,
    fit_elastic_from_energy,
    generate_deformations,
)

#: eV per J — energies are synthesized from a known tensor in GPa.
_EV_PER_J = 1.602176634e-19

NORM = [-0.010, -0.005, 0.005, 0.010]
SHEAR = [-0.010, -0.005, 0.005, 0.010]


def _known_orthorhombic():
    """alpha-U style tensor: C11 != C22 != C33, C12 != C13 != C23."""
    return np.array(
        [
            [230, 130, 110, 0, 0, 0],
            [130, 260, 120, 0, 0, 0],
            [110, 120, 240, 0, 0, 0],
            [0, 0, 0, 70, 0, 0],
            [0, 0, 0, 0, 55, 0],
            [0, 0, 0, 0, 0, 80],
        ],
        dtype=float,
    )


def _strains():
    return np.array(
        [d[0] for d in generate_deformations(NORM, SHEAR, COMBINED_STRAIN_MODES)]
    )


def test_strain_set_matches_the_fleur_run():
    """44 cells: 24 single-mode states plus 5 combined modes x 4 magnitudes.

    The count is what makes "ABACUS vs FLEUR" a same-method comparison, so
    it is pinned here rather than left to the protocol file.
    """
    assert len(_strains()) == 44


def test_44_cells_recover_the_orthorhombic_tensor():
    C = _known_orthorhombic()
    strains = _strains()
    volume = 80.4  # alpha-U equilibrium cell, A^3
    energies = (
        -1000.0
        + volume
        * 1e-30
        / 2
        * np.einsum("ni,ij,nj->n", strains, C * 1e9, strains)
        / _EV_PER_J
    )

    result = fit_elastic_from_energy(strains, energies, volume_ang3=volume)
    tensor = np.array(result["elastic_tensor_gpa"])

    assert result["method"] == "energy"
    for index, expected in enumerate([230, 260, 240, 70, 55, 80]):
        assert tensor[index, index] == pytest.approx(expected, abs=1e-3)
    for (i, j), expected in [((0, 1), 130), ((0, 2), 110), ((1, 2), 120)]:
        assert tensor[i, j] == pytest.approx(expected, abs=1e-3)


def test_entry_point_exposes_the_inputs_the_scripts_pass():
    """A typo in the entry-point name or an input would only show up as a
    submission failure, after the run has been queued."""
    from aiida.plugins import WorkflowFactory

    cls = WorkflowFactory("uranium.elastic_energy.abacus")
    spec = cls.spec()
    for name in ("base", "structure", "norm_strains", "shear_strains",
                 "combined_strains", "allow_missing"):
        assert name in spec.inputs
    assert "output_parameters" in spec.outputs
    assert spec.exit_codes["ERROR_CHILD"].status == 300
    assert spec.exit_codes["ERROR_PARSER"].status == 305
