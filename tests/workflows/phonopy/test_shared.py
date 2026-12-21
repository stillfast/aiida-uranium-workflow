"""Regression tests for displacement inputs and provenance-linked summaries."""

from aiida import orm
from aiida_uranium_workflow.workflows.banddos.fleur import _combine_outputs
from aiida_uranium_workflow.workflows.phonopy.abacus import AbacusPhonopyWorkChain
from aiida_uranium_workflow.workflows.phonopy.base import _summarize

import numpy as np
import pytest

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def test_abacus_displacements_do_not_share_structure():
    base = {"abacus": {"code": "code"}}
    inputs = [AbacusPhonopyWorkChain.force_inputs(base, i) for i in range(2)]
    assert [item["abacus"]["structure"] for item in inputs] == [0, 1]
    assert "structure" not in base["abacus"]


def test_summary_links_and_signed_frequencies(aiida_profile_clean):
    bands = orm.BandsData()
    bands.set_kpoints(np.zeros((1, 3)))
    bands.set_bands(np.array([[-2.5, 0.0, 3.0]]), units="THz")
    result = _summarize(
        preprocess_data=orm.Dict(dict={}),
        bands=bands,
        phonopy_parameters=orm.Dict(dict={"band": "auto"}),
        metadata_dict=orm.Dict(dict={"backend": "abacus", "n_supercells": 1}),
    )
    assert result.creator.inputs.bands.uuid == bands.uuid
    assert result["frequency_min_thz"] == pytest.approx(-2.5)
    assert result["n_imaginary_modes"] == 1
    assert result["backend"] == "abacus"


def test_fleur_fermi_reference(aiida_profile_clean):
    result = _combine_outputs(
        orm.Dict(dict={"fermi_energy_scf": 0.5, "fermi_energy_band": 1.0}),
        orm.Dict(
            dict={
                "fermi_energy_scf": None,
                "fermi_energy_band": 2.0,
                "fermi_energy_units": "eV",
            }
        ),
        1,
        2,
        "band-id",
        "dos-id",
    )
    assert result["fermi_level_band"] == pytest.approx(13.60569312)
    assert result["fermi_level_dos"] == pytest.approx(2.0)
    assert result["dos_run_uuid"] == "dos-id"
