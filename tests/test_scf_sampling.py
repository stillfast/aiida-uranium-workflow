"""Public AiiDA sampling ports for SCF and relaxation."""

import pytest
from aiida_uranium_workflow.input_builders.base_workchain import (
    abacus_sampling,
    sampling_inputs,
)

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def test_abacus_sampling(aiida_profile_clean):
    entry = dict(kpoints_distance=0.15, kpoints_mesh=[4, 4, 6], pseudo_family="test")
    inputs = abacus_sampling(entry)
    assert inputs["kpoints_distance"].value == pytest.approx(0.15)
    assert "kpoints" not in inputs
    assert inputs["pseudo_family"].value == "test"


def test_fixed_mesh(aiida_profile_clean):
    inputs = sampling_inputs({"kpoints_mesh": [4, 4, 6]}, "kpoints_spacing")
    mesh, offset = inputs["kpoints"].get_kpoints_mesh()
    assert list(mesh) == [4, 4, 6]
    assert offset == pytest.approx([0, 0, 0])
    assert sampling_inputs({}, "kpoints_spacing") == {}
