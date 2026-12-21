"""No AiiDA profile needed for these tests."""

import pytest
from aiida_uranium_workflow.utils.cell_metrics import ionic_component, scaled_threshold


def test_component_ignores_constrained_axes_and_vector_norm():
    assert ionic_component([[0.08, -0.09, 0.9]], [[1, 1, 0]]) == pytest.approx(0.09)
    with pytest.raises(ValueError):
        ionic_component([[0.1, 0, 0]], [[1, 1, 1], [0, 0, 0]])


def test_threshold_precedence():
    assert scaled_threshold(None, 64) is None
    assert scaled_threshold(1e-7, 6912) == pytest.approx(0.0006912)
    assert scaled_threshold(1e-7, 64, {"scf_thr": "1e-6"}) == pytest.approx(1e-6)


def test_formation_energy_links_final_scf_nodes(aiida_profile_clean):
    from aiida_uranium_workflow.workflows.defects.base import _summarize_defect_cells_cf

    from aiida import orm

    host = orm.Dict(dict={"total_energy": -40.0})
    vacancy = orm.Dict(dict={"total_energy": -28.0})
    result = _summarize_defect_cells_cf(
        orm.Dict(
            dict={
                "cells": [
                    dict(
                        host_natoms=4,
                        defect_natoms=3,
                        energy_host_ev=-40.0,
                        energy_defect_ev=-28.0,
                    )
                ]
            }
        ),
        host_0=host,
        defect_0=vacancy,
    )
    assert result.get_dict()["formation_energy_ev"] == pytest.approx(2.0)
    assert result.creator.inputs.host_0.uuid == host.uuid
    assert result.creator.inputs.defect_0.uuid == vacancy.uuid


def test_supercell_provenance(aiida_profile_clean):
    from aiida_uranium_workflow.workflows.supercell.abacus import (
        _collect_supercell_results,
    )

    from aiida import orm

    misc = orm.Dict(dict={"total_energy": -15.0})
    result = _collect_supercell_results(
        orm.Dict(dict={"cells": [{"energy": -15.0}]}), scf_0=misc
    )
    assert result.creator.inputs.scf_0.uuid == misc.uuid
