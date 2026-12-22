"""Regression tests for shared scan ordering and partial job failures."""

from io import StringIO
from types import SimpleNamespace as NS
import pytest

from aiida import orm
from aiida_uranium_workflow.workflows.scan import (
    convergence_grid,
    gather_scan,
    smear_report,
)
from aiida_uranium_workflow.workflows.smear.vasp import _entropy

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def test_missing_config_does_not_shift_labels(aiida_profile_clean):
    result = {}
    child = NS(pk=3, is_finished_ok=True)
    process = NS(
        ctx=NS(last=child),
        exit_codes=NS(ERROR_CHILD=300),
        out=lambda key, value: result.update(value),
    )
    code = gather_scan(
        process,
        ["first", "last"],
        lambda **kw: kw,
        configs=[{"label": "a"}, {"label": "b"}],
    )
    assert code == 300
    assert result["child_pks"].get_list() == [3]
    assert result["magmom_configs"].get_list() == [{"label": "b"}]


def test_backend_sweep_order(aiida_profile_clean):
    k = orm.List(list=[0.1, 0.2])
    cuts = orm.List(list=[40, 60])
    inputs = NS(
        kpoints_distance_list=k,
        kpoints_spacing_list=k,
        ecutwfc_list=cuts,
        encut_list=cuts,
    )
    assert convergence_grid(inputs, "abacus") == (
        "distance",
        [(40, 0.1), (40, 0.2), (60, 0.1), (60, 0.2)],
    )
    assert convergence_grid(inputs, "vasp") == (
        "spacing",
        [(0.1, 40), (0.1, 60), (0.2, 40), (0.2, 60)],
    )


def test_entropy_never_uses_previous_child_atom_count(monkeypatch):
    def summary(child, backend):
        if child.pk == 2:
            raise ValueError("missing misc")
        return dict(natoms=4, time_s=1.0, energy_ev=-1.0, scf_steps=3)

    monkeypatch.setattr("aiida_uranium_workflow.utils.parsers.fetch_summary", summary)

    def child(pk):
        params = NS(get_dict=lambda: dict(incar=dict(ismear=1, sigma=pk / 10)))
        return NS(
            pk=pk,
            inputs=NS(parameters=params),
            outputs=NS(retrieved=None),
            exit_status=0,
            is_finished_ok=True,
        )

    result = smear_report([child(1), child(2)], "vasp", lambda _: 0.04)
    assert result["eentropy_per_atom"] == {"smear_1_sigma_0_1": 0.01}
    assert result["eentropy"]["smear_1_sigma_0_2"] == 0.04


def test_vasp_final_entropy():
    steps = "".join(
        f'<scstep><energy><i name="eentropy">{value}</i></energy></scstep>'
        for value in (0.2, -0.01)
    )
    xml = f"<modeling><calculation>{steps}</calculation></modeling>"
    assert _entropy(NS(open=lambda _: StringIO(xml))) == pytest.approx(-0.01)
