"""WorkChain-level tests for the defect workflows (stub host/defect children)."""

from __future__ import annotations

pytest_plugins = ["aiida.tools.pytest_fixtures"]

from types import SimpleNamespace

import pytest

from aiida import orm
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager

from aiida_uranium_workflow.workflows.defects.abacus import AbacusDefectsWorkChain
from aiida_uranium_workflow.workflows.defects.fleur import FleurDefectsWorkChain


def _structure():
    from ase.build import bulk

    return orm.StructureData(ase=bulk("U", "bcc", a=3.45))


def _instantiate(aiida_profile_clean, cls, mode="scf", defect=None, base=None,
                 supercell_matrices=None):
    if defect is None:
        defect = {
            "type": "vacancy", "site_index": 0, "element": "U", "label": "vac_U_0",
        }
    kwargs = dict(
        structure=_structure(),
        defect=orm.Dict(dict=defect),
        wf_parameters=orm.Dict(dict={"mode": mode}),
    )
    if supercell_matrices is None:
        kwargs["supercell_matrix"] = orm.List(list=[2, 2, 2])
    elif supercell_matrices != []:
        kwargs["supercell_matrices"] = orm.List(list=supercell_matrices)
    if base is not None:
        kwargs["base"] = base
    runner = get_manager().get_runner()
    return instantiate_process(runner, cls, **kwargs)


def _stub_abacus_child(energy, structure=None):
    outputs = {"misc": SimpleNamespace(get_dict=lambda: {"total_energy": energy})}
    if structure is not None:
        outputs["structure"] = structure
    return SimpleNamespace(is_finished_ok=True, outputs=SimpleNamespace(**outputs))


def _stub_fleur_child(energy_htr):
    return SimpleNamespace(
        is_finished_ok=True,
        outputs=SimpleNamespace(
            output_scf_wc_para=SimpleNamespace(
                get_dict=lambda: {"total_energy": energy_htr}
            )
        ),
    )


def test_generate_structures_abacus(aiida_profile_clean):
    """generate_structures builds an 8-atom host and a 7-atom vacancy."""
    process = _instantiate(aiida_profile_clean, AbacusDefectsWorkChain)
    exit_code = process.generate_structures()
    assert exit_code is None
    assert len(process.ctx.host.sites) == 8
    assert len(process.ctx.defect.sites) == 7
    assert process.ctx.defect_dict["type"] == "vacancy"


def test_abacus_relax_mode_uses_abacus_relax(aiida_profile, aiida_localhost):
    """relax mode must submit ``abacus.relax`` with positions-only
    settings (relax_type='positions', meta_convergence off)."""
    from aiida.plugins import WorkflowFactory

    computer = aiida_localhost
    code = orm.InstalledCode(
        label="defect_relax_test_code",
        computer=computer,
        filepath_executable="/bin/true",
    ).store()
    base = {
        "abacus": {
            "code": code,
            "parameters": orm.Dict(
                dict={"input": {"calculation": "scf", "scf_thr": 1e-7}}
            ),
        }
    }
    process = _instantiate(
        aiida_profile, AbacusDefectsWorkChain, mode="relax",
        defect={
            "type": "interstitial", "element": "U",
            "position": [0.25, 0.25, 0.25], "label": "int_U",
        },
        base=base,
    )

    assert process._wc_cls() is WorkflowFactory("abacus.relax")
    inputs = process._make_calc_inputs(process.inputs.structure, "host")

    assert inputs["relax_settings"].get_dict()["relax_type"] == "positions"
    assert inputs["meta_convergence"].value is False
    # Top-level structure for abacus.relax; the base namespace carries no
    # structure (the plugin's base namespace excludes abacus.structure).
    assert "structure" in inputs
    assert "structure" not in inputs["base"]["abacus"]
    assert (
        inputs["base"]["abacus"]["parameters"].get_dict()["input"]["calculation"]
        == "relax"
    )

    # scf mode still uses abacus.base.
    process_scf = _instantiate(aiida_profile, AbacusDefectsWorkChain, base=base)
    assert process_scf._wc_cls() is WorkflowFactory("abacus.base")


def test_gather_results_abacus_vacancy(aiida_profile_clean):
    """gather_results computes E_f for a vacancy (μ_U = −10 eV)."""
    process = _instantiate(aiida_profile_clean, AbacusDefectsWorkChain)
    process.generate_structures()
    process.ctx.host_0_wc = _stub_abacus_child(-110.0)
    process.ctx.defect_0_wc = _stub_abacus_child(-100.0)

    exit_code = process.gather_results()
    assert exit_code is None, f"gather_results failed: {exit_code}"

    outputs = getattr(process, "_outputs", {})
    para_node = outputs["output_parameters"]
    # The output node must be stored (created by a calcfunction) — a bare
    # orm.Dict built in the WorkChain would be rejected by AiiDA's
    # update_outputs (regression: "tried returning an unstored Data node").
    assert para_node.is_stored
    para = para_node.get_dict()
    # E_f = E_def − E_host × (N_def/N_host) = -100 - (-110)·7/8 = -3.75.
    assert para["formation_energy_ev"] == pytest.approx(-3.75)
    assert para["host_natoms"] == 8
    assert para["defect_natoms"] == 7
    assert para["mode"] == "scf"
    assert "host_structure" in outputs and "defect_structure" in outputs


def test_gather_results_fleur_interstitial(aiida_profile_clean):
    """gather_results computes E_f for an interstitial (FLEUR, Hartree)."""
    process = _instantiate(
        aiida_profile_clean,
        FleurDefectsWorkChain,
        defect={
            "type": "interstitial", "element": "U",
            "position": [0.25, 0.25, 0.25], "label": "int_U",
        },
    )
    process.generate_structures()
    assert len(process.ctx.host.sites) == 8
    assert len(process.ctx.defect.sites) == 9
    # Host E = −110 eV → −110/27.2114 Htr; defect E = −115 eV.
    process.ctx.host_0_wc = _stub_fleur_child(-110.0 / 27.211386245988)
    process.ctx.defect_0_wc = _stub_fleur_child(-115.0 / 27.211386245988)

    exit_code = process.gather_results()
    assert exit_code is None

    outputs = getattr(process, "_outputs", {})
    para_node = outputs["output_parameters"]
    assert para_node.is_stored
    para = para_node.get_dict()
    # E_f = E_def − E_host × (N_def/N_host) = -115 - (-110)·9/8 = +8.75.
    assert para["formation_energy_ev"] == pytest.approx(8.75)
    assert para["host_natoms"] == 8
    assert para["defect_natoms"] == 9


def test_multi_supercell_scan_abacus(aiida_profile_clean):
    """Two supercell matrices in one WorkChain → per-cell formation energies."""
    process = _instantiate(
        aiida_profile_clean,
        AbacusDefectsWorkChain,
        supercell_matrices=[
            [2, 2, 2],
            [3, 3, 3],
        ],
    )
    process.generate_structures()
    assert len(process.ctx.cells) == 2
    assert [c["label"] for c in process.ctx.cells] == ["2x2x2", "3x3x3"]
    assert len(process.ctx.cells[0]["host"].sites) == 8
    assert len(process.ctx.cells[1]["host"].sites) == 27

    # per-cell stub children: host always −1.0 eV/atom, defect −1.0 eV/atom
    # minus a 1 eV penalty ⇒ E_f = −1 − N_host_scale ... use explicit values
    for i, n_host in enumerate((8, 27)):
        setattr(process.ctx, f"host_{i}_wc", _stub_abacus_child(-1.0 * n_host))
        setattr(process.ctx, f"defect_{i}_wc", _stub_abacus_child(-1.0 * (n_host - 1) - 1.0))

    exit_code = process.gather_results()
    assert exit_code is None, f"gather_results failed: {exit_code}"

    para = getattr(process, "_outputs", {})["output_parameters"].get_dict()
    assert para["n_cells"] == 2
    assert [c["label"] for c in para["cells"]] == ["2x2x2", "3x3x3"]
    # E_f = E_defect − E_host × N_defect/N_host
    for cell, n_host in zip(para["cells"], (8, 27)):
        e_host = -1.0 * n_host
        e_def = -1.0 * (n_host - 1) - 1.0
        assert cell["formation_energy_ev"] == pytest.approx(
            e_def - e_host * (n_host - 1) / n_host
        )
    assert para["formation_energies_ev"] == [
        c["formation_energy_ev"] for c in para["cells"]
    ]
    # legacy flat keys are only added for a single cell
    assert "host_natoms" not in para


def test_single_matrix_keeps_flat_output(aiida_profile_clean):
    """The legacy single-matrix preset still yields the flat output keys."""
    process = _instantiate(aiida_profile_clean, AbacusDefectsWorkChain)
    process.generate_structures()
    assert len(process.ctx.cells) == 1
    process.ctx.host_0_wc = _stub_abacus_child(-110.0)
    process.ctx.defect_0_wc = _stub_abacus_child(-100.0)
    assert process.gather_results() is None
    para = getattr(process, "_outputs", {})["output_parameters"].get_dict()
    assert para["host_natoms"] == 8 and para["defect_natoms"] == 7
    assert para["n_cells"] == 1


def _stub_failed_child(pk, exit_status, exit_message="failed"):
    """A finished-but-unsuccessful child (e.g. abacus.base exit 300/401)."""
    return SimpleNamespace(
        pk=pk,
        is_finished_ok=False,
        exit_status=exit_status,
        exit_message=exit_message,
        outputs=SimpleNamespace(),
    )


def test_per_cell_scf_override_lands_in_child(aiida_profile_clean):
    """A per-cell `mixing_ndim` in the protocol reaches the child INPUT.

    The larger supercells need a longer mixing history (measured: 16 for
    249 atoms, 20-24 for 431 atoms), so each cell must be able to override
    the shared SCF base preset.
    """
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    from aiida_uranium_workflow.workflows.defects.abacus import AbacusDefectsWorkChain

    base = {
        "abacus": {
            "code": orm.Str("code"),
            "parameters": orm.Dict(
                dict={"input": {"calculation": "scf", "mixing_ndim": 8}}
            ),
        },
    }
    process = instantiate_process(
        get_manager().get_runner(),
        AbacusDefectsWorkChain,
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": "scf"}),
        supercell_cells=orm.List(
            list=[
                {"matrix": [2, 2, 2], "mixing_ndim": 8},
                {"matrix": [6, 6, 6], "mixing_ndim": 24, "scf_nmax": 250},
            ]
        ),
        base=base,
    )
    process.generate_structures()
    assert [c["scf"] for c in process.ctx.cells] == [
        {"mixing_ndim": 8},
        {"mixing_ndim": 24, "scf_nmax": 250},
    ]

    small = process._make_calc_inputs(
        process.ctx.cells[0]["host"], "host", scf_overrides=process.ctx.cells[0]["scf"]
    )
    large = process._make_calc_inputs(
        process.ctx.cells[1]["host"], "host", scf_overrides=process.ctx.cells[1]["scf"]
    )
    small_in = small["abacus"]["parameters"].get_dict()["input"]
    large_in = large["abacus"]["parameters"].get_dict()["input"]
    assert small_in["mixing_ndim"] == 8
    assert large_in["mixing_ndim"] == 24
    assert large_in["scf_nmax"] == 250
    # the SCF base preset is untouched for the cells that do not override
    assert "scf_nmax" not in small_in
    # and the shared preset node itself is not mutated
    shared = process.inputs.base["abacus"]["parameters"].get_dict()["input"]
    assert shared["mixing_ndim"] == 8
    assert "scf_nmax" not in shared


def test_per_cell_scf_override_rejected_for_fleur(aiida_profile_clean):
    """Per-cell SCF keys are ABACUS INPUT keys — FLEUR must fail loudly."""
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    from aiida_uranium_workflow.workflows.defects.fleur import FleurDefectsWorkChain

    process = instantiate_process(
        get_manager().get_runner(),
        FleurDefectsWorkChain,
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": "scf"}),
        supercell_cells=orm.List(list=[{"matrix": [2, 2, 2], "mixing_ndim": 16}]),
    )
    process.generate_structures()
    with pytest.raises(ValueError, match="ABACUS INPUT keys"):
        process._make_calc_inputs(
            process.ctx.cells[0]["host"], "host", scf_overrides={"mixing_ndim": 16}
        )


def test_child_max_iterations_defaults(aiida_profile, aiida_localhost):
    """SCF legs get 2, the relax leg keeps 0, unless overridden.

    ``max_iterations`` counts *total* iterations, and ``BaseRestartWorkChain``
    aborts once ``ctx.iteration >= max_iterations`` after a run — so ``2``
    means "run once, allow one handler-triggered retry". That retry is what
    lets ``aiida-abacus``'s ``302`` handler raise ``scf_nmax`` instead of
    discarding the remedy (with ``0``/``1`` the remedy is thrown away).

    The relax leg stays at 0: a retry there re-runs the whole relaxation, and
    its dominant failure mode is a wall-time kill. ``abacus.base`` takes the
    port at the top level, while ``abacus.relax`` exposes it as
    ``base.max_iterations``.
    """
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    from aiida_uranium_workflow.workflows.defects.abacus import AbacusDefectsWorkChain

    code = orm.InstalledCode(
        label="defect_maxiter_test_code",
        computer=aiida_localhost,
        filepath_executable="/bin/true",
    ).store()
    base = {
        "abacus": {
            "code": code,
            "parameters": orm.Dict(dict={"input": {"calculation": "scf"}}),
        }
    }
    structure = _structure()
    defect = orm.Dict(
        dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
    )

    def _inputs(mode, **extra):
        proc = instantiate_process(
            get_manager().get_runner(),
            AbacusDefectsWorkChain,
            structure=structure,
            defect=defect,
            wf_parameters=orm.Dict(dict={"mode": mode}),
            base=base,
            **extra,
        )
        return proc._make_calc_inputs(structure, "host")

    # scf mode → top-level port on abacus.base: one automatic retry
    assert _inputs("scf")["max_iterations"].value == 2
    # relax mode → exposed base namespace on abacus.relax: no automatic retry
    assert _inputs("relax")["base"]["max_iterations"].value == 0

    # …and an explicit workflow input overrides it in both modes
    assert _inputs("scf", max_iterations=orm.Int(3))["max_iterations"].value == 3
    assert _inputs("relax", max_iterations=orm.Int(3))["base"][
        "max_iterations"
    ].value == 3


def test_stub_failed_child_helper():
    """Guard the helper used by the partial-failure tests."""
    child = _stub_failed_child(1, 300)
    assert child.is_finished_ok is False and child.exit_status == 300


def test_gather_results_partial_failure(aiida_profile_clean):
    """One failed cell must not throw away the cells that succeeded."""
    process = _instantiate(
        aiida_profile_clean,
        AbacusDefectsWorkChain,
        supercell_matrices=[[2, 2, 2], [3, 3, 3]],
    )
    process.generate_structures()
    # cell 0 fine, cell 1's defect child failed (e.g. SCF did not converge)
    process.ctx.host_0_wc = _stub_abacus_child(-110.0)
    process.ctx.defect_0_wc = _stub_abacus_child(-100.0)
    process.ctx.host_1_wc = _stub_abacus_child(-200.0)
    process.ctx.defect_1_wc = _stub_failed_child(999999, 401, "max iterations exceeded")

    exit_code = process.gather_results()
    assert exit_code is not None and exit_code.status == 310, (
        f"expected PARTIAL (310), got {exit_code}"
    )

    para = getattr(process, "_outputs", {})["output_parameters"].get_dict()
    assert para["status"] == "partial"
    assert para["n_cells"] == 1
    assert para["n_cells_requested"] == 2
    assert para["n_cells_failed"] == 1
    # the surviving cell keeps its formation energy (-100 - (-110)·7/8)
    assert [c["label"] for c in para["cells"]] == ["2x2x2"]
    assert para["cells"][0]["formation_energy_ev"] == pytest.approx(-3.75)
    assert para["formation_energy_ev"] == pytest.approx(-3.75)  # legacy flat keys
    # the failure is traceable from the outputs alone
    assert para["failed_cells"] == ["3x3x3"]
    failure = para["failures"][0]
    assert failure["reason"] == "child_failed"
    assert failure["defect_pk"] == 999999
    assert failure["defect_exit_status"] == 401
    assert failure["host_ok"] is True and failure["defect_ok"] is False
    # legacy structure outputs point at the first *computed* cell
    assert len(getattr(process, "_outputs", {})["host_structure"].sites) == 8


def test_gather_results_all_failed_still_errors(aiida_profile_clean):
    """With no successful cell the WorkChain must still fail (exit 300)."""
    process = _instantiate(aiida_profile_clean, AbacusDefectsWorkChain)
    process.generate_structures()
    process.ctx.host_0_wc = _stub_failed_child(111, 300, "child failed")
    process.ctx.defect_0_wc = _stub_abacus_child(-100.0)

    exit_code = process.gather_results()
    assert exit_code is not None and exit_code.status == 300
    assert "output_parameters" not in getattr(process, "_outputs", {})


def test_gather_results_partial_energy_read_failure(aiida_profile_clean):
    """An unreadable energy skips that cell only (not the whole scan)."""

    def _broken_child():
        return SimpleNamespace(
            is_finished_ok=True,
            outputs=SimpleNamespace(misc=SimpleNamespace(get_dict=lambda: {})),
        )

    process = _instantiate(
        aiida_profile_clean,
        AbacusDefectsWorkChain,
        supercell_matrices=[[2, 2, 2], [3, 3, 3]],
    )
    process.generate_structures()
    process.ctx.host_0_wc = _broken_child()
    process.ctx.defect_0_wc = _stub_abacus_child(-100.0)
    process.ctx.host_1_wc = _stub_abacus_child(-200.0)
    process.ctx.defect_1_wc = _stub_abacus_child(-190.0)

    exit_code = process.gather_results()
    assert exit_code is not None and exit_code.status == 310
    para = getattr(process, "_outputs", {})["output_parameters"].get_dict()
    assert [c["label"] for c in para["cells"]] == ["3x3x3"]
    assert para["failures"][0]["reason"] == "energy_read_failed"
    assert para["failures"][0]["label"] == "2x2x2"


def test_generate_structures_without_matrix(aiida_profile_clean):
    """No supercell matrix → the input structure is the host cell (cloned,
    so the calcfunction output does not create a provenance cycle)."""
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    structure = _structure()
    process = instantiate_process(
        get_manager().get_runner(),
        AbacusDefectsWorkChain,
        structure=structure,
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": "scf"}),
    )
    process.generate_structures()
    assert len(process.ctx.cells) == 1
    cell = process.ctx.cells[0]
    assert cell["label"] == "host_cell"
    assert cell["matrix"] is None
    assert cell["host"].pk != structure.pk  # clone, not the input node
    assert len(cell["host"].sites) == len(structure.sites)
    assert len(cell["defect"].sites) == len(structure.sites) - 1


def test_per_cell_kpoints_applied_to_child(aiida_profile_clean):
    """Each cell's k-mesh ends up in that cell's child inputs."""
    from aiida.plugins import DataFactory

    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    base = {
        "abacus": {
            "code": orm.Str("code"),
            "parameters": orm.Dict(dict={"input": {"calculation": "scf"}}),
        },
        "kpoints": DataFactory("core.array.kpoints")(),
    }
    process = instantiate_process(
        get_manager().get_runner(),
        AbacusDefectsWorkChain,
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": "scf"}),
        supercell_cells=orm.List(
            list=[
                {"matrix": [2, 2, 2], "kpoints_mesh": [7, 7, 7]},
                {"matrix": [3, 3, 3], "kpoints_mesh": [5, 5, 5]},
            ]
        ),
        base=base,
    )
    process.generate_structures()
    assert [c["kpoints_mesh"] for c in process.ctx.cells] == [[7, 7, 7], [5, 5, 5]]
    assert "kpoints" in process.ctx.cells[1]

    inputs0 = process._make_calc_inputs(
        process.ctx.cells[0]["host"], "host_2x2x2", kpoints=process.ctx.cells[0]["kpoints"]
    )
    inputs1 = process._make_calc_inputs(
        process.ctx.cells[1]["host"], "host_3x3x3", kpoints=process.ctx.cells[1]["kpoints"]
    )
    assert inputs0["kpoints"].get_kpoints_mesh()[0] == [7, 7, 7]
    assert inputs1["kpoints"].get_kpoints_mesh()[0] == [5, 5, 5]
    # the cell k-mesh overrides the base k-points
    assert inputs1["kpoints"].uuid != process.inputs.base.kpoints.uuid


# ---------------------------------------------------------------------------
# scf_thr = k × N_atom (opt-in precision switch)
# ---------------------------------------------------------------------------


def _instantiate_thr(mode="scf", *, per_atom=None, cells=None, scf_thr="1e-4"):
    """Instantiate the ABACUS defect WorkChain with a fake single-cell base."""
    kwargs = dict(
        structure=_structure(),  # bcc-U conventional cell → 2 atoms
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": mode}),
        supercell_matrix=orm.List(list=[2, 2, 2]),
        base={
            "abacus": {
                "code": orm.Str("code"),
                "parameters": orm.Dict(
                    dict={"input": {"calculation": "scf", "scf_thr": scf_thr}}
                ),
            },
        },
    )
    if cells is not None:
        kwargs.pop("supercell_matrix")
        kwargs["supercell_cells"] = orm.List(list=cells)
    if per_atom is not None:
        kwargs["scf_thr_per_atom"] = orm.Float(per_atom)
    return instantiate_process(get_manager().get_runner(), AbacusDefectsWorkChain, **kwargs)


def _scf_inputs(inputs, mode="scf"):
    """Pull the ABACUS ``input`` block out of either WorkChain layout."""
    params = inputs["base"]["abacus"]["parameters"] if mode == "relax" else inputs["abacus"]["parameters"]
    return params.get_dict()["input"]


def test_scf_thr_switch_off_by_default(aiida_profile_clean):
    """Without ``scf_thr_per_atom`` the preset's scf_thr is untouched."""
    process = _instantiate_thr()
    process.generate_structures()
    cell = process.ctx.cells[0]
    assert len(cell["host"].sites) == 8  # 2×2×2 of the 1-atom bcc primitive cell
    host_in = _scf_inputs(process._make_calc_inputs(cell["host"], "host"))
    def_in = _scf_inputs(process._make_calc_inputs(cell["defect"], "defect"))
    assert host_in["scf_thr"] == "1e-4"
    assert def_in["scf_thr"] == "1e-4"
    # the report hook returns None → the report prints "—"
    assert process._effective_scf_thr(8) is None


def test_scf_thr_per_atom_scales_with_natoms(aiida_profile_clean):
    """``scf_thr_per_atom = 1e-6`` gives 1e-6 × N_atom for host *and* defect.

    The vacancy removes one atom, so host and defect must differ — that is
    exactly what the report's two scf_thr columns show.
    """
    process = _instantiate_thr(per_atom=1e-6)
    process.generate_structures()
    cell = process.ctx.cells[0]
    host_in = _scf_inputs(process._make_calc_inputs(cell["host"], "host"))
    def_in = _scf_inputs(process._make_calc_inputs(cell["defect"], "defect"))
    assert host_in["scf_thr"] == pytest.approx(8e-6)
    assert def_in["scf_thr"] == pytest.approx(7e-6)
    assert process._effective_scf_thr(len(cell["host"].sites)) == pytest.approx(8e-6)
    assert process._effective_scf_thr(len(cell["defect"].sites)) == pytest.approx(7e-6)


@pytest.mark.parametrize(
    "natoms, expected",
    [
        (16, 1.6e-5),
        (54, 5.4e-5),
        (128, 1.28e-4),
        (250, 2.5e-4),
        (432, 4.32e-4),
        (1024, 1.024e-3),
    ],
)
def test_scf_thr_formula_across_cell_sizes(aiida_profile_clean, natoms, expected):
    """``scf_thr = 1e-6 × N_atom`` across the cell sizes used in practice."""
    process = _instantiate_thr(per_atom=1e-6)
    assert process._effective_scf_thr(natoms) == pytest.approx(expected)


def test_scf_thr_per_atom_respects_per_cell_override(aiida_profile_clean):
    """An explicit per-cell ``scf_thr`` wins over the formula."""
    process = _instantiate_thr(
        per_atom=1e-6, cells=[{"matrix": [2, 2, 2], "scf_thr": 1e-7}]
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    host_in = _scf_inputs(
        process._make_calc_inputs(cell["host"], "host", scf_overrides=cell["scf"])
    )
    assert host_in["scf_thr"] == pytest.approx(1e-7)
    assert process._effective_scf_thr(len(cell["host"].sites), cell["scf"]) == pytest.approx(1e-7)


def test_scf_thr_per_atom_applies_in_relax_mode(aiida_profile_clean):
    """relax mode shares the same ABACUS ``input`` block → same scaling."""
    process = _instantiate_thr(mode="relax", per_atom=1e-6)
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["host"], "host")
    assert "base" in inputs  # abacus.relax layout
    pinput = _scf_inputs(inputs, mode="relax")
    assert pinput["scf_thr"] == pytest.approx(8e-6)
    assert pinput["calculation"] == "relax"


def test_scf_thr_per_atom_not_an_abacus_keyword(aiida_profile_clean):
    """The switch is a WorkChain input — it must never reach the INPUT block."""
    process = _instantiate_thr(per_atom=1e-6)
    process.generate_structures()
    cell = process.ctx.cells[0]
    pinput = _scf_inputs(process._make_calc_inputs(cell["host"], "host"))
    assert "scf_thr_per_atom" not in pinput
    # and the shared preset node is not mutated
    shared = process.inputs.base["abacus"]["parameters"].get_dict()["input"]
    assert shared["scf_thr"] == "1e-4"


# ---------------------------------------------------------------------------
# host leg runs SCF even in relax mode (the perfect cell has nothing to relax)
# ---------------------------------------------------------------------------


def _relax_base(code="code"):
    return {
        "abacus": {
            "code": orm.Str(code),
            "parameters": orm.Dict(dict={"input": {"calculation": "scf"}}),
        }
    }


def test_modes_host_is_scf_in_relax_mode(aiida_profile_clean):
    """relax mode → host SCF + defect relax; scf mode → both SCF."""
    from aiida.plugins import WorkflowFactory

    relax = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    assert relax._modes() == ("scf", "relax")
    assert relax._wc_cls("scf") is WorkflowFactory("abacus.base")
    assert relax._wc_cls("relax") is WorkflowFactory("abacus.relax")
    # no argument keeps the historical meaning (workflow-wide mode)
    assert relax._wc_cls() is WorkflowFactory("abacus.relax")

    scf = _instantiate(aiida_profile_clean, AbacusDefectsWorkChain, base=_relax_base())
    assert scf._modes() == ("scf", "scf")
    assert scf._wc_cls("scf") is WorkflowFactory("abacus.base")


def test_host_calc_inputs_are_scf_in_relax_mode(aiida_profile_clean):
    """The host child gets a plain SCF input block (no relax_settings)."""
    process = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    process.generate_structures()
    cell = process.ctx.cells[0]

    host_inputs = process._make_calc_inputs(
        cell["host"], "host_host_cell", mode="scf"
    )
    assert "relax_settings" not in host_inputs
    assert "structure" in host_inputs["abacus"]  # abacus.base layout
    assert host_inputs["abacus"]["parameters"].get_dict()["input"]["calculation"] == "scf"

    defect_inputs = process._make_calc_inputs(
        cell["defect"], "defect_host_cell", mode="relax",
        defect_center=None,
    )
    assert defect_inputs["base"]["abacus"]["parameters"].get_dict()["input"][
        "calculation"
    ] == "relax"
    assert "relax_settings" in defect_inputs


def test_gather_results_records_per_leg_mode(aiida_profile_clean):
    """output_parameters carries host_mode/defect_mode for the report."""
    process = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    process.generate_structures()
    process.ctx.host_0_wc = _stub_abacus_child(-100.0)
    process.ctx.defect_0_wc = _stub_abacus_child(
        -90.0, structure=process.ctx.defect
    )
    assert process.gather_results() is None
    out = process._outputs["output_parameters"].get_dict()
    assert out["mode"] == "relax"
    assert out["host_mode"] == "scf"
    assert out["defect_mode"] == "relax"
    assert out["cells"][0]["host_mode"] == "scf"
    assert out["cells"][0]["defect_mode"] == "relax"


def test_gather_results_relax_outputs_relaxed_structure(aiida_profile_clean):
    """Relax mode exposes the defect child's relaxed structure, not the seed."""
    process = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    process.generate_structures()
    initial = process.ctx.defect
    relaxed = orm.StructureData(cell=initial.cell)
    for i, site in enumerate(initial.sites):
        position = list(site.position)
        if i == 0:
            position[0] += 0.05
        relaxed.append_atom(
            symbols=initial.get_kind(site.kind_name).symbol,
            name=site.kind_name,
            position=position,
        )
    relaxed.store()
    process.ctx.host_0_wc = _stub_abacus_child(-100.0)
    process.ctx.defect_0_wc = _stub_abacus_child(-90.0, structure=relaxed)
    assert process.gather_results() is None
    assert process._outputs["defect_structure"].uuid == relaxed.uuid
    assert process._outputs["defect_structure"].uuid != initial.uuid


def test_gather_results_relax_requires_child_structure(aiida_profile_clean):
    """A relax child without a structure output fails the cell loudly."""
    process = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    process.generate_structures()
    process.ctx.host_0_wc = _stub_abacus_child(-100.0)
    process.ctx.defect_0_wc = _stub_abacus_child(-90.0)
    exit_code = process.gather_results()
    assert exit_code is not None and exit_code.status == 300


def test_relaxed_structure_hook_supports_fleur(aiida_profile_clean):
    """FLEUR's relax WorkChain names the relaxed output optimized_structure."""
    process = _instantiate(
        aiida_profile_clean, FleurDefectsWorkChain, mode="relax",
        defect={
            "type": "interstitial", "element": "U",
            "position": [0.25, 0.25, 0.25], "label": "int_U",
        },
    )
    structure = _structure().store()
    child = SimpleNamespace(
        outputs=SimpleNamespace(optimized_structure=structure)
    )
    assert process._relaxed_structure(child) is structure


def test_fleur_modes_host_is_scf_in_relax_mode(aiida_profile_clean):
    """The same host-SCF rule applies to the FLEUR backend."""
    from aiida.plugins import WorkflowFactory

    process = _instantiate(
        aiida_profile_clean, FleurDefectsWorkChain, mode="relax",
        defect={
            "type": "interstitial", "element": "U",
            "position": [0.25, 0.25, 0.25], "label": "int_U",
        },
    )
    assert process._modes() == ("scf", "relax")
    assert process._wc_cls("scf") is WorkflowFactory("fleur.scf")
    assert process._wc_cls("relax") is WorkflowFactory("fleur.relax")


# ---------------------------------------------------------------------------
# ``relax`` block: cheap SCF for the relax leg, host-consistent final SCF
# ---------------------------------------------------------------------------


def _instantiate_relax_block(relax_block, mode="relax", base=None, relax_settings=None):
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager

    kwargs = dict(
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": mode}),
        supercell_matrix=orm.List(list=[2, 2, 2]),
        base=base or _relax_base(),
        relax=orm.Dict(dict=relax_block),
    )
    if relax_settings is not None:
        kwargs["relax_settings"] = orm.Dict(dict=relax_settings)
    return instantiate_process(
        get_manager().get_runner(), AbacusDefectsWorkChain, **kwargs
    )


def _preset_base(scf_thr="1e-6", mesh=(4, 4, 4)):
    """Base with a production-looking preset and a k-mesh."""
    from aiida.plugins import DataFactory

    kpoints = DataFactory("core.array.kpoints")()
    kpoints.set_kpoints_mesh(list(mesh))
    return {
        "abacus": {
            "code": orm.Str("code"),
            "parameters": orm.Dict(
                dict={"input": {"calculation": "scf", "scf_thr": scf_thr}}
            ),
        },
        "kpoints": kpoints,
    }


def test_relax_block_absent_keeps_old_behaviour(aiida_profile_clean):
    """Without the block: one relax run with the preset, no final SCF."""
    process = _instantiate(
        aiida_profile_clean, AbacusDefectsWorkChain, mode="relax",
        base=_relax_base(),
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")
    assert "base_final_scf" not in inputs
    relax = inputs["base"]["abacus"]["parameters"].get_dict()["input"]
    assert relax["calculation"] == "relax"


def test_relax_block_overrides_only_the_relax_leg(aiida_profile_clean):
    """``relax.parameters`` cheapen the relax run; the final SCF keeps the preset."""
    base = _preset_base(scf_thr="1e-6", mesh=(4, 4, 4))
    process = _instantiate_relax_block(
        {"parameters": {"scf_thr": "1e-4", "scf_nmax": 250}}, base=base
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")

    assert "base_final_scf" in inputs
    relax = inputs["base"]["abacus"]["parameters"].get_dict()["input"]
    final = inputs["base_final_scf"]["abacus"]["parameters"].get_dict()["input"]
    # relax leg: cheap override, still a relax run
    assert relax["scf_thr"] == "1e-4"
    assert relax["scf_nmax"] == 250
    assert relax["calculation"] == "relax"
    # final SCF: the untouched preset == what the host SCF runs
    assert final["scf_thr"] == "1e-6"
    assert final["calculation"] == "scf"
    assert "scf_nmax" not in final
    # shared plumbing
    assert inputs["base_final_scf"]["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]
    # the final SCF keeps the plugin's 302 handler alive (2 = run + 1 retry);
    # the relax leg stays at 0 (no automatic re-relaxation)
    assert inputs["base_final_scf"]["max_iterations"].value == 2
    assert inputs["base"]["max_iterations"].value == 0
    assert "code" in inputs["base_final_scf"]["abacus"]


def test_relax_block_kpoints_mesh_applies_to_relax_only(aiida_profile_clean):
    """A coarse mesh in the block is used by the relax run; the final SCF keeps
    the production mesh (host consistency)."""
    base = _preset_base(scf_thr="1e-6", mesh=(4, 4, 4))
    process = _instantiate_relax_block(
        {"parameters": {"scf_thr": "1e-4"}, "kpoints_mesh": [2, 2, 2]}, base=base
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")

    assert inputs["base"]["kpoints"].get_kpoints_mesh()[0] == [2, 2, 2]
    assert inputs["base_final_scf"]["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]


def test_relax_block_ignored_in_scf_mode(aiida_profile_clean):
    """In scf mode the leg is already a plain SCF — the block is ignored."""
    process = _instantiate_relax_block(
        {"parameters": {"scf_thr": "1e-4"}}, mode="scf", base=_relax_base()
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["host"], "host_cell", mode="scf")
    assert "base_final_scf" not in inputs
    assert "abacus" in inputs  # plain abacus.base layout


def test_relax_block_rejects_unknown_keys(aiida_profile_clean):
    process = _instantiate_relax_block({"parameters": {}, "kpoints": [2, 2, 2]})
    process.generate_structures()
    cell = process.ctx.cells[0]
    with pytest.raises(ValueError, match="unknown 'relax' keys"):
        process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")


def test_final_scf_inputs_pass_abacus_relax_spec(aiida_profile, aiida_localhost):
    """The generated ``base_final_scf`` namespace is accepted by abacus.relax.

    This pins the port names / required inputs of the plugin's second base
    namespace — a typo there would only show up after a full relax finished,
    i.e. hours of supercell time later.
    """
    from aiida.engine.utils import instantiate_process
    from aiida.manage.manager import get_manager
    from aiida.plugins import WorkflowFactory

    code = orm.InstalledCode(
        label="final_scf_spec_code",
        computer=aiida_localhost,
        filepath_executable="/bin/true",
    ).store()
    options = {
        "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
        "withmpi": False,
        "max_wallclock_seconds": 600,
    }
    base = {
        "abacus": {
            "code": code,
            "parameters": orm.Dict(
                dict={"input": {"calculation": "scf", "scf_thr": "1e-4"}}
            ),
            "metadata": {"options": options},
        },
        # no ``pseudo_family``: the port is optional and a dummy family
        # group would not exist in the test profile (it is validated).
    }
    process = instantiate_process(
        get_manager().get_runner(),
        AbacusDefectsWorkChain,
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": "relax"}),
        supercell_matrix=orm.List(list=[2, 2, 2]),
        base=base,
        relax=orm.Dict(
            dict={"parameters": {"scf_thr": "1e-4"}, "kpoints_mesh": [2, 2, 2]}
        ),
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")

    relax_spec = WorkflowFactory("abacus.relax").spec().inputs
    assert "base_final_scf" in relax_spec
    err = relax_spec.validate(dict(inputs))
    assert err is None, f"abacus.relax rejected the inputs: {err}"


# ---------------------------------------------------------------------------
# verify_forces / verify_stress: check the relaxed geometry at final-SCF params
# ---------------------------------------------------------------------------


def test_verify_forces_sets_cal_force_on_final_scf_only(aiida_profile_clean):
    """``verify_forces`` → ``cal_force 1`` on the final SCF, not on the relax."""
    process = _instantiate_relax_block(
        {"parameters": {"scf_thr": "1e-4"}, "verify_forces": True},
        base=_preset_base(),
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")

    final = inputs["base_final_scf"]["abacus"]["parameters"].get_dict()["input"]
    relax = inputs["base"]["abacus"]["parameters"].get_dict()["input"]
    assert final["cal_force"] == 1
    assert final["calculation"] == "scf"
    assert "cal_force" not in relax
    assert "cal_stress" not in final


def test_verify_stress_sets_cal_stress(aiida_profile_clean):
    process = _instantiate_relax_block(
        {"parameters": {}, "verify_forces": True, "verify_stress": True},
        base=_preset_base(),
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    final = process._make_calc_inputs(
        cell["defect"], "defect_cell", mode="relax"
    )["base_final_scf"]["abacus"]["parameters"].get_dict()["input"]
    assert final["cal_force"] == 1
    assert final["cal_stress"] == 1


def _stub_child_with_forces(energy, forces=None, stress=None, structure=None):
    data = {"total_energy": energy}
    if forces is not None:
        data["final_forces"] = forces
    if stress is not None:
        data["final_stress"] = stress
    outputs = {"misc": SimpleNamespace(get_dict=lambda: data)}
    if structure is not None:
        outputs["structure"] = structure
    return SimpleNamespace(is_finished_ok=True, outputs=SimpleNamespace(**outputs))


def test_read_force_metrics(aiida_profile_clean):
    """Max |F| (eV/Å) and max |stress| (kBar) from the final SCF's misc."""
    process = _instantiate_relax_block({"parameters": {}, "verify_forces": True})
    child = _stub_child_with_forces(
        -100.0,
        forces=[[0.0, 0.0, 0.0], [0.06, -0.08, 0.0], [1.0, 0.0, 0.0]],
        stress=[[1.0, 2.0, 0.0, 0.0, 0.0, 0.0]],
    )
    metrics = process._read_force_metrics(child)
    assert metrics["max_force_ev_perA"] == pytest.approx(1.0)
    assert metrics["max_stress_kbar"] == pytest.approx(2.0)
    # no forces/stress computed → empty
    assert process._read_force_metrics(_stub_abacus_child(-1.0)) == {}


def test_gather_results_records_force_check(aiida_profile_clean):
    """The per-cell output carries the verification verdict."""
    process = _instantiate_relax_block(
        {"parameters": {}, "verify_forces": True},
        base=_relax_base(),
        relax_settings={"force_cutoff": 0.05, "stress_cutoff": 1.0},
    )
    process.generate_structures()
    process.ctx.host_0_wc = _stub_abacus_child(-100.0)
    process.ctx.defect_0_wc = _stub_child_with_forces(
        -90.0, forces=[[0.0, 0.0, 0.2]], structure=process.ctx.defect
    )
    assert process.gather_results() is None
    out = process._outputs["output_parameters"].get_dict()
    cell = out["cells"][0]
    assert cell["final_max_force_ev_perA"] == pytest.approx(0.2)
    assert cell["force_cutoff_ev_perA"] == pytest.approx(0.05)
    assert cell["force_check_passed"] is False


def test_gather_results_force_check_passes(aiida_profile_clean):
    process = _instantiate_relax_block(
        {"parameters": {}, "verify_forces": True},
        base=_relax_base(),
        relax_settings={"force_cutoff": 0.1},
    )
    process.generate_structures()
    process.ctx.host_0_wc = _stub_abacus_child(-100.0)
    process.ctx.defect_0_wc = _stub_child_with_forces(
        -90.0, forces=[[0.0, 0.02, 0.03]], structure=process.ctx.defect
    )
    assert process.gather_results() is None
    cell = process._outputs["output_parameters"].get_dict()["cells"][0]
    assert cell["force_check_passed"] is True


def test_read_force_metrics_movable_mask(aiida_profile_clean):
    """Frozen atoms keep their constraint forces — only movable ones count."""
    process = _instantiate_relax_block({"parameters": {}, "verify_forces": True})
    child = _stub_child_with_forces(
        -100.0,
        forces=[[0.0, 0.0, 0.9], [0.0, 0.02, 0.0], [0.0, 0.0, 0.03]],
    )
    # atom 0 is frozen by the selective relaxation
    metrics = process._read_force_metrics(child, [False, True, True])
    assert metrics["max_force_ev_perA"] == pytest.approx(0.03)
    # without a mask every atom counts
    assert process._read_force_metrics(child)["max_force_ev_perA"] == pytest.approx(0.9)


def test_read_force_metrics_reports_component_too(aiida_profile_clean):
    """ABACUS's relax criterion is the largest COMPONENT, ours is the norm.

    Both numbers are reported so a "converged in ABACUS but 0.126 here"
    discrepancy can be attributed to the criterion or to the parameters.
    """
    process = _instantiate_relax_block({"parameters": {}, "verify_forces": True})
    child = _stub_child_with_forces(
        -100.0, forces=[[0.07, 0.07, 0.07], [0.0, 0.0, 0.0]]
    )
    metrics = process._read_force_metrics(child)
    assert metrics["max_force_ev_perA"] == pytest.approx(0.07 * 3**0.5, rel=1e-9)
    assert metrics["max_force_component_ev_perA"] == pytest.approx(0.07)
