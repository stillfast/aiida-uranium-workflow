"""WorkChain-level tests for the VASP defect backend."""

from __future__ import annotations

pytest_plugins = ["aiida.tools.pytest_fixtures"]

from types import SimpleNamespace

import pytest

from aiida import orm
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
from aiida.plugins import WorkflowFactory

from aiida_uranium_workflow.workflows.defects.vasp import (
    VaspDefectRelaxWorkChain,
    VaspDefectsWorkChain,
)


def _structure():
    from ase.build import bulk

    return orm.StructureData(ase=bulk("U", "bcc", a=3.45))


def _vasp_base(kpoints_mesh=(4, 4, 4), code=None):
    ns = {
        "abacus": None,  # placeholder removed below
    }
    ns = {}
    if code is not None:
        ns["code"] = code
    ns["parameters"] = orm.Dict(
        dict={"incar": {"encut": 400, "ediff": "1e-6", "ismear": 1}}
    )
    ns["potential_family"] = orm.Str("PBE")
    ns["potential_mapping"] = orm.Dict(dict={"U": "U"})
    ns["max_iterations"] = orm.Int(0)
    ns["clean_workdir"] = orm.Bool(False)
    ns["kpoints"] = None
    from aiida.plugins import DataFactory

    kpoints = DataFactory("core.array.kpoints")()
    kpoints.set_kpoints_mesh(list(kpoints_mesh))
    ns["kpoints"] = kpoints
    return {"vasp": ns}


def _instantiate(cls, mode="scf", base=None, relax=None, relax_settings=None,
                 supercell_matrix=(2, 2, 2)):
    kwargs = dict(
        structure=_structure(),
        defect=orm.Dict(
            dict={"type": "vacancy", "site_index": 0, "element": "U", "label": "v"}
        ),
        wf_parameters=orm.Dict(dict={"mode": mode}),
        supercell_matrix=orm.List(list=list(supercell_matrix)),
        base=base or _vasp_base(),
    )
    if relax is not None:
        kwargs["relax"] = orm.Dict(dict=relax)
    if relax_settings is not None:
        kwargs["relax_settings"] = orm.Dict(dict=relax_settings)
    runner = get_manager().get_runner()
    return instantiate_process(runner, cls, **kwargs)


# ---------------------------------------------------------------------------
# SCF mode
# ---------------------------------------------------------------------------


def test_scf_mode_builds_vasp_namespace(aiida_profile_clean):
    process = _instantiate(VaspDefectsWorkChain, mode="scf")
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["host"], "host_cell", mode="scf")

    assert "vasp" not in inputs
    vasp = inputs
    assert vasp["parameters"].get_dict()["incar"]["encut"] == 400
    assert vasp["potential_family"].value == "PBE"
    assert vasp["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]
    # the child class is the plain aiida-vasp base workchain
    assert process._wc_cls("scf") is WorkflowFactory("vasp.v2.vasp")


# ---------------------------------------------------------------------------
# Relax mode: relax → final static
# ---------------------------------------------------------------------------


def test_relax_mode_uses_the_two_step_workchain(aiida_profile_clean):
    process = _instantiate(VaspDefectsWorkChain, mode="relax")
    assert process._wc_cls("relax") is VaspDefectRelaxWorkChain
    # host leg of a relax workflow is a plain SCF
    assert process._wc_cls("scf") is WorkflowFactory("vasp.v2.vasp")


def test_relax_mode_without_block_has_no_final_static(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax_settings={"force_cutoff": 0.05, "selective_relax_radius": 3},
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    from aiida_uranium_workflow.utils.defects import defect_center

    center = defect_center(cell["host"], process.ctx.defect_dict)
    inputs = process._make_calc_inputs(
        cell["defect"], "defect_cell", mode="relax", defect_center=center
    )

    assert "vasp_final_scf" not in inputs
    options = inputs["relax_settings"].get_dict()
    # positions-only relaxation with the ABACUS-style key translated
    assert options["positions"] is True
    assert options["shape"] is False
    assert options["volume"] is False
    assert options["force_cutoff"] == pytest.approx(0.05)
    # selective radius → dynamics.positions_dof on the relax leg
    dof = inputs["vasp"]["dynamics"].get_dict()["positions_dof"]
    assert len(dof) == len(cell["defect"].sites)
    assert any(any(flag) for flag in dof)


def test_relax_block_overrides_relax_leg_only(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax={"parameters": {"encut": 300, "nsw": 99}, "kpoints_mesh": [2, 2, 2],
               "verify_forces": True},
        relax_settings={"force_cutoff": 0.05},
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")

    assert "vasp_final_scf" in inputs
    relax_incar = inputs["vasp"]["parameters"].get_dict()["incar"]
    final_incar = inputs["vasp_final_scf"]["parameters"].get_dict()["incar"]
    # relax leg: overrides applied, VASP relax tags stripped (vasp.relax owns them)
    assert relax_incar["encut"] == 300
    assert "nsw" not in relax_incar
    # final static: untouched preset (host-consistent)
    assert final_incar["encut"] == 400
    # k-points: coarse for the relax leg, production for the static
    assert inputs["vasp"]["kpoints"].get_kpoints_mesh()[0] == [2, 2, 2]
    assert inputs["vasp_final_scf"]["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]


def test_relax_block_kpoints_distance_becomes_spacing(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax={"parameters": {}, "kpoints_distance": 0.2},
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")
    spacing = inputs["vasp"]["kpoints_spacing"].value
    assert spacing == pytest.approx(2 * 3.141592653589793 / 0.2, rel=1e-9)
    assert "kpoints" not in inputs["vasp"]


def test_relax_block_accepts_native_kpoints_spacing(aiida_profile_clean):
    """VASP-native ``kpoints_spacing`` (1/A) overrides the relax k-points."""
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax={"parameters": {}, "kpoints_spacing": 0.0318},
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")
    assert inputs["vasp"]["kpoints_spacing"].value == pytest.approx(0.0318)
    assert "kpoints" not in inputs["vasp"]
    # the final static keeps the preset k-points
    assert inputs["vasp_final_scf"]["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]


def test_relax_block_rejects_unknown_keys(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax", relax={"kpoints": [2, 2, 2]}
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    with pytest.raises(ValueError, match="unknown 'relax' keys"):
        process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")


def test_relax_block_ignored_in_scf_mode(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="scf", relax={"parameters": {"encut": 300}}
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["host"], "host_cell", mode="scf")
    assert "vasp_final_scf" not in inputs


# ---------------------------------------------------------------------------
# Energy / force parsing
# ---------------------------------------------------------------------------


def _stub_vasp_child(energy, forces=None, stress=None):
    misc = {"total_energies": {"energy_extrapolated": energy}}
    if forces is not None:
        misc["forces"] = forces
    if stress is not None:
        misc["stress"] = stress
    return SimpleNamespace(
        is_finished_ok=True,
        outputs=SimpleNamespace(misc=SimpleNamespace(get_dict=lambda: misc)),
    )


def test_relax_settings_are_complete_relax_options(aiida_profile_clean):
    """vasp.relax reads RelaxOptions fields as plain attributes.

    A partial dict (only the flags we derive) excepts at start-up with
    ``AttributeError: 'AttributeDict' object has no attribute
    'convergence_max_iterations'`` — every field must be present.
    """
    from aiida_vasp.utils.opthold import RelaxOptions

    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax_settings={"force_cutoff": 0.1, "max_ionic_steps": 40,
                        "relax_method": "bfgs", "selective_relax_radius": 3},
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    inputs = process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")
    options = inputs["relax_settings"].get_dict()

    missing = set(RelaxOptions().model_dump()) - set(options)
    assert not missing, f"missing RelaxOptions fields: {sorted(missing)}"
    assert options["convergence_max_iterations"] >= 1
    assert options["positions"] is True
    assert options["shape"] is False
    assert options["volume"] is False
    assert options["steps"] == 40          # max_ionic_steps translated
    assert options["algo"] == "rd"         # relax_method bfgs → rd
    assert options["force_cutoff"] == pytest.approx(0.1)
    assert "selective_relax_radius" not in options


def test_unknown_relax_settings_key_raises(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax", relax_settings={"not_a_field": 1}
    )
    process.generate_structures()
    cell = process.ctx.cells[0]
    with pytest.raises(ValueError, match="unknown 'relax_settings'"):
        process._make_calc_inputs(cell["defect"], "defect_cell", mode="relax")


def test_read_energy(aiida_profile_clean):
    process = _instantiate(VaspDefectsWorkChain, mode="scf")
    assert process._read_energy(_stub_vasp_child(-21.5)) == pytest.approx(-21.5)


def test_read_force_metrics(aiida_profile_clean):
    process = _instantiate(VaspDefectsWorkChain, mode="relax")
    child = _stub_vasp_child(
        -21.5,
        forces=[[0.0, 0.0, 0.9], [0.0, 0.02, 0.0], [0.0, 0.0, 0.03]],
        stress=[[1.0, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 2.0]],
    )
    metrics = process._read_force_metrics(child, mask=[False, True, True])
    assert metrics["max_force_ev_perA"] == pytest.approx(0.03)
    assert metrics["max_stress_kbar"] == pytest.approx(3.0)


def test_gather_results_force_check(aiida_profile_clean):
    process = _instantiate(
        VaspDefectsWorkChain, mode="relax",
        relax={"parameters": {}, "verify_forces": True},
        relax_settings={"force_cutoff": 0.1},
    )
    process.generate_structures()
    process.ctx.host_0_wc = _stub_vasp_child(-100.0)
    process.ctx.defect_0_wc = _stub_vasp_child(-90.0, forces=[[0.0, 0.0, 0.2]])
    # A successful relax child must return its geometry, not only its energy.
    process.ctx.defect_0_wc.outputs.structure = process.ctx.cells[0]["defect"]
    assert process.gather_results() is None
    cell = process._outputs["output_parameters"].get_dict()["cells"][0]
    assert cell["final_max_force_ev_perA"] == pytest.approx(0.2)
    assert cell["force_check_passed"] is False


# ---------------------------------------------------------------------------
# The generated namespaces must be accepted by the plugin WorkChains
# ---------------------------------------------------------------------------


def test_generated_inputs_instantiate_the_plugin_workchains(
    aiida_profile, aiida_localhost
):
    """Catch port/shape mistakes before submitting hours of VASP time."""
    from aiida.engine.utils import instantiate_process
    from aiida.plugins import WorkflowFactory

    code = orm.InstalledCode(
        label="vasp_defect_spec_code",
        computer=aiida_localhost,
        filepath_executable="/bin/true",
    ).store()
    try:
        from aiida_vasp.data.potcar import PotcarGroup

        PotcarGroup(label="PBE").store()
    except Exception:  # noqa: BLE001 — family validator needs a group
        pass

    base = _vasp_base(code=code)
    process = _instantiate(VaspDefectsWorkChain, mode="relax", base=base,
                           relax={"parameters": {"encut": 300},
                                  "kpoints_mesh": [2, 2, 2],
                                  "verify_forces": True},
                           relax_settings={"force_cutoff": 0.05})
    process.generate_structures()
    cell = process.ctx.cells[0]

    scf_inputs = process._make_calc_inputs(cell["host"], "host_cell", mode="scf")
    instantiate_process(
        get_manager().get_runner(),
        WorkflowFactory("vasp.v2.vasp"),
        **scf_inputs,
    )

    relax_inputs = process._make_calc_inputs(
        cell["defect"], "defect_cell", mode="relax"
    )
    instantiate_process(
        get_manager().get_runner(),
        VaspDefectRelaxWorkChain,
        **relax_inputs,
    )
    # ... and the relax namespace itself must be digestible by vasp.relax
    instantiate_process(
        get_manager().get_runner(),
        WorkflowFactory("vasp.relax"),
        structure=relax_inputs["structure"],
        vasp=relax_inputs["vasp"],
        relax_settings=relax_inputs["relax_settings"],
    )
