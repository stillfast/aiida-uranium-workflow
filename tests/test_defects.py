"""Tests for the defect workflow (structure generation, adapters, workchain)."""

from __future__ import annotations

pytest_plugins = ["aiida.tools.pytest_fixtures"]

import numpy as np
import pytest

from aiida_uranium_workflow.input_builders.defects.abacus import AbacusDefectsAdapter
from aiida_uranium_workflow.input_builders.defects.fleur import FleurDefectsAdapter
from aiida_uranium_workflow.schedulers.defects import parse_defects_protocol
from aiida_uranium_workflow.utils.defects import (
    analyse_defect_species,
    create_interstitial,
    create_vacancy,
    formation_energy,
    make_supercell,
)
from aiida_uranium_workflow.utils.report.defects import generate_report


def _bcc_uranium():
    from aiida import orm
    from ase.build import bulk

    return orm.StructureData(ase=bulk("U", "bcc", a=3.45))


class TestProtocolParser:
    def test_splits_backends(self):
        proto = {
            "abacus": {"defect": {"type": "vacancy"}},
            "fleur": {"defect": {"type": "interstitial"}},
        }
        out = parse_defects_protocol(proto)
        assert out["abacus"]["defect"]["type"] == "vacancy"
        assert out["fleur"]["defect"]["type"] == "interstitial"

    def test_shared_block_is_merged_into_every_backend(self):
        """``shared:`` avoids repeating backend-agnostic keys per backend."""
        proto = {
            "shared": {
                "supercell_matrix": [2, 2, 2],
                "defect": {"type": "vacancy", "site_index": 0, "element": "U"},
                "relax": {"kpoints_mesh": [2, 2, 2], "verify_forces": True},
            },
            "abacus": {
                "relax": {"parameters": {"scf_thr": 1e-4}},
            },
            "vasp": {
                "relax": {"parameters": {"encut": 300}},
            },
        }
        out = parse_defects_protocol(proto)
        assert set(out) == {"abacus", "vasp"}  # only the listed backends
        assert out["abacus"]["supercell_matrix"] == [2, 2, 2]
        assert out["vasp"]["defect"]["element"] == "U"
        # nested dicts merge; the backend block wins on conflicts
        assert out["abacus"]["relax"] == {
            "parameters": {"scf_thr": 1e-4},
            "kpoints_mesh": [2, 2, 2],
            "verify_forces": True,
        }
        assert out["vasp"]["relax"]["parameters"] == {"encut": 300}
        # the shared section itself is not a backend block
        assert "shared" not in out

    def test_shared_only_preset_applies_to_all_backends(self):
        proto = {"shared": {"supercell_matrix": [2, 2, 2]}}
        out = parse_defects_protocol(proto)
        assert set(out) == {"abacus", "fleur", "vasp"}
        for block in out.values():
            assert block["supercell_matrix"] == [2, 2, 2]

    def test_shared_backend_override_wins(self):
        proto = {
            "shared": {"supercell_matrix": [2, 2, 2], "relax_settings": {"force_cutoff": 0.05}},
            "abacus": {"relax_settings": {"force_cutoff": 0.1, "relax_method": "bfgs"}},
        }
        out = parse_defects_protocol(proto)
        assert out["abacus"]["relax_settings"] == {
            "force_cutoff": 0.1,
            "relax_method": "bfgs",
        }

    def test_unknown_key_warns(self, recwarn):
        parse_defects_protocol({"abacus": {}, "abasus": {"defect": {}}})
        assert any("unknown key" in str(w.message) for w in recwarn.list)

    def test_shared_must_be_mapping(self):
        with pytest.raises(ValueError, match="must be a mapping"):
            parse_defects_protocol({"shared": ["not", "a", "dict"]})

    def test_empty(self):
        assert parse_defects_protocol(None) == {}
        assert parse_defects_protocol({}) == {}


class TestStructureGeneration:
    def test_make_supercell(self):
        s = _bcc_uranium()
        sup = make_supercell(s, [2, 2, 2])
        assert len(sup.sites) == 8 * len(s.sites)
        # Cell volume ×8.
        assert sup.get_cell_volume() == pytest.approx(8 * s.get_cell_volume())

    def test_vacancy(self):
        s = _bcc_uranium()
        sup = make_supercell(s, [2, 2, 2])
        vac, removed = create_vacancy(sup, 0)
        assert len(vac.sites) == len(sup.sites) - 1
        assert removed == "U"
        # Cell unchanged.
        assert vac.get_cell_volume() == pytest.approx(sup.get_cell_volume())

    def test_vacancy_preserves_custom_kinds(self):
        from aiida import orm

        s = orm.StructureData(cell=[[3, 0, 0], [0, 3, 0], [0, 0, 3]])
        s.append_atom(symbols="U", name="U_dzp", position=[0, 0, 0])
        s.append_atom(symbols="U", name="U_sz", position=[1.5, 1.5, 1.5])
        vac, removed = create_vacancy(s, 0)
        assert removed == "U_dzp"
        assert len(vac.sites) == 1
        assert vac.sites[0].kind_name == "U_sz"
        assert vac.get_kind("U_sz").symbol == "U"

    def test_vacancy_out_of_range(self):
        sup = make_supercell(_bcc_uranium(), [2, 2, 2])
        with pytest.raises(ValueError):
            create_vacancy(sup, 10 ** 6)

    def test_interstitial(self):
        s = _bcc_uranium()
        sup = make_supercell(s, [2, 2, 2])
        inter = create_interstitial(sup, "U", [0.25, 0.25, 0.25])
        assert len(inter.sites) == len(sup.sites) + 1
        assert inter.get_cell_volume() == pytest.approx(sup.get_cell_volume())

    def test_analyse_defect_species(self):
        s = _bcc_uranium()
        sup = make_supercell(s, [2, 2, 2])
        vac, _ = create_vacancy(sup, 0)
        inter = create_interstitial(sup, "U", [0.25, 0.25, 0.25])
        assert analyse_defect_species(sup, vac) == {"removed": {"U": 1}, "inserted": {}}
        assert analyse_defect_species(sup, inter) == {"removed": {}, "inserted": {"U": 1}}


class TestFormationEnergy:
    def test_vacancy_atom_scaled(self):
        """E_f = E_defect − E_host × (N_defect / N_host), no μ.

        Vacancy: host 8 atoms (-110 eV), defect 7 atoms (-100 eV):
        E_f = -100 - (-110)·7/8 = -3.75 eV.
        """
        res = formation_energy(
            defect_energy_ev=-100.0,
            host_energy_ev=-110.0,
            defect_natoms=7,
            host_natoms=8,
        )
        assert res["formation_energy_ev"] == pytest.approx(-3.75)
        assert res["energy_difference_ev"] == pytest.approx(10.0)
        assert res["host_natoms"] == 8
        assert res["defect_natoms"] == 7
        assert "chemical_potential" not in res

    def test_interstitial_atom_scaled(self):
        """Interstitial: host 8 atoms (-110 eV), defect 9 atoms (-115 eV):
        E_f = -115 - (-110)·9/8 = +8.75 eV.
        """
        res = formation_energy(
            defect_energy_ev=-115.0,
            host_energy_ev=-110.0,
            defect_natoms=9,
            host_natoms=8,
        )
        assert res["formation_energy_ev"] == pytest.approx(8.75)
        assert res["energy_difference_ev"] == pytest.approx(-5.0)


class TestAdapters:
    def _abacus_adapter(self, code_label):
        return AbacusDefectsAdapter(
            code_label=code_label,
            software_params={
                "parameters": {"input": {"calculation": "scf"}},
                "kpoints_mesh": [4, 4, 4],
                "pseudo_family": "sg15_sz",
            },
            metadata={},
            workflow_data={
                "abacus": {
                    "supercell_matrix": [2, 2, 2],
                    "defect": {
                        "type": "vacancy", "site_index": 0,
                        "element": "U", "label": "vac_U_0",
                    },
                    "wf_parameters": {"mode": "scf"},
                }
            },
            extra_codes={},
        )

    def _fleur_adapter(self, code_label, inpgen_label):
        return FleurDefectsAdapter(
            code_label=code_label,
            software_params={
                "wf_parameters": {"mode": "density", "itmax_per_run": 100},
                "calc_parameters": {"comp": {"kmax": 7.0}},
            },
            metadata={},
            workflow_data={
                "fleur": {
                    "supercell_matrix": [2, 2, 2],
                    "defect": {
                        "type": "interstitial", "element": "U",
                        "position": [0.25, 0.25, 0.25], "label": "int_U",
                    },
                    "wf_parameters": {"mode": "relax"},
                }
            },
            extra_codes={"inpgen": inpgen_label},
        )

    def test_abacus_inputs(self, aiida_profile, aiida_localhost):
        from aiida import orm

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_test_abacus",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        adapter = self._abacus_adapter(f"defects_test_abacus@{computer.label}")
        inputs = adapter._build_workchain_inputs(_bcc_uranium())

        assert inputs["defect"].get_dict()["type"] == "vacancy"
        assert inputs["supercell_matrix"].get_list() == [2, 2, 2]
        assert inputs["wf_parameters"].get_dict() == {"mode": "scf"}
        assert "abacus" in inputs["base"]
        assert "code" in inputs["base"]["abacus"]

    def test_scf_thr_per_atom_becomes_a_workchain_input(
        self, aiida_profile, aiida_localhost
    ):
        """Protocol ``scf_thr_per_atom`` → WorkChain input, not an ABACUS key."""
        from aiida import orm

        from aiida_uranium_workflow.workflows.defects.abacus import (
            AbacusDefectsWorkChain,
        )

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_thr_abacus",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        adapter = AbacusDefectsAdapter(
            code_label=f"defects_thr_abacus@{computer.label}",
            software_params={
                "parameters": {"input": {"calculation": "scf", "scf_thr": 1e-4}},
                "kpoints_mesh": [4, 4, 4],
                "pseudo_family": "sg15_sz",
            },
            metadata={},
            workflow_data={
                "abacus": {
                    "supercell_matrix": [2, 2, 2],
                    "scf_thr_per_atom": 1e-6,
                    "defect": {
                        "type": "vacancy", "site_index": 0,
                        "element": "U", "label": "vac_U_0",
                    },
                    "wf_parameters": {"mode": "scf"},
                }
            },
            extra_codes={},
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert inputs["scf_thr_per_atom"].value == pytest.approx(1e-6)
        assert "scf_thr_per_atom" not in inputs["base"]["abacus"][
            "parameters"
        ].get_dict()["input"]
        err = AbacusDefectsWorkChain.spec().inputs.validate(inputs)
        assert err is None, f"spec validation failed: {err}"

    def test_relax_block_forwarded_as_workchain_input(
        self, aiida_profile, aiida_localhost
    ):
        """Protocol ``relax`` block → WorkChain input (ABACUS relax only)."""
        from aiida import orm

        from aiida_uranium_workflow.workflows.defects.abacus import (
            AbacusDefectsWorkChain,
        )

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_relax_block_abacus",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        adapter = AbacusDefectsAdapter(
            code_label=f"defects_relax_block_abacus@{computer.label}",
            software_params={
                "parameters": {"input": {"calculation": "scf", "scf_thr": "1e-4"}},
                "kpoints_mesh": [4, 4, 4],
                "pseudo_family": "sg15_sz",
            },
            metadata={},
            workflow_data={
                "abacus": {
                    "supercell_matrix": [2, 2, 2],
                    "defect": {
                        "type": "vacancy", "site_index": 0,
                        "element": "U", "label": "vac_U_0",
                    },
                    "wf_parameters": {"mode": "relax"},
                    "relax_settings": {"force_cutoff": 0.05},
                    "relax": {
                        "parameters": {"scf_thr": "1e-4"},
                        "kpoints_mesh": [2, 2, 2],
                    },
                }
            },
            extra_codes={},
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert inputs["relax"].get_dict() == {
            "parameters": {"scf_thr": "1e-4"},
            "kpoints_mesh": [2, 2, 2],
        }
        err = AbacusDefectsWorkChain.spec().inputs.validate(inputs)
        assert err is None, f"spec validation failed: {err}"

    def test_relax_block_absent_by_default(self, aiida_profile, aiida_localhost):
        from aiida import orm

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_no_relax_block",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        adapter = AbacusDefectsAdapter(
            code_label=f"defects_no_relax_block@{computer.label}",
            software_params={
                "parameters": {"input": {"calculation": "scf"}},
                "kpoints_mesh": [4, 4, 4],
                "pseudo_family": "sg15_sz",
            },
            metadata={},
            workflow_data={
                "abacus": {
                    "supercell_matrix": [2, 2, 2],
                    "defect": {
                        "type": "vacancy", "site_index": 0,
                        "element": "U", "label": "vac_U_0",
                    },
                    "wf_parameters": {"mode": "scf"},
                }
            },
            extra_codes={},
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert "relax" not in inputs

    def test_abacus_options_reach_the_workchain_port(
        self, aiida_profile, aiida_localhost
    ):
        """Scheduler options also travel as a REGULAR ``options`` input.

        ``base.abacus.metadata.options`` sits inside the WorkChain's dynamic
        ``base`` namespace, which AiiDA neither stores as an input link nor
        in ``metadata_inputs`` — ``get_builder_restart()`` drops it, so a
        resubmission would send its children out with AiiDA defaults (1 MPI
        rank, no partition → sbatch "No partition specified"). The adapter
        therefore repeats them on the round-trippable ``options`` port.
        """
        from aiida import orm

        from aiida_uranium_workflow.workflows.defects.abacus import (
            AbacusDefectsWorkChain,
        )

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_options_port",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        options = {
            "queue_name": "d2_ys",
            "max_wallclock_seconds": 86400,
            "resources": {
                "num_machines": 1,
                "num_mpiprocs_per_machine": 56,
            },
        }
        adapter = AbacusDefectsAdapter(
            code_label=f"defects_options_port@{computer.label}",
            software_params={
                "parameters": {"input": {"calculation": "scf"}},
                "kpoints_mesh": [4, 4, 4],
                "pseudo_family": "sg15_sz",
            },
            metadata={"options": options},
            workflow_data={
                "abacus": {
                    "supercell_matrix": [2, 2, 2],
                    "defect": {
                        "type": "vacancy", "site_index": 0,
                        "element": "U", "label": "vac_U_0",
                    },
                    "wf_parameters": {"mode": "scf"},
                }
            },
            extra_codes={},
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert inputs["options"].get_dict()["queue_name"] == "d2_ys"
        # the old path is kept as well (backwards compatibility)
        assert (
            inputs["base"]["abacus"]["metadata"]["options"]["queue_name"]
            == "d2_ys"
        )
        err = AbacusDefectsWorkChain.spec().inputs.validate(inputs)
        assert err is None, f"spec validation failed: {err}"

    def test_fleur_inputs(self, aiida_profile, aiida_localhost):
        from aiida import orm
        from aiida.plugins import WorkflowFactory

        computer = aiida_localhost
        orm.InstalledCode(
            label="defects_test_fleur",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        orm.InstalledCode(
            label="defects_test_inpgen",
            computer=computer,
            filepath_executable="/bin/true",
        ).store()
        adapter = self._fleur_adapter(
            f"defects_test_fleur@{computer.label}",
            f"defects_test_inpgen@{computer.label}",
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())

        assert inputs["defect"].get_dict()["type"] == "interstitial"
        assert inputs["wf_parameters"].get_dict() == {"mode": "relax"}
        assert "fleur" in inputs["base"]
        assert "inpgen" in inputs["base"]
        err = WorkflowFactory("uranium.defects.fleur").spec().inputs.validate(inputs)
        assert err is None, f"spec validation failed: {err}"


class TestReport:
    def test_generate_report(self):
        md = generate_report(
            {
                "defect": {"type": "vacancy", "label": "vac_U_0"},
                "mode": "scf",
                "host_natoms": 8,
                "defect_natoms": 7,
                "host_energy_ev": -110.0,
                "defect_energy_ev": -100.0,
                "energy_difference_ev": 10.0,
                "formation_energy_ev": -3.75,
                "formula": "E_defect − E_host × N_defect/N_host",
            },
            7,
            "abacus",
        )
        assert "Defect Formation Energy Report" in md
        assert "formation energy | -3.750000 eV" in md
        assert "formula | E_defect − E_host × N_defect/N_host" in md
        assert "vacancy" in md

    def test_generate_report_vasp(self):
        """A VASP defect WorkChain renders the same report as ABACUS.

        ``VaspDefectsWorkChain`` and ``AbacusDefectsWorkChain`` share
        ``DefectsWorkChainBase``, so ``output_parameters`` has the same
        layout (cells / force metrics / per-leg modes) and only the
        workflow-type line in the header differs. The VASP run also fills
        the per-leg SCF step counts (from ``run_status``).
        """
        md = generate_report(
            {
                "defect": {"type": "vacancy", "label": "vac_U_0"},
                "mode": "relax",
                "host_mode": "scf",
                "defect_mode": "relax",
                "status": "complete",
                "n_cells": 2,
                "n_cells_requested": 2,
                "n_cells_failed": 0,
                "failures": [],
                "cells": [
                    {
                        "label": "diag2-1-1",
                        "matrix": [2, 1, 1],
                        "host_natoms": 8,
                        "defect_natoms": 7,
                        "host_energy_ev": -89.11243462,
                        "defect_energy_ev": -75.77187723,
                        "formation_energy_ev": 2.2015030625,
                        "final_max_force_ev_perA": 0.00918355,
                        "force_cutoff_ev_perA": 0.1,
                        "force_check_passed": True,
                        "scf_steps_host": 12,
                        "scf_steps_defect": 21,
                        "time_host_s": 915.927,
                        "time_defect_s": 1638.033,
                    },
                    {
                        "label": "diag4-2-2",
                        "matrix": [4, 2, 2],
                        "host_natoms": 64,
                        "defect_natoms": 63,
                        "host_energy_ev": -712.96442484,
                        "defect_energy_ev": -699.80938659,
                        "formation_energy_ev": 2.014969111875,
                        "final_max_force_ev_perA": 0.077594676459319,
                        "force_cutoff_ev_perA": 0.1,
                        "force_check_passed": True,
                        "scf_steps_host": 14,
                        "scf_steps_defect": 30,
                        "time_host_s": 1929.508,
                        "time_defect_s": 4531.214,
                    },
                ],
            },
            575530,
            "vasp",
        )
        assert "**Workflow Type**: VASP" in md
        assert "| mode | relax |" in md
        # the host leg runs an SCF even in relax mode
        assert "| host mode | scf |" in md
        assert "Supercell convergence (2 cells)" in md
        assert "| diag2-1-1 |" in md and "| diag4-2-2 |" in md
        assert "2.2015" in md and "2.0150" in md
        # per-leg SCF steps and times are rendered (VASP run_status)
        assert "| 916 | 1638 | 12 | 21 |" in md

    def test_runtime_metrics_backfilled_from_child_nodes(self, monkeypatch):
        """Cells stored without steps/time get them from the child pks.

        Runs older than the VASP ``run_status`` support keep
        ``scf_steps_* = None`` in ``output_parameters`` (the WorkChain
        wrote the column at run time). The child pks are stored, so the
        report re-derives the runtime columns from the nodes — without
        touching the stored Dict.
        """
        import aiida.orm

        from aiida_uranium_workflow.utils import parsers

        monkeypatch.setattr(aiida.orm, "load_node", lambda pk: f"node-{pk}")

        steps_by_node = {"node-10": 12, "node-11": 21, "node-12": 14, "node-13": 36}

        def _fake_summary(node, backend):
            assert backend == "vasp"
            steps = steps_by_node[node]
            return {"time_s": 100.0 * steps, "scf_steps": steps, "energy_ev": 0.0, "natoms": None}

        monkeypatch.setattr(parsers, "fetch_summary", _fake_summary)

        params = {
            "defect": {"type": "vacancy", "label": "vac_U_0"},
            "mode": "relax",
            "cells": [
                {
                    "label": "diag2-1-1",
                    "matrix": [2, 1, 1],
                    "host_natoms": 8,
                    "defect_natoms": 7,
                    "host_energy_ev": -89.0,
                    "defect_energy_ev": -75.0,
                    "formation_energy_ev": 2.0,
                    "time_host_s": None,
                    "time_defect_s": None,
                    "scf_steps_host": None,
                    "scf_steps_defect": None,
                    "host_pk": 10,
                    "defect_pk": 11,
                },
                {
                    "label": "diag4-2-2",
                    "matrix": [4, 2, 2],
                    "host_natoms": 64,
                    "defect_natoms": 63,
                    "host_energy_ev": -712.0,
                    "defect_energy_ev": -699.0,
                    "formation_energy_ev": 2.0,
                    "time_host_s": None,
                    "time_defect_s": None,
                    "scf_steps_host": None,
                    "scf_steps_defect": None,
                    "host_pk": 12,
                    "defect_pk": 13,
                },
            ],
        }
        md = generate_report(params, 42, "vasp", workchain_node=object())
        assert "| 1200 | 2100 | 12 | 21 |" in md
        assert "| 1400 | 3600 | 14 | 36 |" in md
        # the caller's dict (and hence the stored ``output_parameters``)
        # is not mutated by the report
        assert params["cells"][0]["scf_steps_host"] is None


class TestSupercellMatrixSpec:
    """Normalisation of the supercell_matrix / supercell_matrices preset keys."""

    def test_single_diagonal(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        assert normalize_supercell_matrices([2, 2, 2]) == [[2, 2, 2]]
        assert normalize_supercell_matrices(None) == []

    def test_single_3x3(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        m = [[2, 0, 0], [0, 3, 0], [0, 0, 4]]
        assert normalize_supercell_matrices(m) == [m]

    def test_list_of_diagonals(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        assert normalize_supercell_matrices([[2, 2, 2], [3, 3, 3]]) == [
            [2, 2, 2],
            [3, 3, 3],
        ]

    def test_three_diagonal_rows_are_three_cells(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        assert normalize_supercell_matrices([[2, 2, 2], [3, 3, 3], [4, 4, 4]]) == [
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
        ]

    def test_mixed_list(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        m = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
        assert normalize_supercell_matrices([m, [3, 3, 3]]) == [m, [3, 3, 3]]

    def test_labels(self):
        from aiida_uranium_workflow.utils.defects import supercell_label

        assert supercell_label([2, 2, 2]) == "2x2x2"
        assert supercell_label([[2, 0, 0], [0, 3, 0], [0, 0, 4]]) == "2x3x4"
        assert supercell_label([[2, 1, 0], [0, 2, 0], [0, 0, 2]]) == "m3x3"

    def test_bad_spec_raises(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_matrices

        with pytest.raises(ValueError):
            normalize_supercell_matrices([2, 2])
        with pytest.raises(TypeError):
            normalize_supercell_matrices("2x2x2")


class TestMultiCellReport:
    def test_cells_table_rendered(self):
        from aiida_uranium_workflow.utils.report.defects import generate_report

        params = {
            "workflow": "defects",
            "mode": "scf",
            "defect": {"type": "vacancy", "label": "vac_U_0"},
            "n_cells": 2,
            "cells": [
                {"label": "2x2x2", "matrix": [2, 2, 2], "host_natoms": 8,
                 "defect_natoms": 7, "host_energy_ev": -110.0,
                 "defect_energy_ev": -100.0, "formation_energy_ev": -3.75},
                {"label": "3x3x3", "matrix": [3, 3, 3], "host_natoms": 27,
                 "defect_natoms": 26, "host_energy_ev": -371.0,
                 "defect_energy_ev": -360.0, "formation_energy_ev": -2.85},
            ],
        }
        report = generate_report(params, 42, "abacus")
        assert "Supercell convergence (2 cells)" in report
        assert "| 2x2x2 |" in report and "| 3x3x3 |" in report
        assert "-3.7500" in report

    def test_single_cell_has_no_table(self):
        from aiida_uranium_workflow.utils.report.defects import generate_report

        params = {
            "defect": {"type": "vacancy"},
            "n_cells": 1,
            "cells": [{"label": "2x2x2", "formation_energy_ev": -3.75}],
        }
        report = generate_report(params, 42, "abacus")
        assert "Supercell convergence" not in report


class TestPerCellKpointsSpec:
    """supercell_cells: per-cell matrix + k-mesh specs."""

    def test_cells_with_meshes(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

        spec = [
            {"matrix": [2, 2, 2], "kpoints_mesh": [7, 7, 7]},
            {"matrix": [3, 3, 3], "kpoints_mesh": [5, 5, 5], "label": "big"},
        ]
        assert normalize_supercell_cells(spec) == [
            {"matrix": [2, 2, 2], "kpoints_mesh": [7, 7, 7]},
            {"matrix": [3, 3, 3], "kpoints_mesh": [5, 5, 5], "label": "big"},
        ]

    def test_distance_and_bare_matrix_mixed(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

        spec = [{"matrix": [2, 2, 2], "kpoints_distance": 0.1}, [3, 3, 3]]
        assert normalize_supercell_cells(spec) == [
            {"matrix": [2, 2, 2], "kpoints_distance": 0.1},
            {"matrix": [3, 3, 3]},
        ]

    def test_unknown_cell_key_raises(self):
        from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

        with pytest.raises(ValueError, match="unknown per-cell keys"):
            normalize_supercell_cells([{"matrix": [2, 2, 2], "nonsense": 1}])

    def test_per_cell_scf_override_is_idempotent(self):
        """Normalising twice must not fail (the CLI adapter and the WorkChain
        both normalise the protocol).

        Regression: the adapter stores cells carrying ``{'scf': {...}}`` in
        the ``supercell_cells`` List; the WorkChain normalises them again, so
        a second pass has to accept the already-collected ``scf`` mapping
        instead of raising "unknown per-cell keys ['scf']".
        """
        from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

        spec = [
            {"matrix": [5, 5, 5], "mixing_ndim": 16},
            {"matrix": [6, 6, 6], "mixing_ndim": 24, "scf_nmax": 250},
        ]
        once = normalize_supercell_cells(spec)
        twice = normalize_supercell_cells(once)
        assert once == twice
        assert once[0]["scf"] == {"mixing_ndim": 16}
        assert once[1]["scf"] == {"mixing_ndim": 24, "scf_nmax": 250}

    def test_per_cell_scf_unknown_key_raises(self):
        """An unknown key inside the collected ``scf`` mapping is rejected."""
        from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

        with pytest.raises(ValueError, match="unknown SCF override keys"):
            normalize_supercell_cells([{"matrix": [2, 2, 2], "scf": {"nope": 1}}])


class TestPerCellKpointsReport:
    def test_kmesh_column(self):
        from aiida_uranium_workflow.utils.report.defects import generate_cells_table

        table = generate_cells_table(
            {
                "cells": [
                    {"label": "2x2x2", "matrix": [2, 2, 2], "kpoints_mesh": [7, 7, 7],
                     "host_natoms": 8, "defect_natoms": 7,
                     "host_energy_ev": -110.0, "defect_energy_ev": -100.0,
                     "formation_energy_ev": -3.75},
                    {"label": "3x3x3", "matrix": [3, 3, 3], "kpoints_distance": 0.05,
                     "host_natoms": 27, "defect_natoms": 26,
                     "host_energy_ev": -371.0, "defect_energy_ev": -360.0,
                     "formation_energy_ev": -2.85},
                ]
            }
        )
        assert "| k-mesh |" in table
        # integer matrices / k-meshes render without decimals
        assert "[7, 7, 7]" in table
        assert "0.050000 Å⁻¹" in table


class TestRuntimeColumns:
    def test_cells_table_has_time_and_steps(self):
        """The per-cell table reports wall time + SCF steps per leg."""
        from aiida_uranium_workflow.utils.report.defects import generate_cells_table

        table = generate_cells_table(
            {
                "cells": [
                    {
                        "label": "5x5x5",
                        "matrix": [5, 5, 5],
                        "kpoints_mesh": [1, 1, 1],
                        "host_natoms": 250,
                        "defect_natoms": 249,
                        "host_energy_ev": -3383177.0,
                        "defect_energy_ev": -3369642.0,
                        "formation_energy_ev": 2.077,
                        "time_host_s": 745.0,
                        "time_defect_s": 759.0,
                        "scf_steps_host": 11,
                        "scf_steps_defect": 60,
                    },
                    {  # legacy cell without the new fields → dashes, no crash
                        "label": "2x2x2",
                        "matrix": [2, 2, 2],
                        "host_natoms": 16,
                        "defect_natoms": 15,
                        "host_energy_ev": -1.0,
                        "defect_energy_ev": -1.0,
                        "formation_energy_ev": 0.0,
                    },
                ]
            }
        )
        header = table.splitlines()[0]
        for col in (
            "t_host (s)", "t_defect (s)", "steps host", "steps defect",
            "scf_thr host", "scf_thr defect",
        ):
            assert col in header
        assert "| 745 | 759 | 11 | 60 |" in table
        # legacy row: time/steps/scf_thr/verification columns are all dashes
        legacy = [ln for ln in table.splitlines() if ln.startswith("| 2x2x2 |")][0]
        assert legacy.rstrip().endswith(
            "| — | — | — | — | — | — | — | — |"
        )


class TestScfThrColumns:
    """The per-cell report shows the effective scf_thr of both legs."""

    def test_scf_thr_host_and_defect(self):
        from aiida_uranium_workflow.utils.report.defects import generate_cells_table

        table = generate_cells_table(
            {
                "cells": [
                    {
                        "label": "6x6x6",
                        "matrix": [6, 6, 6],
                        "kpoints_mesh": [2, 2, 2],
                        "host_natoms": 432,
                        "defect_natoms": 431,
                        "host_energy_ev": -1.0,
                        "defect_energy_ev": -2.0,
                        "formation_energy_ev": 0.5,
                        "scf_thr_host": 4.32e-4,
                        "scf_thr_defect": 4.31e-4,
                    },
                ]
            }
        )
        assert "| scf_thr host | scf_thr defect |" in table
        # scientific rendering, one value per leg
        assert "4.32e-04" in table
        assert "4.31e-04" in table

    def test_missing_scf_thr_renders_dash(self):
        """Runs from before the switch (no scf_thr in the stored dict)."""
        from aiida_uranium_workflow.utils.report.defects import generate_cells_table

        table = generate_cells_table(
            {
                "cells": [
                    {
                        "label": "2x2x2",
                        "matrix": [2, 2, 2],
                        "host_natoms": 16,
                        "defect_natoms": 15,
                        "host_energy_ev": -1.0,
                        "defect_energy_ev": -2.0,
                        "formation_energy_ev": 0.5,
                    },
                ]
            }
        )
        row = table.splitlines()[-1]
        assert row.endswith("| — | — |")


class TestHostModeRow:
    """The summary table shows the host mode only when it differs."""

    def _summary(self, mode, host_mode):
        from aiida_uranium_workflow.utils.report.defects import (
            generate_summary_table,
        )

        return generate_summary_table(
            {
                "mode": mode,
                "host_mode": host_mode,
                "defect_mode": mode,
                "status": "complete",
                "n_cells": 1,
                "n_cells_requested": 1,
                "defect": {"type": "vacancy", "label": "vac_U_0"},
                "host_natoms": 128,
                "defect_natoms": 127,
                "formation_energy_ev": 2.0,
            }
        )

    def test_row_shown_for_relax_with_scf_host(self):
        table = self._summary("relax", "scf")
        assert "| mode | relax |" in table
        assert "| host mode | scf |" in table

    def test_row_hidden_when_legs_agree(self):
        table = self._summary("scf", "scf")
        assert "| mode | scf |" in table
        assert "host mode" not in table


class TestForceVerificationColumns:
    """``verify_forces`` results in the per-cell table."""

    def test_force_columns(self):
        from aiida_uranium_workflow.utils.report.defects import generate_cells_table

        table = generate_cells_table(
            {
                "cells": [
                    {
                        "label": "4x4x4", "matrix": [4, 4, 4],
                        "host_natoms": 128, "defect_natoms": 127,
                        "host_energy_ev": -1.0, "defect_energy_ev": -2.0,
                        "formation_energy_ev": 0.5,
                        "final_max_force_ev_perA": 0.21,
                        "force_cutoff_ev_perA": 0.05,
                        "force_check_passed": False,
                    },
                    {
                        "label": "2x2x2", "matrix": [2, 2, 2],
                        "host_natoms": 16, "defect_natoms": 15,
                        "host_energy_ev": -1.0, "defect_energy_ev": -2.0,
                        "formation_energy_ev": 0.5,
                        "final_max_force_ev_perA": 0.02,
                        "force_cutoff_ev_perA": 0.05,
                        "force_check_passed": True,
                    },
                    {  # no verification requested → dashes
                        "label": "3x3x3", "matrix": [3, 3, 3],
                        "host_natoms": 54, "defect_natoms": 53,
                        "host_energy_ev": -1.0, "defect_energy_ev": -2.0,
                        "formation_energy_ev": 0.5,
                    },
                ]
            }
        )
        header = table.splitlines()[0]
        assert "max|F| norm final (eV/Å)" in header
        assert "max|F| comp final (eV/Å)" in header
        assert "relax force_cutoff (eV/Å)" in header
        rows = {ln.split("|")[1].strip(): ln for ln in table.splitlines()[2:]}
        assert "0.210 ⚠" in rows["4x4x4"]      # above the cutoff
        assert "0.020" in rows["2x2x2"]        # below the cutoff
        assert "⚠" not in rows["2x2x2"]
        assert rows["3x3x3"].rstrip().endswith("| — | — |")


class TestVaspDefectsAdapter:
    """The VASP defect adapter → ``uranium.defects.vasp`` inputs."""

    @staticmethod
    def _code(computer, label):
        from aiida import orm

        orm.InstalledCode(
            label=label, computer=computer, filepath_executable="/bin/true"
        ).store()
        return f"{label}@{computer.label}"

    def _preset(self):
        return {
            "parameters": {"incar": {"encut": 400, "ediff": "1e-6"}},
            "potential_family": "PBE",
            "potential_mapping": {"U": "U"},
            "kpoints_mesh": [4, 4, 4],
        }

    def _protocol(self, **overrides):
        block = {
            "supercell_matrix": [2, 2, 2],
            "defect": {
                "type": "vacancy",
                "site_index": 0,
                "element": "U",
                "label": "vac_U_0",
            },
            "wf_parameters": {"mode": "relax"},
            "relax_settings": {"force_cutoff": 0.05, "selective_relax_radius": 3},
            "relax": {
                "parameters": {"encut": 300},
                "kpoints_mesh": [2, 2, 2],
                "verify_forces": True,
            },
        }
        block.update(overrides)
        return {"vasp": block}

    def _adapter(self, computer, name="defects_vasp"):
        from aiida import orm

        from aiida_uranium_workflow.input_builders.defects.vasp import (
            VaspDefectsAdapter,
        )

        orm.InstalledCode(
            label=name, computer=computer, filepath_executable="/bin/true"
        ).store()
        return VaspDefectsAdapter(
            code_label=f"{name}@{computer.label}",
            software_params=self._preset(),
            metadata={"options": {"resources": {"num_machines": 1}}},
            workflow_data=self._protocol(),
            extra_codes={},
        )

    def test_builds_workchain_inputs(self, aiida_profile, aiida_localhost):
        from aiida_uranium_workflow.workflows.defects.vasp import (
            VaspDefectsWorkChain,
        )

        adapter = self._adapter(aiida_localhost)
        inputs = adapter._build_workchain_inputs(_bcc_uranium())

        vasp = inputs["base"]["vasp"]
        assert vasp["parameters"].get_dict()["incar"]["encut"] == 400
        assert vasp["potential_family"].value == "PBE"
        assert vasp["kpoints"].get_kpoints_mesh()[0] == [4, 4, 4]
        assert "calc" in vasp  # scheduler options
        assert inputs["relax"].get_dict()["verify_forces"] is True
        assert inputs["relax_settings"].get_dict()["force_cutoff"] == pytest.approx(0.05)

        err = VaspDefectsWorkChain.spec().inputs.validate(inputs)
        assert err is None, f"spec validation failed: {err}"

    def test_without_relax_block(self, aiida_profile, aiida_localhost):
        adapter = self._adapter(aiida_localhost, name="defects_vasp_norela")
        adapter.workflow_data = self._protocol(relax=None)
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert "relax" not in inputs

    def test_protocol_parser_includes_vasp(self):
        out = parse_defects_protocol({"vasp": {"defect": {"type": "vacancy"}}})
        assert out["vasp"]["defect"]["type"] == "vacancy"

    def test_shared_block_reaches_the_adapter(self, aiida_profile, aiida_localhost):
        """End to end: shared keys + per-backend keys → WorkChain inputs."""
        from aiida_uranium_workflow.input_builders.defects.vasp import (
            VaspDefectsAdapter,
        )

        proto = {
            "shared": {
                "supercell_matrix": [2, 2, 2],
                "defect": {"type": "vacancy", "site_index": 0, "element": "U",
                           "label": "vac_U_0"},
                "wf_parameters": {"mode": "relax"},
                "relax": {"verify_forces": True, "kpoints_mesh": [2, 2, 2]},
            },
            "vasp": {"relax": {"parameters": {"encut": 300}}},
        }
        workflow_data = parse_defects_protocol(proto)
        adapter = VaspDefectsAdapter(
            code_label=self._code(aiida_localhost, "defects_vasp_shared"),
            software_params={
                "parameters": {"incar": {"encut": 400}},
                "potential_family": "PBE",
                "potential_mapping": {"U": "U"},
                "kpoints_mesh": [4, 4, 4],
            },
            metadata={},
            workflow_data=workflow_data,
            extra_codes={},
        )
        inputs = adapter._build_workchain_inputs(_bcc_uranium())
        assert inputs["supercell_matrix"].get_list() == [2, 2, 2]
        assert inputs["wf_parameters"].get_dict() == {"mode": "relax"}
        assert inputs["relax"].get_dict() == {
            "verify_forces": True,
            "kpoints_mesh": [2, 2, 2],
            "parameters": {"encut": 300},
        }


class TestChildSchedulerOptions:
    """Child scheduler options: merge order + fail-fast partition guard."""

    def test_port_options_win_over_base_metadata(self):
        from aiida_uranium_workflow.workflows.defects.abacus import (
            merge_child_options,
        )

        merged = merge_child_options(
            {"queue_name": "a", "max_wallclock_seconds": 7200},
            {"queue_name": "b"},
        )
        assert merged == {"queue_name": "b", "max_wallclock_seconds": 7200}
        assert merge_child_options(None, None) == {}
        assert merge_child_options({"queue_name": "a"}, None) == {"queue_name": "a"}

    def test_missing_partition_raises_for_scheduler_computers(self):
        from aiida_uranium_workflow.workflows.defects.abacus import (
            require_partition,
        )

        class _Computer:
            scheduler_type = "core.slurm"

        class _Code:
            computer = _Computer()

        with pytest.raises(ValueError, match="no scheduler partition"):
            require_partition({}, _Code(), "host")
        # a queue satisfies the check
        require_partition({"queue_name": "d2_ys"}, _Code(), "host")

    def test_direct_computer_needs_no_partition(self):
        from aiida_uranium_workflow.workflows.defects.abacus import (
            require_partition,
        )

        class _Computer:
            scheduler_type = "core.direct"

        class _Code:
            computer = _Computer()

        require_partition({}, _Code(), "host")  # no raise


class TestMultiDefectHelpers:
    """Pure helpers for multi-operation defects and multi-center masks."""

    def _host(self):
        import numpy as np
        from aiida import orm

        s = orm.StructureData(cell=[[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]])
        for pos in ([0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0],
                    [0, 0, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [0.5, 0.5, 0]):
            s.append_atom(symbols="U", name="U", position=(np.array(pos) @ np.array(s.cell)).tolist())
        return s

    def test_remove_two_unsorted_indices(self):
        import numpy as np
        from aiida_uranium_workflow.utils.defects import apply_defect_operations

        host = self._host()
        orig = [tuple(s.position) for s in host.sites]
        out = apply_defect_operations(host, [
            {"op": "remove", "site_index": 5},
            {"op": "remove", "site_index": 1},
        ])
        assert len(out.sites) == 6
        expected = [p for i, p in enumerate(orig) if i not in (1, 5)]
        assert [tuple(s.position) for s in out.sites] == expected
        assert all(s.kind_name == "U" for s in out.sites)
        assert np.allclose(out.cell, host.cell)

    def test_remove_one_insert_two_dumbbell_and_kinds(self):
        import numpy as np
        from aiida_uranium_workflow.utils.defects import apply_defect_operations

        host = self._host()
        out = apply_defect_operations(host, [
            {"op": "remove", "site_index": 0},
            {"op": "insert", "fractional": [0.98, 0.98, 0.98]},
            {"op": "insert", "fractional": [0.02, 0.02, 0.02]},
        ])
        assert len(out.sites) == len(host.sites) + 1
        assert all(s.kind_name == "U" for s in out.sites)
        cell = np.asarray(out.cell)
        # inserted atoms wrapped into the unit cell at expected Cartesian positions
        expected_a = (np.array([0.98, 0.98, 0.98]) @ cell)
        positions = np.array([s.position for s in out.sites])
        assert np.min(np.linalg.norm(positions - expected_a, axis=1)) < 1e-6

    def test_insert_two_gives_n_plus_two(self):
        from aiida_uranium_workflow.utils.defects import apply_defect_operations

        host = self._host()
        out = apply_defect_operations(host, [
            {"op": "insert", "fractional": [0.1, 0.2, 0.3]},
            {"op": "insert", "fractional": [0.4, 0.5, 0.6]},
        ])
        assert len(out.sites) == len(host.sites) + 2

    def test_invalid_indices_raise_value_error(self):
        import pytest
        from aiida_uranium_workflow.utils.defects import apply_defect_operations

        host = self._host()
        for ops in (
            [{"op": "remove", "site_index": 1}, {"op": "remove", "site_index": 1}],
            [{"op": "remove", "site_index": 99}],
            [{"op": "remove", "site_index": -1}],
            [{"op": "unknown"}],
        ):
            with pytest.raises(ValueError):
                apply_defect_operations(host, ops)

    def test_defect_centers_cartesian_legacy_and_multi(self):
        import numpy as np
        from aiida_uranium_workflow.utils.defects import defect_centers_cartesian

        host = self._host()
        legacy = defect_centers_cartesian(host, {"type": "vacancy", "site_index": 3})
        assert len(legacy) == 1
        assert np.allclose(legacy[0], np.asarray(host.sites[3].position))
        multi = defect_centers_cartesian(host, {
            "operations": [
                {"op": "remove", "site_index": 2},
                {"op": "insert", "fractional": [0.5, 0.25, 0.0]},
            ]
        })
        assert len(multi) == 2
        cell = np.asarray(host.cell)
        assert np.allclose(multi[0], np.asarray(host.sites[2].position))
        assert np.allclose(multi[1], np.array([0.5, 0.25, 0.0]) @ cell)

    def test_multi_selective_dynamics_flags_union_and_off(self):
        from aiida_uranium_workflow.utils.defects import multi_selective_dynamics_flags

        host = self._host()
        centers = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]  # second center near atom at (4,0,0) by min image
        flags = multi_selective_dynamics_flags(host, centers, 1.2)
        assert flags is not None and len(flags) == len(host.sites)
        assert flags[0] == [True, True, True]
        assert flags[2] == [True, True, True]  # atom at (2,0,0) is 1.0 A from (3,0,0)
        assert flags[3] == [False, False, False]  # atom at (0,2,0) is outside both spheres
        assert multi_selective_dynamics_flags(host, centers, 0.0) is None
        assert multi_selective_dynamics_flags(host, [], 3.5) is None
