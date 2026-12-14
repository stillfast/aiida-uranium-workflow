"""VASP input builder for the defect workflow.

Reads the SCF base from ``parameters/vasp/scf.yml`` (``parameters.incar``,
``potential_family`` / ``potential_mapping``, ``kpoints_spacing`` or
``kpoints_mesh``) and the defect settings (supercell matrix, defect
definition, relax/scf mode, relax settings and the ``relax`` block) from the
workflow protocol (``parameters/defects.yml``'s ``vasp`` section), then
assembles inputs for
:class:`aiida_uranium_workflow.workflows.defects.vasp.VaspDefectsWorkChain`.
"""

from __future__ import annotations

import copy

from ..base import SoftwareAdapter, filter_scheduler_options

from aiida_uranium_workflow.utils.defects import normalize_supercell_cells
from typing import Any, Dict


class VaspDefectsAdapter(SoftwareAdapter):
    """Translate a ParamBundle into the VASP defect WorkChain inputs."""

    name = "vasp"

    def _workchain_entry_point(self) -> str:
        return "uranium.defects.vasp"

    def _build_workchain_inputs(self, structure) -> dict[str, Any]:
        from aiida import orm

        preset = dict(self.software_params)
        params = copy.deepcopy(preset.get("parameters", {}))
        if not isinstance(params, dict) or not isinstance(params.get("incar"), dict):
            raise ValueError(
                "VASP defect preset is missing 'parameters.incar' — the SCF "
                "base can't be built (see parameters/vasp/scf.yml)."
            )
        if "potential_family" not in preset or "potential_mapping" not in preset:
            raise ValueError(
                "VASP defect preset is missing 'potential_family' and/or "
                "'potential_mapping' (see parameters/vasp/scf.yml)."
            )

        proto = dict(self.workflow_data.get("vasp", {}) or {})
        if "defect" not in proto:
            raise ValueError(
                "VASP defect preset is missing 'defect' — define "
                "{'type': 'vacancy'|'interstitial', ...} in parameters/defects.yml."
            )

        options = filter_scheduler_options(
            self.metadata.get("options", {}),
            entry_point=self._workchain_entry_point(),
            backend=self.name,
        )

        vasp: Dict[str, Any] = {
            "code": orm.load_code(self.code_label),
            "parameters": orm.Dict(dict=params),
            "potential_family": orm.Str(str(preset["potential_family"])),
            "potential_mapping": orm.Dict(dict=dict(preset["potential_mapping"])),
            # No automatic restart of expensive supercell SCFs (same policy
            # as the ABACUS backend).
            "max_iterations": orm.Int(0),
            "clean_workdir": orm.Bool(False),
        }
        if options:
            # The VaspWorkChain carries the CalcJob's scheduler options in
            # its ``calc`` namespace.
            vasp["calc"] = {"metadata": {"options": options}}
        if "kpoints_spacing" in preset:
            vasp["kpoints_spacing"] = orm.Float(float(preset["kpoints_spacing"]))
        elif "kpoints_mesh" in preset:
            from aiida.plugins import DataFactory

            kpoints = DataFactory("core.array.kpoints")()
            kpoints.set_kpoints_mesh(list(preset["kpoints_mesh"]))
            vasp["kpoints"] = kpoints
        if preset.get("ldau_mapping"):
            vasp["ldau_mapping"] = orm.Dict(dict=dict(preset["ldau_mapping"]))

        inputs: dict[str, Any] = {
            "structure": structure,
            "base": {"vasp": vasp},
            "defect": orm.Dict(dict=dict(proto["defect"])),
            "wf_parameters": orm.Dict(
                dict=dict(proto.get("wf_parameters") or {"mode": "scf"})
            ),
        }
        # Supercell matrices: a single matrix (legacy key) or a list for a
        # supercell-size scan (``supercell_matrices`` / a list under
        # ``supercell_matrix``).
        spec = proto.get("supercell_cells")
        if spec is None:
            spec = proto.get("supercell_matrices")
        if spec is None:
            spec = proto.get("supercell_matrix")
        cells = normalize_supercell_cells(spec)
        if cells and all(set(cell) == {"matrix"} for cell in cells):
            matrices = [cell["matrix"] for cell in cells]
            if len(matrices) == 1:
                inputs["supercell_matrix"] = orm.List(list=matrices[0])
            else:
                inputs["supercell_matrices"] = orm.List(list=matrices)
        elif cells:
            inputs["supercell_cells"] = orm.List(list=cells)
        if "relax_settings" in proto:
            inputs["relax_settings"] = orm.Dict(dict=dict(proto["relax_settings"]))
        # Optional ``relax`` block (SCF parameters of the relax leg), same
        # semantics as the ABACUS backend: the final static then uses the
        # untouched preset so host and defect energies match.
        if proto.get("relax"):
            inputs["relax"] = orm.Dict(dict=dict(proto["relax"]))
        return inputs

    def _prepare_workflow_inputs(self):
        return [], []
