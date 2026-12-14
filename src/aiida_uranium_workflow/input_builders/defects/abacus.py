"""ABACUS input builder for the defect workflow.

Reads the SCF base from ``parameters/abacus/scf.yml`` and the defect
settings (supercell matrix, defect definition, relax/scf mode, chemical
potentials) from the workflow protocol (``parameters/defects.yml``'s
``abacus`` block), then assembles inputs for
:class:`aiida_uranium_workflow.workflows.defects.abacus.AbacusDefectsWorkChain`.
"""

from __future__ import annotations

from ..base import filter_scheduler_options, SoftwareAdapter
from typing import Any

from aiida_uranium_workflow.utils.defects import normalize_supercell_cells

import copy


class AbacusDefectsAdapter(SoftwareAdapter):
    """Translate a ParamBundle into the ABACUS defect WorkChain inputs."""

    name = "abacus"

    def _workchain_entry_point(self) -> str:
        return "uranium.defects.abacus"

    def _build_workchain_inputs(self, structure) -> dict[str, Any]:
        from aiida import orm

        proto = dict(self.workflow_data.get("abacus", {}) or {})
        if "defect" not in proto:
            raise ValueError(
                "ABACUS defect preset is missing 'defect' — define "
                "{'type': 'vacancy'|'interstitial', ...} in parameters/defects.yml."
            )

        params = copy.deepcopy(self.software_params["parameters"])
        options = filter_scheduler_options(
            self.metadata.get("options", {}), entry_point=self._workchain_entry_point(), backend=self.name
        )

        base: dict[str, Any] = {
            "abacus": {
                "code": orm.load_code(self.code_label),
                "parameters": orm.Dict(params),
                "metadata": {"options": options} if options else {},
            },
        }
        if "kpoints_distance" in self.software_params:
            base["kpoints_distance"] = orm.Float(
                float(self.software_params["kpoints_distance"])
            )
        elif "kpoints_mesh" in self.software_params:
            from aiida.plugins import DataFactory

            KpointsData = DataFactory("core.array.kpoints")
            kpoints_mesh = KpointsData()
            kpoints_mesh.set_kpoints_mesh(list(self.software_params["kpoints_mesh"]))
            base["kpoints"] = kpoints_mesh
        if "pseudo_family" in self.software_params:
            base["pseudo_family"] = orm.Str(str(self.software_params["pseudo_family"]))

        inputs: dict[str, Any] = {
            "structure": structure,
            "base": base,
            "defect": orm.Dict(dict=dict(proto["defect"])),
            "wf_parameters": orm.Dict(
                dict=dict(proto.get("wf_parameters") or {"mode": "scf"})
            ),
        }
        # Same options as a REGULAR input: ``base.abacus.metadata.options``
        # is nested inside the WorkChain's dynamic ``base`` namespace, which
        # AiiDA does not persist, so ``get_builder_restart()`` would silently
        # drop the queue and a resubmitted WorkChain would send its children
        # out with AiiDA's defaults (1 MPI rank, no partition).
        if options:
            inputs["options"] = orm.Dict(dict=dict(options))
        # Supercell matrices: a single matrix (legacy key) or a list for a
        # supercell-size scan (``supercell_matrices`` / a list under
        # ``supercell_matrix``). Normalised here so the WorkChain always
        # gets a well-formed value.
        spec = proto.get("supercell_cells")
        if spec is None:
            spec = proto.get("supercell_matrices")
        if spec is None:
            spec = proto.get("supercell_matrix")
        cells = normalize_supercell_cells(spec)
        if cells and all(set(cell) == {"matrix"} for cell in cells):
            # plain matrices → legacy inputs (one matrix per cell)
            matrices = [cell["matrix"] for cell in cells]
            if len(matrices) == 1:
                inputs["supercell_matrix"] = orm.List(list=matrices[0])
            else:
                inputs["supercell_matrices"] = orm.List(list=matrices)
        elif cells:
            inputs["supercell_cells"] = orm.List(list=cells)
        if "relax_settings" in proto:
            inputs["relax_settings"] = orm.Dict(dict=dict(proto["relax_settings"]))
        # Opt-in precision switch: scf_thr = k × N_atom per host/defect
        # cell. Lives in the workflow protocol (parameters/defects.yml),
        # NOT in the ABACUS preset — it is a workflow-level knob and must
        # never leak into the ABACUS INPUT file as a keyword.
        if proto.get("scf_thr_per_atom") is not None:
            inputs["scf_thr_per_atom"] = orm.Float(
                float(proto["scf_thr_per_atom"])
            )
        # Optional SCF-parameter override for the RELAX leg (relax mode
        # only) — forwarded verbatim; the WorkChain merges it over the
        # relax ``base.abacus.parameters.input`` and then adds a final SCF
        # with the untouched preset (host-consistent energies).
        if proto.get("relax"):
            inputs["relax"] = orm.Dict(dict=dict(proto["relax"]))
        # Optional seed for the defective cell: a pk / uuid of a stored
        # StructureData. With the same parameters / k-points / scheduler
        # options as the run that produced it, the relax leg becomes an
        # AiiDA cache hit instead of a 30-40 h recomputation.
        seed = proto.get("defect_structure")
        if seed is not None:
            inputs["defect_structure"] = orm.load_node(seed)
        return inputs

    def _prepare_workflow_inputs(self):
        return [], []
