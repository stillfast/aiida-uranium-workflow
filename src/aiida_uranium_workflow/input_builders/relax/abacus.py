"""ABACUS input builder for the relax workflow.

Reads the SCF base from ``parameters/abacus/scf.yml`` and the
volume-relax settings from the workflow protocol
(``parameters/relax.yml``'s ``abacus`` block), then assembles inputs
for the **plugin** ``abacus.relax`` WorkChain
(:class:`aiida_abacus.workflows.relax.AbacusRelaxWorkChain`) — no
custom WorkChain is needed.
"""

from __future__ import annotations

from ..base import filter_scheduler_options, SoftwareAdapter
from typing import Any
from ..base_workchain import abacus_sampling


class AbacusRelaxAdapter(SoftwareAdapter):
    """Translate a ParamBundle into the plugin ``abacus.relax`` inputs."""

    name = "abacus"

    def _workchain_entry_point(self) -> str:
        return "abacus.relax"

    def _build_workchain_inputs(self, structure) -> dict[str, Any]:
        from aiida import orm

        import copy

        params = copy.deepcopy(self.software_params["parameters"])

        # The relax settings (volume-only) come from the protocol's
        # abacus block; the SCF base from the scf.yml preset.
        relax_proto = dict(self.workflow_data.get("abacus", {}) or {})

        # ABACUS calculation mode must be a cell-relax one so the
        # volume can change (RelaxType.VOLUME). The protocol does not
        # carry 'calculation' — the preset does; force it here.
        params["input"]["calculation"] = "cell-relax"

        options = filter_scheduler_options(
            self.metadata.get("options", {}),
            entry_point=self._workchain_entry_point(),
            backend=self.name,
        )

        base: dict[str, Any] = {
            "abacus": {
                "code": orm.load_code(self.code_label),
                "parameters": orm.Dict(params),
                "metadata": {"options": options} if options else {},
            },
        }
        base.update(abacus_sampling(self.software_params))
        inputs: dict[str, Any] = {
            "structure": structure,
            "base": base,
            "relax_settings": orm.Dict(dict=relax_proto),
        }
        # Optional top-level relax controls.
        for key, port in (
            ("meta_convergence", orm.Bool),
            ("volume_convergence", orm.Float),
            ("max_meta_convergence_iterations", orm.Int),
        ):
            if key in relax_proto:
                inputs[key] = port(relax_proto[key])
        return inputs

    def _prepare_workflow_inputs(self):
        return [], []

    # ``adapt`` uses the base implementation, which submits the plugin
    # WorkChain resolved from ``_workchain_entry_point`` ("abacus.relax").
