"""QE (Quantum ESPRESSO) magmom WorkChain.

Sweeps over a list of initial magnetic configurations (per-species
``starting_magnetization`` values, e.g. ``{"U": 0.0}`` / ``{"U": 4.0}``)
and gathers the resulting magnetism from each ``PwBaseWorkChain`` child
(collinear, nspin=2 — non-collinear/SOC configurations are seeded via
``starting_magnetization`` + ``angle1``/``angle2`` in the SCF preset).

Outline:  submit_children → gather_results

Exit codes
----------
* 0   ``SUCCESS``     — sweep completed normally.
* 300 ``ERROR_CHILD`` — a child calculation failed.
* 305 ``ERROR_PARSER``— failed to parse magnetism outputs.
"""

from __future__ import annotations

from ..scan import gather_scan
from .common import magnetic_report
from aiida import orm
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory
from aiida_uranium_workflow.utils.labels import format_magmom_label

ChildWorkChain = WorkflowFactory("quantumespresso.pw.base")


class QeMagmomWorkChain(WorkChain):
    """Sweep over initial magnetizations and gather QE magnetism outputs."""

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.expose_inputs(
            ChildWorkChain,
            include=[
                "pw",
                "kpoints",
                "kpoints_distance",
            ],
        )

        spec.input(
            "magmom_list",
            valid_type=orm.List,
            required=True,
            help=(
                "List of per-species initial magnetizations, one entry "
                "per child calculation, e.g. [{'U': 0.0}, {'U': 4.0}]. "
                "Each entry is injected as QE SYSTEM.starting_magnetization."
            ),
        )

        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.submit_children,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "magmom scan completed successfully.")
        spec.exit_code(300, "ERROR_CHILD", "A child calculation failed.")
        spec.exit_code(305, "ERROR_PARSER", "Failed to parse magnetism.")

    def submit_children(self):
        """Submit one PwBaseWorkChain per magmom configuration."""
        from copy import deepcopy

        base_inputs = self.exposed_inputs(ChildWorkChain, agglomerate=True)
        pw_base = dict(base_inputs.get("pw", {}))

        for idx, mag_value in enumerate(self.inputs.magmom_list.get_list()):
            label = format_magmom_label(mag_value, index=idx)

            params = deepcopy(pw_base["parameters"].get_dict())
            system = params.setdefault("SYSTEM", {})
            # SOC (non-collinear) seeds are configured in the SCF preset
            # (``noncolin`` / ``lspinorb`` / ``nspin=1``); only the
            # collinear sweep forces nspin=2 here. The per-species
            # magnetisation magnitude goes into starting_magnetization;
            # reserved per-species angle keys (angle1/angle2, degrees)
            # are forwarded for the SOC direction.
            reserved = {"angle1", "angle2"}
            magnitudes = {k: v for k, v in dict(mag_value).items() if k not in reserved}
            system["starting_magnetization"] = magnitudes
            is_soc = bool(system.get("lspinorb")) or bool(system.get("noncolin"))
            if is_soc:
                for key in reserved:
                    if key in mag_value:
                        system[key] = dict(mag_value[key])
            else:
                system["nspin"] = 2  # collinear sweep

            child_inputs = {
                **base_inputs,
                "pw": {
                    **pw_base,
                    "parameters": orm.Dict(dict=params),
                },
                "metadata": {"label": label},
            }
            running = self.submit(ChildWorkChain, **child_inputs)
            self.report(f"submitted child pk={running.pk} for magmom={mag_value}")
            self.to_context(**{label: running})

    def gather_results(self):
        entries = self.inputs.magmom_list.get_list()
        labels = (
            format_magmom_label(value, index=i) for i, value in enumerate(entries)
        )
        return gather_scan(self, labels, parse_and_gather_qe_magmom_results)


@calcfunction
def parse_and_gather_qe_magmom_results(child_pks):
    """Parse magnetic moments and child energies (eV) in sweep order."""
    from aiida_uranium_workflow.utils.parsers.child import QePwChildParser

    return magnetic_report(child_pks, "qe", QePwChildParser(), _gather_qe_magmom_legacy)


def _gather_qe_magmom_legacy(child_pks) -> orm.Dict:
    """Legacy pk-keyed gather layout (pre-schema WorkChain nodes)."""
    from aiida.orm import load_node

    magnetization = {}
    absolute_magnetization = {}
    atomic_moments = {}
    final_energy = {}
    wall_time_seconds = {}
    status = {}

    for pk in child_pks.get_list():
        child = load_node(pk)
        status[pk] = int(child.exit_status) if child.exit_status is not None else -1
        if not child.is_finished_ok:
            continue

        try:
            para = child.outputs.output_parameters.get_dict()
        except (AttributeError, KeyError):
            continue

        magnetization[pk] = para.get("total_magnetization")
        absolute_magnetization[pk] = para.get("absolute_magnetization")
        atomic_moments[pk] = para.get("atomic_magnetic_moments")
        final_energy[pk] = para.get("energy")

        try:
            wall_time_seconds[pk] = float(para.get("wall_time_seconds"))
        except (TypeError, ValueError):
            pass

    return orm.Dict(
        dict={
            "magnetization": magnetization,
            "absolute_magnetization": absolute_magnetization,
            "atomic_magnetic_moments": atomic_moments,
            "final_energy": final_energy,
            "wall_time_seconds": wall_time_seconds,
            "status": status,
        }
    )
