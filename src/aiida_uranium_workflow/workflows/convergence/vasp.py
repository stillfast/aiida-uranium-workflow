from __future__ import annotations

from ..scan import convergence_report, gather_scan, convergence_grid
from aiida import orm
from aiida_uranium_workflow.input_builders.base_workchain import sampling_inputs
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory

from aiida_uranium_workflow.utils.labels import (
    format_vasp_convergence_label,
)

ChildWorkChain = WorkflowFactory("vasp.v2.vasp")


class VaspConvergenceWorkChain(WorkChain):
    """Sweep over ``(encut, kpoints_spacing)`` combinations and gather the total energy."""

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.expose_inputs(
            ChildWorkChain,
            include=[
                "code",
                "structure",
                "kpoints",
                "kpoints_spacing",
                "parameters",
                "potential_family",
                "potential_mapping",
                "ldau_mapping",
                "calc",
            ],
        )
        spec.input(
            "kpoints_spacing_list",
            valid_type=orm.List,
            required=False,
            help="List of kpoints spacing values for VASP. the unit is A-1/2pi",
        )
        spec.input(
            "kpoints_list",
            valid_type=orm.List,
            required=False,
            help="List of kpoints values for VASP.",
        )
        spec.input(
            "encut_list",
            valid_type=orm.List,
            help="List of encut values (in eV) for VASP.",
        )
        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.submit_children,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "convergence scan completed successfully.")
        spec.exit_code(
            300, "ERROR_CHILD", "At least a single child calculation failed."
        )
        spec.exit_code(305, "ERROR_PARSER", "Failed to parse total energy.")

    def submit_children(self):
        """Submit one VASP run for every (encut, kpoints) pair.

        Supports two modes:
        - kpoints_spacing_list: List of kpoints spacing values (A^-1 * 2pi)
        - kpoints_list: List of kpoints mesh tuples, e.g. [(2,2,2), (4,4,4)]

        Only one of the two inputs should be provided.
        """
        mode, planned = convergence_grid(self.inputs, "vasp")
        self.ctx.convergence_mode = mode
        self.ctx.convergence_pairs = planned

        base_inputs = self.exposed_inputs(ChildWorkChain, agglomerate=True)

        for kpoints_val, encut in planned:
            label = format_vasp_convergence_label(kpoints_val, encut)

            param_dict = base_inputs.parameters.get_dict()
            incar = param_dict.setdefault("incar", {})
            incar["encut"] = encut

            child_inputs = dict(base_inputs)
            child_inputs["parameters"] = orm.Dict(param_dict)

            child_inputs.pop("kpoints_spacing", None)
            child_inputs.pop("kpoints", None)
            child_inputs.update(
                sampling_inputs({f"kpoints_{mode}": kpoints_val}, "kpoints_spacing")
            )

            child_inputs["metadata"] = {"label": label}
            child_inputs["calc"] = {
                **base_inputs.get("calc", {}),
            }

            running = self.submit(ChildWorkChain, **child_inputs)

            self.to_context(**{label: running})

    def gather_results(self):
        mode, pairs = convergence_grid(self.inputs, "vasp")
        labels = (format_vasp_convergence_label(*pair) for pair in pairs)
        return gather_scan(
            self,
            labels,
            parse_and_gather_convergence_results,
            kpoints_mode=orm.Str(mode),
        )


@calcfunction
def parse_and_gather_convergence_results(child_pks, kpoints_mode=None):
    """Package the vasp convergence rows in the existing AiiDA output schema."""
    children = (orm.load_node(pk) for pk in child_pks.get_list())
    return orm.Dict(dict=convergence_report(children, "vasp", kpoints_mode))
