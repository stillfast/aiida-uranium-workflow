from __future__ import annotations

from ..scan import convergence_report, gather_scan, convergence_grid
from aiida import orm
from aiida_uranium_workflow.input_builders.base_workchain import sampling_inputs
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory
from aiida_uranium_workflow.utils.labels import format_abacus_convergence_label

ChildWorkChain = WorkflowFactory("abacus.base")


class AbacusConvergenceWorkChain(WorkChain):
    """Sweep over ``(ecutwfc, kpoints_distance)`` combinations and gather the
    electronic entropy.

    Outline:  submit_children → gather_results

    Exit codes
    ----------
    * 0   ``SUCCESS``              — sweep completed normally.
    * 300 ``ERROR_CHILD``          — a child calculation failed.
    * 305 ``ERROR_PARSER``         — failed to parse electronic entropy.
      mode; the outline ran to ``submit_children`` and the planned
      ``(ecutwfc, kpoints_distance)`` sweep was recorded, but no CalcJob was
      launched.
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.expose_inputs(
            ChildWorkChain,
            include=(
                "abacus",
                "kpoints_distance",
                "pseudo_family",
                "abacus.metadata",
                "kpoints",
            ),
        )

        spec.input(
            "ecutwfc_list",
            valid_type=orm.List,
            help="List of ABACUS ecutwfc values in Ry.",
        )
        spec.input(
            "kpoints_distance_list",
            valid_type=orm.List,
            required=False,
            help="List of kpoints_distance values in A^-1.",
        )
        spec.input(
            "kpoints_list",
            valid_type=orm.List,
            required=False,
            help="List of kpoints values for ABACUS.",
        )
        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.submit_children,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "smear scan completed successfully.")
        spec.exit_code(300, "ERROR_CHILD", "A child calculation failed.")
        spec.exit_code(305, "ERROR_PARSER", "Failed to parse electronic entropy.")

    def submit_children(self):
        """Submit one child WorkChain per (ecutwfc, kpoints) pair.

        Supports two modes:
        - kpoints_distance_list: List of kpoints distance values (A^-1)
        - kpoints_list: List of kpoints mesh tuples, e.g. [(2,2,2), (4,4,4)]

        Only one of the two inputs should be provided.
        """
        mode, planned = convergence_grid(self.inputs, "abacus")
        self.ctx.convergence_mode = mode
        self.ctx.convergence_pairs = planned

        for ecutwfc, kpoints_val in planned:
            abacus_block = self.inputs.abacus

            if "parameters" not in abacus_block:
                self.report(
                    f"no parameters under self.inputs.abacus; "
                    f"available keys: {sorted(abacus_block.keys())}"
                )
                continue

            label = format_abacus_convergence_label(ecutwfc, kpoints_val)

            param_dict = abacus_block.parameters.get_dict()
            param_dict.setdefault("input", {})["ecutwfc"] = ecutwfc

            child_inputs = {
                "abacus": {
                    **abacus_block,
                    "parameters": orm.Dict(param_dict),
                },
                "metadata": {"label": label},
                "pseudo_family": self.inputs.pseudo_family,
            }

            child_inputs.update(
                sampling_inputs({f"kpoints_{mode}": kpoints_val}, "kpoints_distance")
            )

            try:
                running = self.submit(ChildWorkChain, **child_inputs)
            except Exception as exc:
                self.report(
                    f"submission failed for ecutwfc={ecutwfc}, kpoints={kpoints_val}: {exc}"
                )
                raise

            self.report(
                f"submitted child pk={running.pk} for ecutwfc={ecutwfc}, kpoints={kpoints_val}"
            )
            self.to_context(**{label: running})

    def gather_results(self):
        mode, pairs = convergence_grid(self.inputs, "abacus")
        labels = (format_abacus_convergence_label(*pair) for pair in pairs)
        return gather_scan(
            self,
            labels,
            parse_and_gather_convergence_results,
            kpoints_mode=orm.Str(mode),
        )


@calcfunction
def parse_and_gather_convergence_results(child_pks, kpoints_mode=None):
    """Package the abacus convergence rows in the existing AiiDA output schema."""
    children = (orm.load_node(pk) for pk in child_pks.get_list())
    return orm.Dict(dict=convergence_report(children, "abacus", kpoints_mode))
