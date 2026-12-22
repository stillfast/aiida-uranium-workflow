"""ABACUS smear WorkChain (standard AiiDA ``WorkChain``).

Mirrors the file layout of ``aiida_abacus.workflows.base``:

* :class:`AbacusSmearWorkChain` — sweeps over
  ``(smearing_method, smearing_sigma)``

The sweep grid arrives through two list inputs named after the ABACUS
keywords they drive — and after the matching keys of the protocol
section in ``parameters/smear.yml``::

    smearing_method_list    # ABACUS smearing_method keywords
    smearing_sigma_list     # the unit is Ry

The actual AiiDA ``inputs`` dict is assembled by
:class:`aiida_uranium_workflow.input_builders.AbacusAdapter`.

Note
----
The abacus WorkChain is registered under the entry-point
``uranium.smear.abacus``.  Falling back to the plugin-provided
``AbacusBaseWorkChain`` allows the workflow to be submitted before the
full ``*SmearWorkChain`` class is published as an entry point.

Dry-run support
----------------
Setting the standard AiiDA flag ``metadata.dry_run = True`` on submit
is honoured in two ways:

1. The top-level ``engine.submit()`` dispatches to ``run_get_node()``
   so the workchain outline runs synchronously.
2. ``AbacusSmearWorkChain.submit_children`` records the planned
   ``(smear, sigma)`` pairs into ``self.ctx.smear_pairs`` and exits
   the outline via the ``DRY_RUN_SUCCESS`` exit code without ever
   submitting a CalcJob — so no scheduler / transport action happens.

Tests therefore only need a valid AiiDA profile; the configured
``Computer`` does not need to actually accept SSH connections.
"""

from __future__ import annotations

from ..scan import smear_report, gather_scan
from aiida import orm
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory
from itertools import product
from aiida_uranium_workflow.utils.labels import format_smear_label

ChildWorkChain = WorkflowFactory("abacus.base")


class AbacusSmearWorkChain(WorkChain):
    """Sweep over ``(smearing_method, smearing_sigma)`` combinations and gather
    the electronic entropy.

    Outline:  submit_children → gather_results

    Exit codes
    ----------
    * 0   ``SUCCESS``              — sweep completed normally.
    * 300 ``ERROR_CHILD``          — a child calculation failed.
    * 305 ``ERROR_PARSER``         — failed to parse electronic entropy.
    * 404 ``DRY_RUN_SUCCESS``      — submitted in ``metadata.dry_run``
      mode; the outline ran to ``submit_children`` and the planned
      ``(smear, sigma)`` sweep was recorded, but no CalcJob was
      launched.
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.expose_inputs(
            ChildWorkChain,
            include=(
                "abacus",
                "kpoints",
                "kpoints_distance",
                "pseudo_family",
                "abacus.metadata",
            ),
        )

        spec.input(
            "smearing_method_list",
            valid_type=orm.List,
            help="List of ABACUS ``smearing_method`` keywords "
            "(gauss / mp / mp2 / mv / fd).",
        )
        spec.input(
            "smearing_sigma_list",
            valid_type=orm.List,
            help="List of ABACUS ``smearing_sigma`` values in Ry.",
        )
        spec.input("metadata.dry_run", valid_type=bool, required=False, non_db=True)
        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.submit_children,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "smear scan completed successfully.")
        spec.exit_code(300, "ERROR_CHILD", "A child calculation failed.")
        spec.exit_code(305, "ERROR_PARSER", "Failed to parse electronic entropy.")
        spec.exit_code(
            404,
            "DRY_RUN_SUCCESS",
            "dry-run: workchain reached submit_children; no CalcJobs were launched.",
        )

    def _dry_run(self) -> bool:
        try:
            return bool(self.inputs.metadata.dry_run)
        except (AttributeError, KeyError):
            return False

    def submit_children(self):
        """Submit one child WorkChain per ``(smearing_method, sigma)`` pair."""
        smear_list = self.inputs.smearing_method_list.get_list()
        sigma_list = self.inputs.smearing_sigma_list.get_list()

        planned = list(product(smear_list, sigma_list))
        self.ctx.smear_pairs = planned

        if self._dry_run():
            self.report(
                f"dry-run: skipping child submission for {len(planned)} "
                f"(smear, sigma) pair(s)"
            )
            for smear, sigma in planned:
                self.report(f"dry-run: planned child for smear={smear}, sigma={sigma}")
            self.node.base.extras.set("dry_run", True)
            self.node.base.extras.set("smear_pairs", [list(p) for p in planned])
            return self.exit_codes.DRY_RUN_SUCCESS

        for smear, sigma in planned:
            abacus_block = self.inputs.abacus

            if "parameters" not in abacus_block:
                self.report(
                    f"no parameters under self.inputs.abacus; "
                    f"available keys: {sorted(abacus_block.keys())}"
                )
                continue

            label = format_smear_label(smear, sigma)

            param_dict = abacus_block.parameters.get_dict()
            param_dict.setdefault("input", {})["smearing_method"] = smear
            param_dict["input"]["smearing_sigma"] = sigma

            self.report(f"submitting child for smear={smear}, sigma={sigma}")

            child_inputs = {
                "abacus": {
                    **abacus_block,
                    "parameters": orm.Dict(param_dict),
                },
                "metadata": {"label": label},
                "pseudo_family": self.inputs.pseudo_family,
            }
            if hasattr(self.inputs, "kpoints"):
                child_inputs["kpoints"] = self.inputs.kpoints
            else:
                child_inputs["kpoints_distance"] = self.inputs.kpoints_distance

            try:
                running = self.submit(ChildWorkChain, **child_inputs)
            except Exception as exc:
                self.report(
                    f"submission failed for smear={smear}, sigma={sigma}: {exc}"
                )
                raise

            self.report(
                f"submitted child pk={running.pk} for smear={smear}, sigma={sigma}"
            )
            self.to_context(**{label: running})

    def gather_results(self):
        if self._dry_run():
            planned = self.ctx.get("smear_pairs") or []
            output = orm.Dict(dict={"dry_run": True, "smear_pairs": planned})
            output.store()
            self.out("output_parameters", output)
            return

        labels = (format_smear_label(*pair) for pair in self.ctx.smear_pairs)
        return gather_scan(self, labels, parse_and_gather_smear_results)


@calcfunction
def parse_and_gather_smear_results(child_pks):
    """Package the abacus smear rows in the existing AiiDA output schema."""
    children = (orm.load_node(pk) for pk in child_pks.get_list())
    return orm.Dict(dict=smear_report(children, "abacus", _entropy))


def _entropy(retrieved):
    """Last reported -TS in eV."""
    last = None
    with retrieved.open("OUT.aiida/running_scf.log") as log:
        for line in log:
            if "E_entropy(-TS)" in line and len(line.split()) >= 3:
                last = float(line.split()[2])
    return last
