from __future__ import annotations

from ..scan import smear_report, gather_scan
from aiida import orm
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory
from itertools import product

import xml.etree.ElementTree as ET
from aiida_uranium_workflow.utils.labels import format_smear_label

ChildWorkChain = WorkflowFactory("vasp.v2.vasp")


class VaspSmearWorkChain(WorkChain):
    """Sweep over ``(ismear, sigma)`` combinations and gather the electronic
    entropy.

    The sweep grid arrives through two list inputs named after the INCAR
    tags they drive — and after the matching keys of the protocol section
    in ``parameters/smear.yml``::

        smear_list    # ISMEAR integers
        sigma_list    # the unit is eV
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.expose_inputs(
            ChildWorkChain,
            include=[
                "code",
                "structure",
                "kpoints_spacing",
                "kpoints",
                "parameters",
                "potential_family",
                "potential_mapping",
                "ldau_mapping",
                "calc",
            ],
        )
        spec.input(
            "smear_list",
            valid_type=orm.List,
            help="List of ISMEAR integers for VASP.",
        )
        spec.input(
            "sigma_list",
            valid_type=orm.List,
            help="List of sigma values (in eV) for VASP.",
        )
        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.submit_children,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "smear scan completed successfully.")
        spec.exit_code(
            300, "ERROR_CHILD", "At least a single child calculation failed."
        )
        spec.exit_code(305, "ERROR_PARSER", "Failed to parse electronic entropy.")

    def submit_children(self):
        """Submit one VASP run for every (ismear, sigma) pair."""
        smear_list = self.inputs.smear_list.get_list()
        sigma_list = self.inputs.sigma_list.get_list()

        planned = list(product(smear_list, sigma_list))
        self.ctx.smear_pairs = planned

        base_inputs = self.exposed_inputs(ChildWorkChain, agglomerate=True)

        for smear, sigma in planned:
            label = format_smear_label(smear, sigma)

            param_dict = base_inputs.parameters.get_dict()
            incar = param_dict.setdefault("incar", {})
            incar["ismear"] = smear
            incar["sigma"] = sigma

            child_inputs = dict(base_inputs)
            child_inputs["parameters"] = orm.Dict(param_dict)
            child_inputs["metadata"] = {"label": label}
            child_inputs["calc"] = {
                **base_inputs.get("calc", {}),
            }
            if hasattr(self.inputs, "kpoints"):
                child_inputs["kpoints"] = self.inputs.kpoints
                if "kpoints_spacing" in child_inputs:
                    del child_inputs["kpoints_spacing"]

            running = self.submit(ChildWorkChain, **child_inputs)

            self.to_context(**{label: running})

    def gather_results(self):
        labels = (format_smear_label(*pair) for pair in self.ctx.smear_pairs)
        return gather_scan(self, labels, parse_and_gather_smear_results)


@calcfunction
def parse_and_gather_smear_results(child_pks):
    """Package the vasp smear rows in the existing AiiDA output schema."""
    children = (orm.load_node(pk) for pk in child_pks.get_list())
    return orm.Dict(dict=smear_report(children, "vasp", _entropy))


def _entropy(retrieved):
    """Final electronic step of the static VASP calculation, in eV."""
    with retrieved.open("vasprun.xml") as stream:
        calculation = ET.parse(stream).getroot().find("calculation")
    if calculation is None:
        return None
    values = calculation.findall('scstep/energy/i[@name="eentropy"]')
    return float(values[-1].text) if values else None
