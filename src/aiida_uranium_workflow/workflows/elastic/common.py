"""Shared elastic fit provenance and energy-strain sampling."""

from aiida import orm
from aiida.engine import calcfunction, WorkChain
from aiida_uranium_workflow.utils.elastic import fit_elastic_data
from math import isfinite


@calcfunction
def fit_result(fit_data):
    """Keep all fit inputs together on one incoming Dict link."""
    return orm.Dict(dict=fit_elastic_data(fit_data.get_dict()))


class EnergyElasticWorkChain(WorkChain):
    """Backends supply energy_ev(child) and the minimum sample count."""

    def generate_deformations(self):
        """Create the deformed structures and record their strains."""
        from aiida_uranium_workflow.utils.elastic import (
            apply_deformation_matrix,
            generate_deformations,
        )

        def values(key):
            return self.inputs[key].get_list() if key in self.inputs else []

        norm, shear, combined = map(
            values, ("norm_strains", "shear_strains", "combined_strains")
        )
        deformations = generate_deformations(norm, shear, combined)
        self.ctx.strain_voigts = [d[0] for d in deformations]
        self.ctx.deformation_labels = [d[2] for d in deformations]
        self.ctx.deformed_structures = [
            apply_deformation_matrix(self.inputs.structure, d[1]) for d in deformations
        ]
        self.report(
            f"generated {len(deformations)} deformed structures "
            f"(norm={norm}, shear={shear}, combined={len(combined)} modes)"
        )

    def gather_results(self):
        """Collect the total energies and fit the elastic tensor."""
        from aiida_uranium_workflow.utils.elastic import crystal_system_of

        strain_voigts = []
        energies_ev = []
        missing = []
        for idx in range(len(self.ctx.deformed_structures)):
            child = getattr(self.ctx, f"scf_{idx}", None)
            energy = None
            if child is not None and child.is_finished_ok:
                try:
                    energy = self.energy_ev(child)
                except (AttributeError, KeyError, TypeError, ValueError):
                    energy = None
            if energy is None or not isfinite(energy):
                missing.append(idx)
                continue
            # Keep strain and energy paired: a dropped cell must never shift
            # the strain of the cells after it.
            strain_voigts.append(self.ctx.strain_voigts[idx].tolist())
            energies_ev.append(float(energy))

        if missing:
            self.report(f"no energy from cells {missing}")
            if (
                "allow_missing" not in self.inputs
                or not self.inputs.allow_missing.value
            ):
                return self.exit_codes.ERROR_CHILD
        if len(energies_ev) < self.min_points:
            self.report(
                f"only {len(energies_ev)}/{len(self.ctx.deformed_structures)} energies "
                f"available — need at least {self.min_points} for a fit"
            )
            return self.exit_codes.ERROR_PARSER

        data = dict(
            strain_voigts=strain_voigts,
            energies_ev=energies_ev,
            volume_ang3=self.inputs.structure.get_cell_volume(),
            crystal_system=crystal_system_of(self.inputs.structure),
        )
        if "allow_missing" in self.inputs:
            data["missing_indices"] = missing
        self.out("output_parameters", fit_result(orm.Dict(dict=data)))
