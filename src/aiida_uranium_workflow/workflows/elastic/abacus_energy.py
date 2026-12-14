"""ABACUS elastic-constants WorkChain (energy method, clamped ion).

Same construction as the FLEUR elastic workchain: the 6x6 tensor is fit to
the Voigt quadratic form

    E(eps) = E0 + V*sigma0*eps + (V/2) * eps^T * C * eps

from the total energies of deformed cells. That is the only method FLEUR
shares (it prints no stress tensor), so running ABACUS the same way makes
the two numbers directly comparable instead of comparing a stress-method
constant with an energy-method one.

The strain set is the FLEUR one: 3 normal and 3 shear modes at every
``norm_strains`` / ``shear_strains`` magnitude, plus the combined modes
(e.g. ``eps1+eps2``) that probe the off-diagonal C12/C13/C23 — 44 cells for
the project strain set. The cell stays fixed at the strained lattice and
no internal relaxation runs (clamped-ion), again to match FLEUR; the
stress-method workchain (``uranium.elastic.abacus``) remains the
relaxed-ion counterpart and an independent cross-check.

Layout::

    inputs
    ├── base            (namespace) — AbacusBaseWorkChain inputs (SCF base)
    ├── structure       (StructureData) — reference cell, strains applied to it
    ├── norm_strains / shear_strains / combined_strains (List)
    ├── allow_missing   (Bool) — fit even when some cells failed (default True)
    outputs
    └── output_parameters (Dict) — elastic tensor + moduli (GPa)
"""

from __future__ import annotations

from aiida import orm
from aiida.engine import WorkChain, calcfunction
from aiida.plugins import WorkflowFactory

_PluginBaseWorkChain = WorkflowFactory("abacus.base")

#: Fewest (strain, energy) states the fit may use. The quadratic form has 21
#: independent constants plus E0, and the initial-stress block adds 6 linear
#: terms, so fewer states make the least-squares system underdetermined and
#: the fitted constants meaningless.
MIN_ENERGY_POINTS = 28


class AbacusEnergyElasticWorkChain(WorkChain):
    """Compute elastic constants of a structure with ABACUS (energy method)."""

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.input_namespace(
            "base",
            dynamic=True,
            help="AbacusBaseWorkChain inputs (``abacus`` namespace + k-points).",
        )
        spec.input("structure", valid_type=orm.StructureData, required=True)
        spec.input(
            "norm_strains",
            valid_type=orm.List,
            required=False,
            help="Normal strain magnitudes, e.g. [-0.01, -0.005, 0.005, 0.01].",
        )
        spec.input(
            "shear_strains",
            valid_type=orm.List,
            required=False,
            help="Shear strain magnitudes, e.g. [-0.01, -0.005, 0.005, 0.01].",
        )
        spec.input(
            "combined_strains",
            valid_type=orm.List,
            required=False,
            help=(
                "Voigt modes applied at every norm_strains magnitude, e.g. "
                "[1, 1, 0, 0, 0, 0] for the biaxial eps1+eps2. They probe the "
                "off-diagonal constants C12 / C13 / C23."
            ),
        )
        spec.input(
            "allow_missing",
            valid_type=orm.Bool,
            required=False,
            default=lambda: orm.Bool(True),
            help="Fit the tensor when some strain cells failed (default).",
        )

        spec.output("output_parameters", valid_type=orm.Dict, required=True)

        spec.outline(
            cls.generate_deformations,
            cls.submit_scfs,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "Elastic constants computed.")
        spec.exit_code(300, "ERROR_CHILD", "A strain cell failed.")
        spec.exit_code(305, "ERROR_PARSER", "Failed to fit the elastic tensor.")

    def generate_deformations(self):
        """Create the deformed structures and record their strains."""
        from aiida_uranium_workflow.utils.elastic import (
            apply_deformation_matrix,
            generate_deformations,
        )

        norm = list(self.inputs.norm_strains.get_list()) if "norm_strains" in self.inputs else []
        shear = (
            list(self.inputs.shear_strains.get_list()) if "shear_strains" in self.inputs else []
        )
        combined = (
            list(self.inputs.combined_strains.get_list())
            if "combined_strains" in self.inputs
            else []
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

    def _child_inputs(self, structure) -> dict:
        """Compose an ``abacus.base`` fixed-lattice SCF for a deformed cell."""
        base = dict(self.inputs.base)
        child_inputs = {key: value for key, value in base.items() if key != "abacus"}
        abacus = dict(base["abacus"])
        abacus["structure"] = structure
        child_inputs["abacus"] = abacus
        return child_inputs

    def submit_scfs(self):
        """Submit one fixed-lattice SCF per deformed structure."""
        for idx, structure in enumerate(self.ctx.deformed_structures):
            inputs = self._child_inputs(structure)
            inputs["metadata"] = {
                "label": f"elastic_energy_{idx:03d}_{self.ctx.deformation_labels[idx]}",
                "description": "Fixed-lattice SCF of a deformed structure",
            }
            running = self.submit(_PluginBaseWorkChain, **inputs)
            self.report(f"submitted {running.process_label} pk={running.pk} for {idx}")
            self.to_context(**{f"scf_{idx}": running})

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
                    energy = child.outputs.misc.get_dict().get("total_energy")
                except (AttributeError, KeyError):
                    energy = None
            if energy is None:
                missing.append(idx)
                continue
            # Keep strain and energy paired: a dropped cell must never shift
            # the strain of the cells after it.
            strain_voigts.append(self.ctx.strain_voigts[idx].tolist())
            energies_ev.append(float(energy))

        if missing:
            self.report(f"no energy from cells {missing}")
            if not self.inputs.allow_missing.value:
                return self.exit_codes.ERROR_CHILD
        if len(energies_ev) < MIN_ENERGY_POINTS:
            self.report(
                f"only {len(energies_ev)}/{len(self.ctx.deformed_structures)} energies "
                f"available — need at least {MIN_ENERGY_POINTS} for a fit"
            )
            return self.exit_codes.ERROR_PARSER

        self.out(
            "output_parameters",
            _fit_elastic_result(
                orm.Dict(
                    dict={
                        "strain_voigts": strain_voigts,
                        "energies_ev": energies_ev,
                        "volume_ang3": self.inputs.structure.get_cell_volume(),
                        "crystal_system": crystal_system_of(self.inputs.structure),
                        "missing_indices": missing,
                    }
                )
            ),
        )
        return None  # SUCCESS


@calcfunction
def _fit_elastic_result(fit_data):
    """Fit the tensor inside a calcfunction (provenance-safe)."""
    from aiida_uranium_workflow.utils.elastic import fit_elastic_from_energy

    data = fit_data.get_dict()
    result = fit_elastic_from_energy(
        data["strain_voigts"],
        data["energies_ev"],
        volume_ang3=float(data["volume_ang3"]),
        crystal_system=data.get("crystal_system"),
    )
    result["missing_indices"] = data["missing_indices"]
    return orm.Dict(dict=result)
