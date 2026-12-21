"""Shared AiiDA fixed-cell EOS scan for ABACUS and Quantum ESPRESSO."""

from aiida import orm
from aiida.engine import calcfunction, WorkChain

import numpy as np

EV_PER_A3_TO_GPA = 160.217733
MIN_EOS_POINTS = 4


def scale_structure(structure: orm.StructureData, scale: float) -> orm.StructureData:
    """Scale lattice and Cartesian positions together, retaining kinds and PBC."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("EOS lattice scale must be positive")
    scaled = structure.clone()
    scaled.reset_cell(np.asarray(structure.cell) * scale)
    scaled.reset_sites_positions(
        [np.asarray(site.position) * scale for site in structure.sites]
    )
    return scaled


@calcfunction
def _scan_cell(structure, scale):
    """Link a scan point to its starting structure and linear scale."""
    return scale_structure(structure, scale.value)


class EosScan(WorkChain):
    """Shared scan. Subclasses declare plugin ports and the scale convention."""

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.input("structure", valid_type=orm.StructureData, required=True)
        spec.input_namespace(
            "base",
            dynamic=True,
            help="Fixed-cell SCF inputs.",
        )
        spec.input(
            "eos_parameters",
            valid_type=orm.Dict,
            required=False,
            help="EOS scan settings: points / step / guess.",
        )
        spec.input(
            "fit_type",
            valid_type=orm.Str,
            required=False,
            help=(
                "ase EOS name: 'birchmurnaghan' (default), 'vinet', "
                "'murnaghan', 'sjeos', ..."
            ),
        )

        spec.output("output_parameters", valid_type=orm.Dict, required=True)
        spec.output(
            "optimized_structure",
            valid_type=orm.StructureData,
            required=False,
            help="Structure scaled to the equilibrium volume.",
        )

        spec.outline(
            cls.generate_structures,
            cls.submit_scfs,
            cls.inspect_scfs,
            cls.collect_fit,
        )

        spec.exit_code(0, "SUCCESS", "EOS fit completed.")
        spec.exit_code(300, "ERROR_CHILD", "Insufficient successful SCF points.")
        spec.exit_code(305, "ERROR_PARSER", "Failed to fit the equation of state.")

    def generate_structures(self):
        """Build the per-backend sequence of scaled structures."""
        params = (
            self.inputs.eos_parameters.get_dict()
            if "eos_parameters" in self.inputs
            else {}
        )
        points = int(params.get("points", 9))
        step = float(params.get("step", 0.005))
        guess = float(params.get("guess", 1.0))
        self.ctx.scales = self.scales(points, step, guess)
        self.ctx.scaled_structures = [
            _scan_cell(self.inputs.structure, orm.Float(scale))
            for scale in self.ctx.scales
        ]

    def submit_scfs(self):
        """Submit independent child inputs without mutating the shared namespace."""
        base = dict(self.inputs.base)
        for idx, structure in enumerate(self.ctx.scaled_structures):
            inputs = dict(base)
            inputs[self.namespace] = dict(base[self.namespace], structure=structure)
            inputs["metadata"] = {
                "label": f"eos_scale_{self.ctx.scales[idx]:.4f}".replace(".", "_"),
                "description": "Fixed-lattice SCF of a scaled cell",
            }
            self.to_context(**{f"scf_{idx}": self.submit(self.child, **inputs)})

    def inspect_scfs(self):
        """Report unsuccessful points while retaining the rest of the scan."""
        for idx in range(len(self.ctx.scaled_structures)):
            child = getattr(self.ctx, f"scf_{idx}", None)
            if child is None or not child.is_finished_ok:
                self.report(f"Skipping failed EOS point {idx}")

    def collect_fit(self):
        """Keep volume, energy and scale aligned across failed points."""
        energies, volumes, scales = [], [], []
        for i, scale in enumerate(self.ctx.scales):
            child = getattr(self.ctx, f"scf_{i}", None)
            if child is None or not child.is_finished_ok:
                continue
            output = getattr(child.outputs, self.output_port, None)
            energy = (
                output.get_dict().get(self.energy_key) if output is not None else None
            )
            if energy is None or not np.isfinite(float(energy)):
                self.report(f"No finite energy for EOS point {i}")
                continue
            structure = getattr(child.inputs, self.namespace).structure
            volumes.append(float(structure.get_cell_volume()))
            energies.append(float(energy))
            scales.append(scale)
        if len(energies) < MIN_EOS_POINTS:
            return self.exit_codes.ERROR_CHILD
        result = self.fit_function(
            energies=orm.List(list=energies),
            volumes=orm.List(list=volumes),
            scales=orm.List(list=scales),
            structure=self.inputs.structure,
            fit_type=self.inputs.get("fit_type"),
        )
        self.out("output_parameters", result)
        if result.get_dict().get("volume_gs") is None:
            return self.exit_codes.ERROR_PARSER
        self.out(
            "optimized_structure", _equilibrium_structure(self.inputs.structure, result)
        )


def fit_eos(backend, energies, volumes, scales, structure, fit_type):
    """Fit per-atom energies (eV) and volumes (Å³); return cell totals and GPa."""
    from ase.eos import EquationOfState

    e_ev = [float(x) for x in energies.get_list()]
    v = [float(x) for x in volumes.get_list()]
    scale_list = [float(x) for x in scales.get_list()]
    eos_name = fit_type.value if fit_type is not None else "birchmurnaghan"

    natoms = len(structure.sites)
    v_per_atom = [x / natoms for x in v]
    e_per_atom = [x / natoms for x in e_ev]

    result: dict = {
        "workflow": "eos",
        "backend": backend,
        "fit": eos_name,
        "natoms": natoms,
        "scales": scale_list,
        "volumes": v,
        "volumes_per_atom": v_per_atom,
        "energies_ev": e_ev,
        "energies_per_atom_ev": e_per_atom,
        "n_points": len(v),
    }

    try:
        eos = EquationOfState(v_per_atom, e_per_atom, eos=eos_name)
        v0_per_atom, e0_per_atom, bulk = eos.fit()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return orm.Dict(dict=result)

    if (
        v0_per_atom is None
        or not np.isfinite([v0_per_atom, e0_per_atom, bulk]).all()
        or v0_per_atom <= 0
    ):
        result["error"] = "EOS fit returned no ground-state volume"
        return orm.Dict(dict=result)

    v0_per_atom = float(v0_per_atom)
    volume_gs = v0_per_atom * natoms
    energy_gs = float(e0_per_atom) * natoms
    # ase 3.26: fit() returns (v0, e0, B); the pressure derivative B'
    # lives in the fitted parameters (index 2 of the BM parametrisation).
    bulk_deriv = None
    try:
        bulk_deriv = float(eos.eos_parameters[2])
    except (AttributeError, IndexError, TypeError):
        pass

    result.update(
        {
            "volume_gs": volume_gs,
            "volume_units": "A^3",
            "volume_gs_per_atom": v0_per_atom,
            "volume_gs_per_atom_units": "A^3/atom",
            "energy_gs_ev": energy_gs,
            "energy_gs_per_atom_ev": float(e0_per_atom),
            "bulk_modulus": float(bulk) * EV_PER_A3_TO_GPA,
            "bulk_modulus_units": "GPa",
            "bulk_deriv": bulk_deriv,
            "residuals": None,
            "scaling_gs": (volume_gs / float(structure.get_cell_volume()))
            ** (1.0 / 3.0),
        }
    )

    # Lattice constant only for cubic cells (a = V^(1/3)).
    cell = np.asarray(structure.cell, dtype=float)
    lengths = np.linalg.norm(cell, axis=1)
    angles = np.array(
        [
            np.degrees(
                np.arccos(
                    np.clip(np.dot(cell[i], cell[j]) / (lengths[i] * lengths[j]), -1, 1)
                )
            )
            for i, j in ((0, 1), (0, 2), (1, 2))
        ]
    )
    if np.allclose(lengths, lengths[0], atol=1e-3) and np.allclose(
        angles, 90.0, atol=1e-3
    ):
        result["lattice_constant_gs"] = volume_gs ** (1.0 / 3.0)
        result["lattice_constant_units"] = "A"

    return orm.Dict(dict=result)


@calcfunction
def _equilibrium_structure(structure, eos_para):
    """Return the input structure scaled to the equilibrium volume."""
    v0 = eos_para.get_dict().get("volume_gs")
    if v0 is None:
        raise ValueError("no equilibrium volume in the EOS result")
    scale = (float(v0) / float(structure.get_cell_volume())) ** (1.0 / 3.0)
    return scale_structure(structure, scale)
