"""VASP defect-formation-energy WorkChain.

Runs the host (perfect) and defective cells through the aiida-vasp v2
WorkChains — ``vasp.v2.vasp`` (plain SCF) or the two-step
:class:`VaspDefectRelaxWorkChain` (positions relaxation, then a final static
SCF with the production parameters) — and computes the neutral formation
energy::

    E_f = E_defect − E_host − Σ_i n_i·μ_i

The SCF base comes from ``parameters/vasp/scf.yml``; the supercell / defect /
relax settings come from the workflow protocol (``parameters/defects.yml``,
``vasp:`` block).

The ``relax:`` block of the protocol mirrors the ABACUS backend:

* ``parameters``     — INCAR overrides for the *relax* run only (cheap
                       settings, e.g. a coarser k-mesh);
* ``kpoints_mesh`` / ``kpoints_distance`` — k-points of the relax run;
* ``verify_forces`` / ``verify_stress`` — report the max force / stress of the
                       final static SCF (VASP always writes them) and compare
                       with ``relax_settings.force_cutoff`` / ``stress_cutoff``.

Without the block the defect leg runs one relax at the preset parameters and
no final static is added (the relax's own energy is used), exactly like the
ABACUS backend.
"""

from __future__ import annotations

import copy

from aiida import orm
from aiida.engine import ToContext, WorkChain, if_
from aiida.plugins import WorkflowFactory
from typing import Any, Dict

from aiida_uranium_workflow.workflows.defects.base import DefectsWorkChainBase

_VaspScfWorkChain = WorkflowFactory("vasp.v2.vasp")
_VaspRelaxWorkChain = WorkflowFactory("vasp.relax")

#: Defaults for the ``vasp.relax`` RelaxOptions of the defect leg. The cell
#: stays fixed (positions only): a defect formation energy compares cells of
#: identical shape, so a cell relaxation would make host and defect
#: inconsistent.
DEFAULT_VASP_RELAX_SETTINGS: Dict[str, Any] = {
    "perform": True,
    "positions": True,
    "shape": False,
    "volume": False,
    "force_cutoff": 0.05,  # eV/A
    "steps": 60,
}

#: Protocol keys that only make sense for the ABACUS backend and are
#: translated (or dropped) when building the VASP ``RelaxOptions``.
_VASP_RELAX_KEY_MAP = {
    "max_ionic_steps": "steps",
    "relax_method": "algo",
}


class VaspDefectRelaxWorkChain(WorkChain):
    """Relax the defect cell (positions only), then run a final static SCF.

    ``vasp.relax`` skips its final single-point calculation for a
    positions-only relaxation (``should_run_static_calculation`` only forces
    it for shape/volume relaxations), so the relaxed structure would only
    carry the energy of the *relax* parameters. This WorkChain adds that
    missing step: it runs ``vasp.relax`` with the (cheap) relax basis and
    then a ``vasp.v2.vasp`` static with the untouched production base, and
    exposes the static's ``misc`` as its own output — mirroring
    ``abacus.relax``'s ``base`` / ``base_final_scf`` split.
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "structure", valid_type=orm.StructureData, help="The defective cell."
        )
        spec.input_namespace(
            "vasp",
            dynamic=True,
            help="Inputs of the relax ``vasp.relax`` (code/parameters/"
            "potential_family/potential_mapping/kpoints/calc...).",
        )
        spec.input(
            "relax_settings",
            valid_type=orm.Dict,
            help="``vasp.relax`` RelaxOptions (positions only by default).",
        )
        spec.input_namespace(
            "vasp_final_scf",
            dynamic=True,
            help="Inputs of the final static ``vasp.v2.vasp``; the energy and "
            "forces of the formation energy come from this run. Omit to skip "
            "the final static.",
            required=False,
        )
        spec.output("misc", valid_type=orm.Dict, required=False)
        spec.output("structure", valid_type=orm.StructureData, required=False)
        spec.outline(
            cls.run_relax,
            cls.inspect_relax,
            if_(cls.should_run_final_scf)(
                cls.run_final_scf,
                cls.inspect_final_scf,
            ),
            cls.results,
        )
        spec.exit_code(
            401,
            "ERROR_SUB_PROCESS_FAILED_RELAX",
            message="the relax vasp.relax sub process failed",
        )
        spec.exit_code(
            402,
            "ERROR_SUB_PROCESS_FAILED_FINAL_SCF",
            message="the final static vasp.v2.vasp sub process failed",
        )

    def run_relax(self):
        inputs: Dict[str, Any] = {
            "structure": self.inputs.structure,
            "vasp": dict(self.inputs.vasp),
            "relax_settings": self.inputs.relax_settings,
        }
        running = self.submit(_VaspRelaxWorkChain, **inputs)
        self.report(f"launching {_VaspRelaxWorkChain.__name__}<{running.pk}> for relax")
        return ToContext(workchain_relax=running)

    def inspect_relax(self):
        wc = self.ctx.workchain_relax
        if not wc.is_finished_ok:
            self.report(
                f"relax sub process failed with exit status {wc.exit_status}"
            )
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_RELAX
        try:
            self.ctx.relaxed_structure = wc.outputs.structure
        except Exception:  # noqa: BLE001 — structure output missing
            self.ctx.relaxed_structure = wc.outputs.relax__structure
        return None

    def should_run_final_scf(self):
        return "vasp_final_scf" in self.inputs

    def run_final_scf(self):
        inputs: Dict[str, Any] = dict(self.inputs.vasp_final_scf)
        inputs["structure"] = self.ctx.relaxed_structure
        running = self.submit(_VaspScfWorkChain, **inputs)
        self.report(
            f"launching {_VaspScfWorkChain.__name__}<{running.pk}> for final scf"
        )
        return ToContext(workchain_scf=running)

    def inspect_final_scf(self):
        wc = self.ctx.workchain_scf
        if not wc.is_finished_ok:
            self.report(
                f"final scf sub process failed with exit status {wc.exit_status}"
            )
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_FINAL_SCF
        return None

    def results(self):
        # The final static carries the production-parameter energy/forces;
        # without it (no ``vasp_final_scf``) fall back to the relax run.
        if "workchain_scf" in self.ctx:
            self.out("misc", self.ctx.workchain_scf.outputs.misc)
        elif "misc" in self.ctx.workchain_relax.outputs:
            self.out("misc", self.ctx.workchain_relax.outputs.misc)
        if getattr(self.ctx, "relaxed_structure", None) is not None:
            self.out("structure", self.ctx.relaxed_structure)


class VaspDefectsWorkChain(DefectsWorkChainBase):
    """Compute a defect formation energy with VASP (aiida-vasp v2)."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input_namespace(
            "base", dynamic=True, help="VASP SCF base (vasp/... namespace)."
        )
        spec.input(
            "relax_settings",
            valid_type=orm.Dict,
            required=False,
            help=(
                "vasp.relax RelaxOptions for the defect leg (positions only "
                "by default). ABACUS-style keys are translated: "
                "max_ionic_steps → steps, relax_method → algo. "
                "selective_relax_radius is turned into dynamics.positions_dof."
            ),
        )
        spec.input(
            "relax",
            valid_type=orm.Dict,
            required=False,
            help=(
                "relax mode only: SCF parameters of the RELAX leg (the cheap "
                "run). Keys: 'parameters' (INCAR tags merged over the preset), "
                "'kpoints_mesh' / 'kpoints_distance', 'verify_forces', "
                "'verify_stress'. The defect leg then runs relax → final "
                "static, the static using the UNTOUCHED preset so host and "
                "defect energies are computed on the same footing. Omitting "
                "the block = one relax run, no final static."
            ),
        )

    # ------------------------------------------------------------------
    # Backend hooks
    # ------------------------------------------------------------------

    _RELAX_KEYS = (
        "parameters",
        "kpoints_mesh",
        "kpoints_distance",
        "kpoints_spacing",  # VASP-native: 1/A (2*pi-free convention)
        "verify_forces",
        "verify_stress",
    )

    def _relax_spec(self):
        """Return the validated ``relax`` block, or ``None``."""
        if "relax" not in self.inputs:
            return None
        spec = dict(self.inputs.relax.get_dict() or {})
        unknown = sorted(set(spec) - set(self._RELAX_KEYS))
        if unknown:
            raise ValueError(
                f"unknown 'relax' keys {unknown} "
                f"(allowed: {list(self._RELAX_KEYS)})"
            )
        return spec

    def _wc_cls(self, mode: str | None = None):
        """relax → :class:`VaspDefectRelaxWorkChain`; scf → ``vasp.v2.vasp``."""
        mode = mode or self._mode()
        return VaspDefectRelaxWorkChain if mode == "relax" else _VaspScfWorkChain

    # ---- helpers -----------------------------------------------------

    def _kpoints_from_mesh(self, mesh):
        from aiida.plugins import DataFactory

        kpoints = DataFactory("core.array.kpoints")()
        kpoints.set_kpoints_mesh([int(v) for v in mesh])
        return kpoints

    def _apply_kpoints_override(self, namespace, spec):
        if "kpoints_mesh" in spec:
            namespace.pop("kpoints_spacing", None)
            namespace["kpoints"] = self._kpoints_from_mesh(spec["kpoints_mesh"])
        elif "kpoints_spacing" in spec:
            namespace.pop("kpoints", None)
            namespace["kpoints_spacing"] = orm.Float(float(spec["kpoints_spacing"]))
        elif "kpoints_distance" in spec:
            import math

            # VASP takes a k-point *spacing* in 1/A (2π-free convention):
            # spacing = 2π / distance.
            namespace.pop("kpoints", None)
            namespace["kpoints_spacing"] = orm.Float(
                2.0 * math.pi / float(spec["kpoints_distance"])
            )

    def _relax_options(self) -> dict:
        """COMPLETE ``vasp.relax`` RelaxOptions dict (positions only).

        ``VaspRelaxWorkChain.initialize`` copies the input dict into an
        ``AttributeDict`` and later reads fields as plain attributes
        (``self.ctx.relax_settings.convergence_max_iterations`` in
        ``run_next_relax``), so a *partial* dict excepts at start-up with

            AttributeError: 'AttributeDict' object has no attribute ...

        — always ship every field, defaults filled in.
        """
        from aiida_vasp.utils.opthold import RelaxOptions

        raw: Dict[str, Any] = {}
        if "relax_settings" in self.inputs:
            raw = dict(self.inputs.relax_settings.get_dict())
            for key in ("selective_relax_radius", "stress_cutoff"):
                raw.pop(key, None)
            for abacus_key, vasp_key in _VASP_RELAX_KEY_MAP.items():
                if abacus_key in raw and vasp_key not in raw:
                    value = raw.pop(abacus_key)
                    if vasp_key == "algo":
                        value = "rd" if str(value).lower() == "bfgs" else "cg"
                    raw[vasp_key] = value
        defaults = RelaxOptions().model_dump()
        unknown = sorted(set(raw) - set(defaults))
        if unknown:
            raise ValueError(
                f"unknown 'relax_settings' key(s) {unknown} for vasp.relax; "
                f"allowed: {sorted(defaults)}"
            )
        merged = {**defaults, **DEFAULT_VASP_RELAX_SETTINGS, **raw}
        return merged

    def _selective_flags(self, structure, defect_center):
        """``dynamics.positions_dof`` flags near the defect (or ``None``)."""
        if "relax_settings" not in self.inputs:
            return None
        radius = float(
            self.inputs.relax_settings.get_dict().get("selective_relax_radius") or 0.0
        )
        if radius <= 0.0 or defect_center is None:
            return None
        from aiida_uranium_workflow.utils.defects import selective_dynamics_flags

        flags = selective_dynamics_flags(structure, defect_center, radius)
        if flags is None:
            return None
        self.report(
            f"selective relaxation within {radius:g} A - "
            f"{sum(1 for f in flags if f[0])}/{len(flags)} atoms movable"
        )
        return [[bool(v) for v in flag] for flag in flags]

    def _make_calc_inputs(
        self, structure, label: str, *, kpoints=None, scf_overrides=None,
        defect_center=None, mode=None
    ) -> Dict[str, Any]:
        mode = mode or self._mode()
        if mode != "relax" and "relax" in self.inputs:
            self.report(
                f"{label}: 'relax' block ignored - it only applies to relax "
                f"mode (the {mode} leg is already a plain SCF)"
            )
        base = dict(self.inputs.base) if "base" in self.inputs else {}
        vasp = dict(base.get("vasp", {}))
        if not vasp:
            raise ValueError(
                "VASP defect preset is missing the 'vasp' base namespace "
                "(parameters/vasp/scf.yml)"
            )
        params = copy.deepcopy(
            vasp["parameters"].get_dict() if "parameters" in vasp else {}
        )
        incar = params.setdefault("incar", {})
        # Per-cell SCF overrides from the protocol are INCAR tags.
        if scf_overrides:
            incar.update(dict(scf_overrides))
        relax_spec = self._relax_spec() if mode == "relax" else None

        def _namespace(params_dict, kp=None):
            ns: Dict[str, Any] = {
                key: value
                for key, value in vasp.items()
                if key not in ("parameters", "kpoints", "kpoints_spacing")
            }
            ns["parameters"] = orm.Dict(dict=params_dict)
            if kp is not None:
                ns["kpoints"] = kp
            elif "kpoints" in vasp:
                ns["kpoints"] = vasp["kpoints"]
            elif "kpoints_spacing" in vasp:
                ns["kpoints_spacing"] = vasp["kpoints_spacing"]
            return ns

        if mode == "relax":
            # Standard (host-consistent) production namespace.
            final_ns = _namespace(params, kpoints)
            # Relax namespace: cheap overrides from the ``relax`` block.
            relax_params = copy.deepcopy(params)
            if relax_spec:
                relax_params.setdefault("incar", {}).update(
                    dict(relax_spec.get("parameters") or {})
                )
                # VASP decides relax-vs-static from IBRION/NSW, which
                # ``vasp.relax`` owns — drop them from the relax INCAR.
                for tag in ("nsw", "ibrion", "isif", "ediffg"):
                    relax_params["incar"].pop(tag, None)
            relax_ns = _namespace(relax_params, kpoints)
            if relax_spec:
                self._apply_kpoints_override(relax_ns, relax_spec)
            flags = self._selective_flags(structure, defect_center)
            if flags is not None:
                relax_ns["dynamics"] = orm.Dict(dict={"positions_dof": flags})
            inputs: Dict[str, Any] = {
                "structure": structure,
                "vasp": relax_ns,
                "relax_settings": orm.Dict(dict=self._relax_options()),
            }
            if relax_spec:
                # Relax cheap, evaluate the energy with the host's parameters.
                inputs["vasp_final_scf"] = final_ns
                self.report(
                    f"{label}: relax leg overridden "
                    f"(incar={sorted(relax_spec.get('parameters') or {})}), "
                    f"final static uses the preset (host-consistent)"
                )
        else:
            # ``vasp.v2.vasp`` takes the CalcJob inputs at the TOP level
            # (it exposes them without a namespace), unlike ``vasp.relax``
            # which nests them under ``vasp``.
            inputs = {"structure": structure, **_namespace(params, kpoints)}
        return inputs

    def _read_energy(self, workchain, mode: str | None = None) -> float:
        """Total energy (eV) of a finished VASP child."""
        misc = workchain.outputs.misc.get_dict()
        return float(misc["total_energies"]["energy_extrapolated"])

    def _read_summary(self, workchain) -> dict:
        from aiida_uranium_workflow.utils.parsers import fetch_summary

        try:
            return fetch_summary(workchain, "vasp")
        except Exception:  # noqa: BLE001 — timings are best-effort
            return {}

    def _read_force_metrics(self, workchain, mask=None) -> dict:
        """Max force / stress of the final static (VASP always writes them)."""
        import math

        try:
            misc = workchain.outputs.misc.get_dict()
        except Exception:  # noqa: BLE001 — verification is best-effort
            return {}
        out = {}
        forces = misc.get("forces")
        if forces:
            rows = list(forces)
            if mask and len(mask) == len(rows):
                rows = [row for row, movable in zip(rows, mask) if movable]
            if rows:
                out["max_force_ev_perA"] = max(
                    math.sqrt(sum(component * component for component in row))
                    for row in rows
                )
                # ``vasp.relax``/VASP use the force *magnitude* (EDIFFG),
                # but the component metric is reported too so the two
                # conventions can be compared (ABACUS uses components).
                out["max_force_component_ev_perA"] = max(
                    abs(component) for row in rows for component in row
                )
        stress = misc.get("stress")
        if stress:
            values = [
                abs(component)
                for row in stress
                for component in (row if isinstance(row, (list, tuple)) else [row])
            ]
            if values:
                out["max_stress_kbar"] = max(values)
        return out
