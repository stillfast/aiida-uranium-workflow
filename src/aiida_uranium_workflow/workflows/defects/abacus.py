"""ABACUS defect-formation-energy WorkChain.

Runs the host (perfect) and defective cells through the plugin ABACUS
WorkChains:

* ``mode: scf``    → ``abacus.base`` (fixed-lattice SCF)
* ``mode: relax``  → ``abacus.relax`` with ``relax_type: positions`` —
  only the atomic positions are relaxed, the cell stays fixed. The
  plugin's meta-convergence loop (volume-based) is switched off
  (``meta_convergence=False``) because the cell volume never changes.

Then computes the neutral formation energy::

    E_f = E_defect − E_host − Σ_i n_i·μ_i

The SCF/relax base comes from ``parameters/abacus/scf.yml``; the
supercell / defect / chemical-potential settings come from the workflow
protocol (``parameters/defects.yml``). An optional ``relax_settings``
Dict overrides the default ``RelaxOptions`` (relax_method / force_cutoff
/ max_ionic_steps ...).

Layout::

    inputs
    ├── structure / supercell_matrix / defect / wf_parameters
    ├── chemical_potentials   (Dict, optional)
    ├── relax_settings        (Dict, optional) — abacus.relax RelaxOptions
    ├── base                  (namespace) — AbacusBaseWorkChain inputs
    outputs
    ├── output_parameters     (Dict) — formation energy + energies
    ├── host_structure        (StructureData)
    └── defect_structure      (StructureData)
"""

from __future__ import annotations

from aiida import orm
from aiida.plugins import WorkflowFactory
from typing import Any, Dict

from aiida_uranium_workflow.workflows.defects.base import DefectsWorkChainBase

# The plugin's own ABACUS entry points (SCF / relax children).
_PluginBaseWorkChain = WorkflowFactory("abacus.base")
_PluginRelaxWorkChain = WorkflowFactory("abacus.relax")

#: Default abacus.relax settings: relax atomic positions only (the cell
#: stays fixed — what a defect calculation needs). force_cutoff matches
#: the relax workflow protocol (parameters/relax.yml): 0.05 eV/Å.
DEFAULT_RELAX_SETTINGS: Dict[str, Any] = {
    "relax_type": "positions",  # RelaxType.POSITIONS: atoms only, cell fixed
    "perform": True,
    "relax_method": "cg",
    "max_ionic_steps": 50,
    "force_cutoff": 0.05,  # eV/Å (force_thr_ev)
    "stress_cutoff": 1.0,  # kBar (stress_thr; unused for positions relax)
}


def merge_child_options(
    base_options: Dict[str, Any] | None = None,
    port_options: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Merge the two places child scheduler options can come from.

    ``base_options`` is ``base.abacus.metadata.options`` (what the CLI
    adapter writes), ``port_options`` is the WorkChain's ``options`` input.
    The port wins on conflicts.
    """
    merged: Dict[str, Any] = dict(base_options or {})
    merged.update(port_options or {})
    return merged


def require_partition(options: Dict[str, Any], code, label: str) -> None:
    """Fail fast when a scheduler-backed child has no partition.

    Scheduler/executor options reach the child CalcJobs through
    ``base.abacus.metadata.options``. That path sits *inside a dynamic
    input namespace*, where AiiDA stores neither an input link nor a
    ``metadata_inputs`` entry for it — ``get_builder_restart()`` therefore
    drops it silently and a resubmitted WorkChain would send its children
    out with AiiDA's defaults (``num_mpiprocs_per_machine=1``, no queue).
    sbatch then fails with "No partition specified or system default
    partition" five times before the calculation is paused, which costs
    hours. Raising here turns that into an immediate, explicit error.

    Computers with the ``core.direct`` scheduler need no partition, so the
    check is a no-op there (unit tests and local runs).
    """
    if options.get("queue_name"):
        return
    try:
        scheduler_type = code.computer.scheduler_type
    except Exception:  # noqa: BLE001 — no computer attached (plain label)
        return
    if scheduler_type in (None, "", "core.direct"):
        return
    raise ValueError(
        f"{label}: the child calculation has no scheduler partition "
        f"(computer scheduler {scheduler_type!r}, options={options!r}). "
        "The 'metadata' preset options did not reach the WorkChain. Pass "
        "them either as ``base.abacus.metadata.options`` (what the CLI "
        "adapter does) or as the WorkChain's ``options`` input — the "
        "latter survives ``get_builder_restart()`` when a WorkChain is "
        "resubmitted. Without a queue sbatch fails with 'No partition "
        "specified or system default partition'."
    )


class AbacusDefectsWorkChain(DefectsWorkChainBase):
    """Compute a defect formation energy with ABACUS."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input_namespace(
            "base", dynamic=True, help="AbacusBaseWorkChain inputs (SCF base)."
        )
        spec.input(
            "options",
            valid_type=orm.Dict,
            required=False,
            help=(
                "Scheduler/executor options for the child calculations "
                "(queue_name, resources, max_wallclock_seconds, ...), merged "
                "over ``base.abacus.metadata.options``. Unlike the latter it "
                "is a REGULAR input, so ``get_builder_restart()`` keeps it "
                "when the WorkChain is resubmitted — nested metadata inside "
                "the dynamic ``base`` namespace is silently dropped there."
            ),
        )
        spec.input(
            "relax_settings",
            valid_type=orm.Dict,
            required=False,
            help="abacus.relax RelaxOptions (relax_type/relax_method/"
            "max_ionic_steps/force_cutoff/...). Defaults to "
            "relax_type='positions' (atomic positions only, cell fixed).",
        )
        spec.input(
            "scf_thr_per_atom",
            valid_type=orm.Float,
            required=False,
            help="Opt-in atom-count scaling of the SCF density threshold: "
            "each host/defect cell gets scf_thr = scf_thr_per_atom × N_atom "
            "(no floor/cap), e.g. 1e-6 → 1.6e-5 at 16 atoms, 4.3e-4 at 432, "
            "1.0e-3 at 1024. Omitted = use the SCF base preset unchanged. "
            "An explicit per-cell scf_thr still wins over the formula. "
            "Protocollary set from parameters/defects.yml.",
        )
        spec.input(
            "relax",
            valid_type=orm.Dict,
            required=False,
            help=(
                "relax mode only: SCF parameters for the RELAX leg (the "
                "plugin's ``base`` namespace), e.g. a cheap k-mesh / looser "
                "scf_thr while the forces are converged. Keys: 'parameters' "
                "(merged over the shared SCF preset; ``calculation`` stays "
                "'relax') plus optional 'kpoints_mesh' / 'kpoints_distance'. "
                "The defect leg then runs relax → final SCF where the final "
                "SCF uses the UNTOUCHED preset — i.e. exactly the parameters "
                "of the host SCF, so both energies entering E_f are "
                "computed on the same footing. Omitting the block = the "
                "previous behaviour (one relax run, no final SCF)."
            ),
        )

    # ------------------------------------------------------------------
    # Backend hooks
    # ------------------------------------------------------------------

    def _scf_thr_per_atom(self):
        """``scf_thr = k × N_atom`` coefficient (protocol ``scf_thr_per_atom``)."""
        if "scf_thr_per_atom" in self.inputs:
            return float(self.inputs.scf_thr_per_atom.value)
        return None

    #: Keys accepted inside the protocol's ``relax`` block.
    _RELAX_KEYS = (
        "parameters",
        "kpoints_mesh",
        "kpoints_distance",
        # verification of the relaxed geometry at the *final SCF*
        # parameters: compute forces / stress there and compare with
        # relax_settings.force_cutoff / stress_cutoff.
        "verify_forces",
        "verify_stress",
    )

    def _relax_spec(self):
        """Return the validated ``relax`` block, or ``None``.

        The block only makes sense in ``mode: relax``: it overrides the
        *relax* leg (cheap forces), after which the WorkChain adds a final
        static SCF with the untouched preset so the defect energy is
        computed exactly like the host energy.
        """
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

    def _child_options(self, base: Dict[str, Any]) -> Dict[str, Any]:
        """Scheduler/executor options for the child calculations.

        Merged from ``base.abacus.metadata.options`` (what the CLI adapter
        writes) and the WorkChain's ``options`` input (which wins). The
        port exists because options buried in the dynamic ``base``
        namespace are not persisted by AiiDA, so ``get_builder_restart()``
        drops them and a resubmitted WorkChain would submit its children
        without a partition.
        """
        metadata = (base.get("abacus") or {}).get("metadata") or {}
        return merge_child_options(
            metadata.get("options") or {},
            self.inputs.options.get_dict() if "options" in self.inputs else None,
        )

    @staticmethod
    def _kpoints_from_mesh(mesh):
        from aiida.plugins import DataFactory

        kpoints = DataFactory("core.array.kpoints")()
        kpoints.set_kpoints_mesh([int(v) for v in mesh])
        return kpoints

    def _apply_kpoints_override(self, namespace, spec):
        """Replace ``namespace``'s k-points from a ``kpoints_*`` spec key."""
        if "kpoints_mesh" in spec:
            namespace.pop("kpoints_distance", None)
            namespace["kpoints"] = self._kpoints_from_mesh(spec["kpoints_mesh"])
        elif "kpoints_distance" in spec:
            namespace.pop("kpoints", None)
            namespace["kpoints_distance"] = orm.Float(
                float(spec["kpoints_distance"])
            )

    def _wc_cls(self, mode: str | None = None):
        """relax → ``abacus.relax``; scf → ``abacus.base``.

        ``mode`` is the per-leg mode: the host leg of a relax WorkChain is
        submitted as a plain SCF (see ``DefectsWorkChainBase._modes``).
        """
        mode = mode or self._mode()
        return _PluginRelaxWorkChain if mode == "relax" else _PluginBaseWorkChain

    def _make_calc_inputs(
        self, structure, label: str, *, kpoints=None, scf_overrides=None,
        defect_center=None, mode=None
    ) -> Dict[str, Any]:
        mode = mode or self._mode()
        if mode != "relax" and "relax" in self.inputs:
            self.report(
                f"{label}: 'relax' block ignored — it only applies to relax "
                f"mode (the {mode} leg is already a plain SCF)"
            )
        base = dict(self.inputs.base) if "base" in self.inputs else {}
        params = (
            dict(base["abacus"]["parameters"].get_dict())
            if "parameters" in base["abacus"]
            else {}
        )
        params.setdefault("input", {})
        # Per-cell SCF overrides from the protocol (e.g. ``mixing_ndim: 24``
        # for a large supercell) win over the shared SCF base preset.
        if scf_overrides:
            params["input"].update(dict(scf_overrides))
        # Opt-in ``scf_thr = k × N_atom`` scaling. Applied after the
        # per-cell overrides and skipped when the cell pinned ``scf_thr``
        # itself — an explicit value always wins. Covers scf *and* relax
        # (both branches below share ``params``).
        thr = self._effective_scf_thr(len(structure.sites), scf_overrides)
        if thr is not None:
            params["input"]["scf_thr"] = thr
            self.report(
                f"{label}: scf_thr = {thr:.3e} "
                f"({self._scf_thr_per_atom():g} × {len(structure.sites)} atoms)"
            )

        if mode == "relax":
            # abacus.relax: structure at top level, the relax SCF base in
            # the ``base`` namespace, relaxation settings in
            # ``relax_settings``. Two parameter sets are built:
            #
            #   relax_params — calculation=relax, optionally overridden by
            #                  the protocol's ``relax`` block (cheap k-mesh
            #                  / looser scf_thr while the geometry moves);
            #   scf_params   — the UNTOUCHED preset (calculation=scf) that
            #                  the host leg also runs, so the final SCF and
            #                  the host energy are computed alike.
            import copy

            relax_spec = self._relax_spec()

            relax_params = copy.deepcopy(params)
            relax_params["input"]["calculation"] = "relax"
            scf_params = copy.deepcopy(params)
            scf_params["input"]["calculation"] = "scf"
            if relax_spec:
                relax_params["input"].update(
                    dict(relax_spec.get("parameters") or {})
                )
                # a relax block must never turn the relax leg into an SCF
                relax_params["input"]["calculation"] = "relax"

            relax_settings = dict(DEFAULT_RELAX_SETTINGS)
            if "relax_settings" in self.inputs:
                relax_settings.update(self.inputs.relax_settings.get_dict())
            # Selective relaxation: atoms within ``selective_relax_radius``
            # (Å) of the defect site are free to move, the rest stay fixed.
            # The key is not a RelaxOptions field, so pop it before the Dict
            # is handed to abacus.relax; the flags go into STRU via
            # ``parameters['stru']['m']`` (relax leg only — the final SCF is
            # a static run and needs no constraint).
            selective_radius = float(
                relax_settings.pop("selective_relax_radius", 0.0) or 0.0
            )
            if (
                selective_radius > 0.0
                and label.startswith("defect")
                and defect_center is not None
            ):
                from aiida_uranium_workflow.utils.defects import (
                    selective_dynamics_flags,
                )

                flags = selective_dynamics_flags(
                    structure, defect_center, selective_radius
                )
                if flags is not None:
                    relax_params.setdefault("stru", {})["m"] = flags
                    self.report(
                        f"{label}: selective relaxation within "
                        f"{selective_radius:g} Å — "
                        f"{sum(1 for f in flags if f[0])}/{len(flags)} atoms movable"
                    )

            # K-points inherited by both legs: per-cell override, then the
            # base preset's mesh / distance.
            std_kpoints = kpoints if kpoints is not None else base.get("kpoints")
            std_distance = (
                None if std_kpoints is not None else base.get("kpoints_distance")
            )

            def _namespace(params_dict, *, retry=True):
                ns: Dict[str, Any] = {
                    "abacus": {
                        "code": base["abacus"]["code"],
                        "parameters": orm.Dict(dict=params_dict),
                    },
                }
                # Explicit per-kind pseudopotential/orbital nodes (used by the
                # mixed-basis defect run: U_dzp movable / U_sz frozen).
                if "pseudos" in base["abacus"]:
                    ns["abacus"]["pseudos"] = base["abacus"]["pseudos"]
                child_metadata = dict(base["abacus"].get("metadata") or {})
                child_options = self._child_options(base)
                require_partition(child_options, base["abacus"]["code"], label)
                if child_options:
                    child_metadata["options"] = child_options
                if child_metadata:
                    ns["abacus"]["metadata"] = child_metadata
                if std_kpoints is not None:
                    ns["kpoints"] = std_kpoints
                elif std_distance is not None:
                    ns["kpoints_distance"] = std_distance
                if "pseudo_family" in base:
                    ns["pseudo_family"] = base["pseudo_family"]
                # ``abacus.relax`` exposes the base WorkChain namespace, so
                # the restart budget travels as ``base.max_iterations``.
                # SCF legs get the plugin's retry ladder (the ``302`` handler
                # bumps ``scf_nmax`` to 150); the relax leg keeps 0 because a
                # retry there re-runs the whole relaxation.
                ns["max_iterations"] = orm.Int(self._child_max_iterations(retry=retry))
                return ns

            base_ns = _namespace(relax_params, retry=False)
            if relax_spec:
                self._apply_kpoints_override(base_ns, relax_spec)

            inputs: Dict[str, Any] = {
                "structure": structure,
                "base": base_ns,
                "relax_settings": orm.Dict(dict=relax_settings),
                # The plugin's meta-convergence loop compares the cell
                # volume between iterations — meaningless when the cell
                # is fixed. With it on, positions relax would run the
                # same relax twice; off, it converges after one run.
                "meta_convergence": orm.Bool(False),
            }
            if relax_spec:
                # Relax with the cheap settings above, then evaluate the
                # defect energy with exactly the host's SCF parameters
                # (``abacus.relax``'s ``base_final_scf``; its outputs are
                # what the WorkChain exposes, so E_f uses that energy).
                #
                # ``verify_forces`` / ``verify_stress``: also compute the
                # forces/stress at the final-SCF parameters, so the report
                # can say whether the geometry (relaxed on the cheaper
                # mesh) still satisfies the relax criterion under the
                # production settings. ABACUS only evaluates them when
                # cal_force / cal_stress are switched on.
                if relax_spec.get("verify_forces"):
                    scf_params["input"]["cal_force"] = 1
                if relax_spec.get("verify_stress"):
                    scf_params["input"]["cal_stress"] = 1
                inputs["base_final_scf"] = _namespace(scf_params)
                self.report(
                    f"{label}: relax leg overridden "
                    f"(parameters={sorted(relax_spec.get('parameters') or {})}), "
                    f"final SCF uses the preset (host-consistent)"
                )
        else:
            params["input"]["calculation"] = "scf"
            inputs = {
                "abacus": {
                    "code": base["abacus"]["code"],
                    "parameters": orm.Dict(dict=params),
                    "structure": structure,
                },
            }
            if "pseudos" in base["abacus"]:
                inputs["abacus"]["pseudos"] = base["abacus"]["pseudos"]
            child_metadata = dict(base["abacus"].get("metadata") or {})
            child_options = self._child_options(base)
            require_partition(child_options, base["abacus"]["code"], label)
            if child_options:
                child_metadata["options"] = child_options
            if child_metadata:
                inputs["abacus"]["metadata"] = child_metadata
            if kpoints is not None:  # per-cell k-mesh override
                inputs["kpoints"] = kpoints
            elif "kpoints" in base:
                inputs["kpoints"] = base["kpoints"]
            elif "kpoints_distance" in base:
                inputs["kpoints_distance"] = base["kpoints_distance"]
            if "pseudo_family" in base:
                inputs["pseudo_family"] = base["pseudo_family"]
            # scf mode submits ``abacus.base`` directly → its own top-level
            # ``max_iterations`` port (2: one handler-triggered retry, which
            # is what raises ``scf_nmax`` on an unconverged SCF).
            inputs["max_iterations"] = orm.Int(self._child_max_iterations())

        inputs["metadata"] = {
            "label": f"defects_{label}",
            "description": f"{label.capitalize()} cell ({mode})",
        }
        return inputs

    def _read_energy(self, workchain, mode: str | None = None) -> float:
        """Total energy (eV) from the ABACUS calculation output.

        Both ``abacus.base`` and ``abacus.relax`` expose the calculation's
        ``misc`` output (``abacus.relax`` re-exposes the last base
        workchain outputs), so the same access works for both modes — the
        ``mode`` argument is accepted for the shared base-class call.
        """
        return float(workchain.outputs.misc.get_dict()["total_energy"])

    def _read_summary(self, workchain) -> dict:
        """Wall time + electronic steps of a finished child (for the report).

        ``fetch_summary`` reads the ABACUS ``running_scf.log`` (``Total
        Time`` and the iteration table) through the child's ``retrieved``
        folder; it returns ``None`` for the individual fields when the file
        is missing, so a failed-but-finished child cannot break the scan.
        """
        from aiida_uranium_workflow.utils.parsers import fetch_summary

        try:
            return fetch_summary(workchain, "abacus")
        except Exception:  # noqa: BLE001 — timings are best-effort
            return {}

    def _read_force_metrics(self, workchain, mask=None) -> dict:
        """Max force / stress of the final SCF (only when it computed them).

        ``verify_forces`` / ``verify_stress`` in the protocol's ``relax``
        block set ``cal_force`` / ``cal_stress`` on the final SCF; ABACUS
        then prints the ``TOTAL-FORCE`` / ``TOTAL-STRESS`` blocks, which the
        plugin's parser stores in ``misc['final_forces']`` (eV/Å, one
        [fx, fy, fz] row per atom) and ``misc['final_stress']`` (kBar).
        Returns ``{}`` when the run did not compute them.
        """
        import math

        try:
            data = workchain.outputs.misc.get_dict()
        except Exception:  # noqa: BLE001 — verification is best-effort
            return {}
        out = {}
        forces = data.get("final_forces")
        if forces:
            rows = list(forces)
            if mask and len(mask) == len(rows):
                # selective relax: frozen atoms keep their constraint forces,
                # only the relaxed ones are meaningful for the criterion.
                rows = [row for row, movable in zip(rows, mask) if movable]
            if rows:
                out["max_force_ev_perA"] = max(
                    math.sqrt(sum(component * component for component in row))
                    for row in rows
                )
                # ABACUS's relax criterion is the largest *component*
                # (``Ions_Move_Basic::check_converged``: max |grad[i]| over
                # the 3N Cartesian components), not the per-atom norm — the
                # two differ and only the component one is what
                # ``force_thr_ev`` compares against.
                out["max_force_component_ev_perA"] = max(
                    abs(component) for row in rows for component in row
                )
        stress = data.get("final_stress")
        if stress:
            out["max_stress_kbar"] = max(
                abs(component) for row in stress for component in row
            )
        return out
