"""Defect WorkChain base — structure generation + formation energy.

Shared, code-agnostic logic for the defect workflows:

1. ``generate_structures`` — build the host supercell (pymatgen
   ``make_supercell``) and the defect structure (vacancy = removed atom,
   interstitial = inserted atom at a user-given fractional position).
2. ``submit_calculations`` — run the backend calculation for the perfect
   *and* the defective cell. Both run a plain SCF, except that in
   ``mode: relax`` only the **defect** cell relaxes (atomic positions
   only, cell fixed): the perfect host has no force to relax, so it stays
   an SCF — see :meth:`DefectsWorkChainBase._modes`.
3. ``gather_results`` — read the two total energies and compute the
   defect formation energy (no chemical potentials)::

       E_f = E_defect − E_host × (N_defect / N_host)

   the perfect-cell energy is scaled to the defect cell's atom count.

A cell whose host or defect child did not finish OK (or whose energy
cannot be read) is **recorded as a failure and skipped** — the remaining
cells still get their formation energies and the WorkChain stores
``output_parameters`` with ``cells`` (successes), ``failures`` (one entry
per failed cell, with the child pks / exit status / message) and a
``status`` field (``complete`` / ``partial``). It then exits with
``PARTIAL`` (310) so automation sees the problem while the report still
renders the data that could be computed. Only when *no* cell succeeded
does it exit with ``ERROR_CHILD`` (300) and store nothing.

Backend subclasses implement :meth:`_make_calc_inputs` and
:meth:`_read_energy`; everything else lives here.
"""

from __future__ import annotations

from aiida import orm
from aiida.engine import WorkChain, calcfunction
from typing import Any, Dict

from aiida_uranium_workflow.utils.defects import (
    create_interstitial,
    create_vacancy,
    formation_energy,
    make_supercell,
    normalize_supercell_cells,
    normalize_supercell_matrices,
    supercell_label,
)

#: wf_parameters key choosing relax vs plain SCF.
MODE_KEY = "mode"

#: Supported defect types.
DEFECT_TYPES = ("vacancy", "interstitial")


@calcfunction
def _build_defect_cells_cf(structure, defect_dict, matrices_dict):
    """Build host + defect structures for every requested supercell.

    ``matrices_dict`` is ``{"matrices": [[...], ...]}`` — an empty list
    means "use the input structure as the host cell". Returns a dict of
    stored ``StructureData`` nodes keyed ``host_<i>`` / ``defect_<i>``
    (``i`` = index in the matrix list), which the WorkChain links to its
    context.
    """
    matrices = list(matrices_dict.get_dict().get("matrices") or [])
    d = defect_dict.get_dict()
    out = {}
    if not matrices:
        # Clone the host: returning the *input* node as an output of the
        # same calcfunction would create a cycle in the provenance graph.
        out["host_0"] = structure.clone()
        out["defect_0"] = _create_defect_structure(out["host_0"], d)
        return out
    for i, matrix in enumerate(matrices):
        host = make_supercell(structure, list(matrix))
        out[f"host_{i}"] = host
        out[f"defect_{i}"] = _create_defect_structure(host, d)
    return out


@calcfunction
def _make_kpoints_cf(spec, structure):
    """Build the per-cell ``KpointsData`` from a cell spec.

    ``spec`` is ``{"mesh": [n1, n2, n3]}`` or ``{"distance": float}``
    (the latter is converted to a uniform mesh from the cell's reciprocal
    lattice, mirroring aiida-abacus's ``kpoints_distance`` handling).
    """
    from aiida.plugins import DataFactory

    d = spec.get_dict()
    KpointsData = DataFactory("core.array.kpoints")
    kpoints = KpointsData()
    if d.get("mesh"):
        kpoints.set_kpoints_mesh([int(v) for v in d["mesh"]])
    elif d.get("distance"):
        kpoints.set_cell_from_structure(structure)
        kpoints.set_kpoints_mesh_from_density(float(d["distance"]))
    else:
        raise ValueError(
            f"cell k-point override needs 'kpoints_mesh' or "
            f"'kpoints_distance', got {d!r}"
        )
    return kpoints


def _create_defect_structure(host, defect: dict):
    """Build the defective structure (shared by the calcfunction wrappers)."""
    dtype = str(defect.get("type", "")).lower()
    if dtype == "vacancy":
        structure, _removed = create_vacancy(host, int(defect["site_index"]))
    elif dtype == "interstitial":
        structure = create_interstitial(host, defect["element"], list(defect["position"]))
    else:
        raise ValueError(
            f"Unknown defect type {dtype!r}; expected one of {DEFECT_TYPES}"
        )
    return structure


@calcfunction
def _summarize_defect_cells_cf(summary):
    """Compute the per-cell formation energies and build output_parameters.

    ``summary`` is ``{"mode": str, "defect": {...}, "cells": [
    {"label", "matrix", "host_natoms", "defect_natoms",
     "energy_host_ev", "energy_defect_ev"}, ...], "failures": [...],
    "n_cells_requested": int}``.

    ``cells`` holds only the cells that could be computed; ``failures``
    (cells whose children failed or whose energy was unreadable) is copied
    through so a partial scan still produces a report. The returned Dict
    always carries ``cells`` (one entry per *successful* supercell, with
    its own formation energy), plus ``status`` ('complete'/'partial'),
    ``n_cells_requested`` and ``n_cells_failed``; for a single cell the
    legacy flat keys (``formation_energy_ev``, ``host_natoms``, …) are
    also present for backwards compatibility.
    """
    data = summary.get_dict()
    defect = data.get("defect") or {}
    mode = data.get("mode")
    failures = list(data.get("failures") or [])
    n_requested = int(data.get("n_cells_requested") or 0) or (
        len(data.get("cells", [])) + len(failures)
    )

    cells_out = []
    for cell in data.get("cells", []):
        res = formation_energy(
            cell["energy_defect_ev"],
            cell["energy_host_ev"],
            host_natoms=cell["host_natoms"],
            defect_natoms=cell["defect_natoms"],
        )
        res.update(
            {
                "label": cell.get("label"),
                "matrix": cell.get("matrix"),
                "kpoints_mesh": cell.get("kpoints_mesh"),
                "kpoints_distance": cell.get("kpoints_distance"),
                # per-child runtime for the report (wall time / SCF steps)
                "time_host_s": cell.get("time_host_s"),
                "time_defect_s": cell.get("time_defect_s"),
                "time_total_s": cell.get("time_total_s"),
                "scf_steps_host": cell.get("scf_steps_host"),
                "scf_steps_defect": cell.get("scf_steps_defect"),
                "final_max_force_ev_perA": cell.get("final_max_force_ev_perA"),
                "final_max_force_component_ev_perA": cell.get(
                    "final_max_force_component_ev_perA"
                ),
                "final_max_stress_kbar": cell.get("final_max_stress_kbar"),
                "force_cutoff_ev_perA": cell.get("force_cutoff_ev_perA"),
                "stress_cutoff_kbar": cell.get("stress_cutoff_kbar"),
                "force_check_passed": cell.get("force_check_passed"),
                "stress_check_passed": cell.get("stress_check_passed"),
                "host_pk": cell.get("host_pk"),
                "defect_pk": cell.get("defect_pk"),
                "scf": cell.get("scf") or {},
                "mode": mode,
                # per-leg mode: the perfect host cell only runs an SCF
                "host_mode": cell.get("host_mode"),
                "defect_mode": cell.get("defect_mode"),
                "defect": defect,
                "status": "ok",
            }
        )
        cells_out.append(res)

    out: Dict[str, Any] = {
        "workflow": "defects",
        "mode": mode,
        "host_mode": data.get("host_mode"),
        "defect_mode": data.get("defect_mode"),
        "defect": defect,
        "status": "partial" if failures else "complete",
        "n_cells": len(cells_out),
        "n_cells_requested": n_requested,
        "n_cells_failed": len(failures),
        "cells": cells_out,
        "failures": failures,
        "failed_cells": [f.get("label") for f in failures],
        "supercell_matrices": [c.get("matrix") for c in cells_out],
    }
    if len(cells_out) == 1:
        # legacy flat layout (single supercell) — unchanged output keys.
        # ``status`` must not be copied: the top-level value describes the
        # whole scan ('partial' when other cells failed) while the cell's
        # own value is always 'ok'.
        flat = dict(cells_out[0])
        flat.pop("label", None)
        flat.pop("matrix", None)
        flat.pop("status", None)
        out.update(flat)
    else:
        out["formation_energies_ev"] = [c["formation_energy_ev"] for c in cells_out]
    return orm.Dict(dict=out)


class DefectsWorkChainBase(WorkChain):
    """Abstract defect-formation-energy WorkChain."""

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.input("structure", valid_type=orm.StructureData, required=True)
        spec.input(
            "supercell_matrix",
            valid_type=orm.List,
            required=False,
            help="Diagonal supercell repetition, e.g. [2, 2, 2]. "
            "Omit to use the input structure as the host cell.",
        )
        spec.input(
            "supercell_matrices",
            valid_type=orm.List,
            required=False,
            help=(
                "List of supercell matrices for a supercell-size scan, e.g. "
                "[[2, 2, 2], [3, 3, 3], [4, 4, 4]] (each entry a diagonal "
                "shorthand or a full 3x3 matrix). One host + one defect "
                "calculation is run per matrix and every cell gets its own "
                "formation energy in 'output_parameters.cells'."
            ),
        )
        spec.input(
            "supercell_cells",
            valid_type=orm.List,
            required=False,
            help=(
                "Per-cell spec for a supercell scan with individual settings, "
                "e.g. [{'matrix': [2, 2, 2], 'kpoints_mesh': [7, 7, 7]}, "
                "{'matrix': [3, 3, 3], 'kpoints_mesh': [5, 5, 5]}]. Each "
                "entry takes 'matrix' plus optional 'kpoints_mesh' "
                "([n1, n2, n3]), 'kpoints_distance' (1/A) and 'label', plus "
                "per-cell SCF overrides such as {'matrix': [6, 6, 6], "
                "'mixing_ndim': 24, 'scf_nmax': 250}. "
                "Takes precedence over 'supercell_matrices'."
            ),
        )
        spec.input(
            "max_iterations",
            valid_type=orm.Int,
            required=False,
            help=(
                "Restart budget handed to each child AbacusBaseWorkChain "
                "(ABACUS only; FLEUR manages its own restarts). Defaults to "
                "0 — a failed host/defect SCF is NOT auto-restarted, because "
                "the plugin's retry ladder (scf_nmax → mixing_beta) is "
                "counter-productive once the per-cell SCF settings are tuned "
                "(lowering mixing_beta below 0.1 even disables ABACUS's "
                "Kerker preconditioner) and every retry re-runs the whole "
                "expensive supercell."
            ),
        )
        spec.input(
            "defect",
            valid_type=orm.Dict,
            required=True,
            help=(
                "Defect definition: {'type': 'vacancy'|'interstitial', "
                "'site_index': int (vacancy), 'element': str, "
                "'position': [x,y,z] fractional (interstitial), 'label': str}."
            ),
        )
        spec.input(
            "wf_parameters",
            valid_type=orm.Dict,
            required=False,
            help=f"Workflow settings: {{'{MODE_KEY}': 'relax'|'scf'}} — "
            "relax optimizes atomic positions only (cell fixed).",
        )
        spec.input(
            "defect_structure",
            valid_type=orm.StructureData,
            required=False,
            help=(
                "Seed for the defective cell: use this (already relaxed) "
                "structure instead of carving the defect out of the perfect "
                "supercell. Only valid when a single supercell is requested. "
                "Two uses: (a) continue a relaxation that ran out of "
                "wall-time without redoing the geometry, and (b) resume from "
                "a structure that a previous CalcJob already relaxed — with "
                "the same parameters / k-points / scheduler options the "
                "relax leg then hits the AiiDA cache and the WorkChain "
                "finishes in seconds."
            ),
        )

        spec.output("output_parameters", valid_type=orm.Dict, required=True)
        spec.output("host_structure", valid_type=orm.StructureData, required=True)
        spec.output("defect_structure", valid_type=orm.StructureData, required=True)

        spec.outline(
            cls.generate_structures,
            cls.submit_calculations,
            cls.gather_results,
        )

        spec.exit_code(0, "SUCCESS", "Defect formation energy computed.")
        spec.exit_code(
            300,
            "ERROR_CHILD",
            "No cell could be computed (every host/defect calculation failed).",
        )
        spec.exit_code(305, "ERROR_PARSER", "Failed to read the total energies.")
        spec.exit_code(
            310,
            "PARTIAL",
            "Some cells failed; the remaining formation energies were computed "
            "and stored (see 'failures' in output_parameters).",
        )

    # ------------------------------------------------------------------
    # Outline steps
    # ------------------------------------------------------------------

    def generate_structures(self):
        """Build the host supercell(s) and the defective structure(s).

        One (host, defect) pair per requested supercell matrix; without any
        matrix the input structure itself is the host cell.
        """
        specs = self._resolve_cells()
        matrices = [spec["matrix"] for spec in specs]
        if any(m is None for m in matrices):
            # a cell without a matrix (= the input cell) is only meaningful
            # on its own
            if len(matrices) != 1:
                raise ValueError(
                    "a cell without 'matrix' can only be the only cell of the "
                    f"run; got matrices {matrices!r}"
                )
            matrices = []  # the calcfunction clones the input structure
        built = _build_defect_cells_cf(
            structure=self.inputs.structure,
            defect_dict=self.inputs.defect,
            matrices_dict=orm.Dict(dict={"matrices": matrices}),
        )
        # ``built`` is a dict of stored StructureData nodes keyed
        # ``host_<i>`` / ``defect_<i>`` (a calcfunction may return a dict).
        seed = self.inputs.get("defect_structure")
        if seed is not None:
            if len(specs) != 1:
                raise ValueError(
                    f"'defect_structure' can only be used with a single "
                    f"supercell; got {len(specs)} cells"
                )
            self.report(
                f"cell {specs[0].get('label') or specs[0].get('matrix')}: "
                f"defect cell seeded from StructureData<{seed.pk}> "
                f"({len(seed.sites)} sites) instead of a freshly built vacancy"
            )
        self.ctx.cells = []
        for i, spec in enumerate(specs):
            matrix = spec["matrix"]
            cell = {
                "index": i,
                "matrix": matrix,
                "label": spec.get("label")
                or (supercell_label(matrix) if matrix is not None else "host_cell"),
                "host": built[f"host_{i}"],
                "defect": seed if seed is not None else built[f"defect_{i}"],
                "kpoints_mesh": spec.get("kpoints_mesh"),
                "kpoints_distance": spec.get("kpoints_distance"),
                # per-cell SCF overrides (ABACUS INPUT keys), e.g.
                # {'mixing_ndim': 24} for a large supercell
                "scf": dict(spec.get("scf") or {}),
            }
            # per-cell k-points: a KpointsData node built by a calcfunction
            if cell["kpoints_mesh"] or cell["kpoints_distance"]:
                cell["kpoints"] = _make_kpoints_cf(
                    spec=orm.Dict(
                        dict={
                            "mesh": cell["kpoints_mesh"],
                            "distance": cell["kpoints_distance"],
                        }
                    ),
                    structure=cell["host"],
                )
            self.ctx.cells.append(cell)
            self.report(
                f"cell {cell['label']}: host {len(cell['host'].sites)} sites, "
                f"defect {len(cell['defect'].sites)} sites, "
                f"k-mesh {cell['kpoints_mesh'] or cell['kpoints_distance'] or 'preset'}"
            )
        # legacy single-cell handles
        self.ctx.host = self.ctx.cells[0]["host"]
        self.ctx.defect = self.ctx.cells[0]["defect"]
        self.ctx.defect_dict = dict(self.inputs.defect.get_dict())

    def submit_calculations(self):
        """Submit the host and defect calculations of every cell in parallel.

        The host (perfect) cell always runs a plain SCF, even when the
        workflow is in ``relax`` mode — see :meth:`_modes`.
        """
        from aiida.engine import ToContext

        host_mode, defect_mode = self._modes()
        submissions = {}
        from aiida_uranium_workflow.utils.defects import defect_center

        defect = dict(self.inputs.defect.get_dict())
        for cell in self.ctx.cells:
            i = cell["index"]
            # Cartesian position of the defect site (vacancy = removed
            # site, interstitial = inserted position) — the backends use
            # it to flag the atoms near the defect for selective
            # relaxation (``relax_settings.selective_relax_radius``).
            try:
                center = defect_center(cell["host"], defect)
            except (KeyError, ValueError, IndexError):
                center = None
            for kind, mode in (("host", host_mode), ("defect", defect_mode)):
                inputs = self._make_calc_inputs(
                    cell[kind],
                    f"{kind}_{cell['label']}",
                    kpoints=cell.get("kpoints"),
                    scf_overrides=cell.get("scf") or None,
                    defect_center=center,
                    mode=mode,
                )
                submissions[f"{kind}_{i}_wc"] = self.submit(
                    self._wc_cls(mode), **inputs
                )
        self.report(
            f"submitted {len(submissions)} calculations "
            f"(host: {host_mode}, defect: {defect_mode})"
        )
        return ToContext(**submissions)

    def gather_results(self):
        """Read energies, compute one formation energy per cell, store outputs.

        A cell whose host/defect child failed (or whose energy cannot be
        read) is recorded in ``failures`` and skipped, so a partially
        failed scan still yields the formation energies of the cells that
        did finish — see the module docstring.
        """
        cells_data = []
        ok_cells = []
        failures = []
        host_mode, defect_mode = self._modes()
        for cell in self.ctx.cells:
            i = cell["index"]
            host_wc = getattr(self.ctx, f"host_{i}_wc", None)
            defect_wc = getattr(self.ctx, f"defect_{i}_wc", None)

            host_ok = bool(getattr(host_wc, "is_finished_ok", False))
            defect_ok = bool(getattr(defect_wc, "is_finished_ok", False))
            if host_wc is None or defect_wc is None or not host_ok or not defect_ok:
                failures.append(
                    {
                        "label": cell["label"],
                        "matrix": cell["matrix"],
                        "reason": "child_failed",
                        "host_ok": host_ok,
                        "defect_ok": defect_ok,
                        "host_pk": getattr(host_wc, "pk", None),
                        "host_exit_status": getattr(host_wc, "exit_status", None),
                        "host_exit_message": getattr(host_wc, "exit_message", None),
                        "defect_pk": getattr(defect_wc, "pk", None),
                        "defect_exit_status": getattr(defect_wc, "exit_status", None),
                        "defect_exit_message": getattr(defect_wc, "exit_message", None),
                    }
                )
                self.report(
                    f"cell {cell['label']}: SKIPPED — host finished_ok={host_ok} "
                    f"(pk={getattr(host_wc, 'pk', None)}, "
                    f"exit={getattr(host_wc, 'exit_status', None)}), defect "
                    f"finished_ok={defect_ok} "
                    f"(pk={getattr(defect_wc, 'pk', None)}, "
                    f"exit={getattr(defect_wc, 'exit_status', None)})"
                )
                continue

            relaxed_defect = None
            if defect_mode == "relax":
                relaxed_defect = self._relaxed_structure(defect_wc)
                if relaxed_defect is None:
                    failures.append(
                        {
                            "label": cell["label"],
                            "matrix": cell["matrix"],
                            "reason": "missing_relaxed_structure",
                            "host_pk": getattr(host_wc, "pk", None),
                            "defect_pk": getattr(defect_wc, "pk", None),
                        }
                    )
                    self.report(
                        f"cell {cell['label']}: SKIPPED — relax child "
                        f"(pk={getattr(defect_wc, 'pk', None)}) returned no "
                        f"relaxed structure"
                    )
                    continue

            try:
                e_host = self._read_energy(host_wc, host_mode)
                e_defect = self._read_energy(defect_wc, defect_mode)
            except Exception as exc:  # noqa: BLE001 — one cell, not the whole scan
                failures.append(
                    {
                        "label": cell["label"],
                        "matrix": cell["matrix"],
                        "reason": "energy_read_failed",
                        "host_pk": getattr(host_wc, "pk", None),
                        "defect_pk": getattr(defect_wc, "pk", None),
                        "error": repr(exc),
                    }
                )
                self.report(
                    f"cell {cell['label']}: SKIPPED — could not read total "
                    f"energies: {exc!r}"
                )
                continue

            ok_cells.append(
                {
                    "host": cell["host"],
                    "defect": (
                        relaxed_defect
                        if relaxed_defect is not None
                        else cell["defect"]
                    ),
                }
            )
            # per-child runtime (wall time + electronic steps) for the report
            host_sum = self._read_summary(host_wc) or {}
            defect_sum = self._read_summary(defect_wc) or {}
            t_host, t_defect = host_sum.get("time_s"), defect_sum.get("time_s")
            # Optional post-relax verification: forces/stress of the final
            # SCF (``verify_forces`` / ``verify_stress``) against the relax
            # thresholds. Only the atoms that were ALLOWED to move during
            # the (possibly selective) relaxation are compared — the frozen
            # ones keep their large constraint forces by design.
            relax_cfg_pre = (
                self.inputs.relax_settings.get_dict()
                if "relax_settings" in self.inputs
                else {}
            )
            mask = None
            radius = float(relax_cfg_pre.get("selective_relax_radius") or 0.0)
            if radius > 0.0:
                try:
                    from aiida_uranium_workflow.utils.defects import (
                        defect_center,
                        selective_dynamics_flags,
                    )

                    center = defect_center(
                        cell["host"], dict(self.inputs.defect.get_dict())
                    )
                    flags = selective_dynamics_flags(cell["defect"], center, radius)
                    if flags:
                        mask = [any(flag) for flag in flags]
                except Exception:  # noqa: BLE001 — verification is best-effort
                    mask = None
            metrics = self._read_force_metrics(defect_wc, mask) or {}
            max_force = metrics.get("max_force_ev_perA")
            max_force_component = metrics.get("max_force_component_ev_perA")
            max_stress = metrics.get("max_stress_kbar")
            relax_cfg = relax_cfg_pre
            force_cutoff = relax_cfg.get("force_cutoff")
            stress_cutoff = relax_cfg.get("stress_cutoff")
            force_passed = (
                None
                if max_force is None or force_cutoff is None
                else bool(float(max_force) <= float(force_cutoff))
            )
            stress_passed = (
                None
                if max_stress is None or stress_cutoff is None
                else bool(float(max_stress) <= float(stress_cutoff))
            )
            cells_data.append(
                {
                    "label": cell["label"],
                    "matrix": cell["matrix"],
                    "host_natoms": len(cell["host"].sites),
                    "defect_natoms": len(cell["defect"].sites),
                    "energy_host_ev": e_host,
                    "energy_defect_ev": e_defect,
                    "kpoints_mesh": cell.get("kpoints_mesh"),
                    "kpoints_distance": cell.get("kpoints_distance"),
                    "scf": cell.get("scf") or {},
                    # Per-leg calculation mode: the perfect host runs an SCF
                    # even in relax mode (see ``_modes``).
                    "host_mode": host_mode,
                    "defect_mode": defect_mode,
                    # Effective ABACUS scf_thr actually handed to each leg
                    # (host N vs defect N−1 for a vacancy). None when the
                    # scf_thr_per_atom switch is off — the report prints —.
                    "scf_thr_host": self._effective_scf_thr(
                        len(cell["host"].sites), cell.get("scf")
                    ),
                    "scf_thr_defect": self._effective_scf_thr(
                        len(cell["defect"].sites), cell.get("scf")
                    ),
                    "time_host_s": t_host,
                    "time_defect_s": t_defect,
                    "time_total_s": (
                        t_host + t_defect
                        if t_host is not None and t_defect is not None
                        else None
                    ),
                    "scf_steps_host": host_sum.get("scf_steps"),
                    "scf_steps_defect": defect_sum.get("scf_steps"),
                    # post-relax verification at the final-SCF parameters
                    "final_max_force_ev_perA": max_force,
                    "final_max_force_component_ev_perA": max_force_component,
                    "final_max_stress_kbar": max_stress,
                    "force_cutoff_ev_perA": force_cutoff,
                    "stress_cutoff_kbar": stress_cutoff,
                    "force_check_passed": force_passed,
                    "stress_check_passed": stress_passed,
                    "host_pk": getattr(host_wc, "pk", None),
                    "defect_pk": getattr(defect_wc, "pk", None),
                }
            )

        if not cells_data:
            self.report(
                f"all {len(self.ctx.cells)} cell(s) failed — no formation "
                f"energy computed; failures: "
                f"{[f['label'] for f in failures]}"
            )
            return self.exit_codes.ERROR_CHILD

        try:
            result = _summarize_defect_cells_cf(
                summary=orm.Dict(
                    dict={
                        "mode": self._mode(),
                        "host_mode": self._modes()[0],
                        "defect_mode": self._modes()[1],
                        "defect": self.ctx.defect_dict,
                        "cells": cells_data,
                        "failures": failures,
                        "n_cells_requested": len(self.ctx.cells),
                    }
                )
            )
            # ``result`` is a calcfunction output — a stored node — so it
            # can be returned as a WorkChain output (creating an unstored
            # ``orm.Dict`` here would make AiiDA's update_outputs reject it).
            self.out("output_parameters", result)
            # legacy structure outputs point at the first computed cell
            self.out("host_structure", ok_cells[0]["host"])
            self.out("defect_structure", ok_cells[0]["defect"])
        except Exception as exc:  # noqa: BLE001 — surface as ERROR_PARSER
            self.report(f"gather_results failed: {exc!r}")
            return self.exit_codes.ERROR_PARSER

        if failures:
            self.report(
                f"computed {len(cells_data)}/{len(self.ctx.cells)} cells; "
                f"{len(failures)} failed ({[f['label'] for f in failures]}) — "
                f"partial results stored"
            )
            return self.exit_codes.PARTIAL
        return None  # SUCCESS

    def _child_max_iterations(self, *, retry: bool = True) -> int:
        """Restart budget for the child host/defect WorkChains.

        The value is the **total** number of iterations of the plugin's
        ``BaseRestartWorkChain`` loop, not the number of retries: the check is
        ``ctx.iteration >= max_iterations`` *after* the first calculation, so

        * ``0`` (old default) — abort immediately, discarding the remedy the
          handler just applied;
        * ``1`` — still aborts (``1 >= 1``), i.e. a no-op;
        * ``2`` — run once, then let one handler-triggered retry through.

        ``2`` is what makes ``aiida-abacus``'s own ``302`` handler effective:
        it raises ``scf_nmax`` to 150 and reruns, which is exactly what the
        tight ``scf_nmax`` in the ``lcao_defect_scf``-style presets needs for
        cells of a few hundred atoms (measured: 51/53/63/115 electronic steps
        needed vs. the 50 in the preset).

        The **relaxation** leg keeps ``0`` (``retry=False``): a retry there
        re-runs the whole relaxation from scratch, and its dominant failure is
        a wall-time kill, where an automatic second attempt would double the
        cost for nothing.

        An explicit ``max_iterations`` input still overrides both legs.
        """
        if "max_iterations" in self.inputs:
            return int(self.inputs.max_iterations.value)
        return 2 if retry else 0

    def _scf_thr_per_atom(self):
        """Return the ``scf_thr = k × N_atom`` coefficient, or ``None``.

        Opt-in switch: only the ABACUS subclass implements it (from the
        protocol's ``scf_thr_per_atom``). ``None`` — the default for every
        backend and for protocols that do not set the key — keeps the SCF
        base preset in charge.
        """
        return None

    def _effective_scf_thr(self, n_atoms: int, scf_overrides=None):
        """Effective ``scf_thr`` for a cell of ``n_atoms`` atoms (or None).

        With ``scf_thr_per_atom = k`` the threshold is ``k × N_atom`` —
        **no floor, no cap**: the point is that a 1000-atom cell may run at
        ~1e-3 while a 16-atom cell stays at ~1e-5 (the density error that
        matters for E_f is per atom, and E_f = N·Δε amplifies whatever the
        host and defect fail to cancel). An explicit per-cell ``scf_thr``
        always wins over the formula, so the old override keeps its meaning.

        Returns ``None`` when the switch is off — the report then prints
        ``—`` for runs that predate it.
        """
        per_atom = self._scf_thr_per_atom()
        if per_atom is None:
            return None
        explicit = (scf_overrides or {}).get("scf_thr")
        if explicit is not None:
            return float(explicit)
        # ``.12g`` keeps 1e-6 × 432 at 0.000432 rather than
        # 0.00043200000000000006 in the ABACUS INPUT file.
        return float(f"{per_atom * n_atoms:.12g}")

    def _resolve_cells(self) -> list:
        """Return the per-cell specs for this WorkChain.

        ``supercell_cells`` (per-cell settings, e.g. k-meshes) wins over
        ``supercell_matrices`` (plain scan), which wins over the legacy
        single ``supercell_matrix``. With nothing given there is exactly
        one cell that uses the input structure as the host.
        """
        if "supercell_cells" in self.inputs:
            return normalize_supercell_cells(
                list(self.inputs.supercell_cells.get_list())
            )
        if "supercell_matrices" in self.inputs:
            return [
                {"matrix": m}
                for m in normalize_supercell_matrices(
                    list(self.inputs.supercell_matrices.get_list())
                )
            ]
        if "supercell_matrix" in self.inputs:
            return [
                {"matrix": m}
                for m in normalize_supercell_matrices(
                    list(self.inputs.supercell_matrix.get_list())
                )
            ]
        return [{"matrix": None}]

    # ------------------------------------------------------------------
    # Backend-specific hooks
    # ------------------------------------------------------------------

    def _wc_cls(self, mode: str | None = None):
        """Return the backend WorkChain class to submit.

        ``mode`` is the per-leg mode (``'scf'``/``'relax'``); ``None``
        means "the workflow-wide mode" (see :meth:`_modes`). The host leg
        of a ``relax`` WorkChain still passes ``mode='scf'`` here.
        """
        raise NotImplementedError

    def _make_calc_inputs(
        self, structure, label: str, *, kpoints=None, scf_overrides=None,
        defect_center=None, mode=None
    ) -> Dict[str, Any]:
        """Return the backend calculation inputs for ``structure``.

        ``label`` is ``"host"`` or ``"defect"`` (used for metadata);
        ``defect_center`` is the cartesian defect-site position (see
        :func:`aiida_uranium_workflow.utils.defects.defect_center`) used by
        the backends that support selective relaxation;
        ``mode`` is the per-leg mode (``None`` = workflow-wide mode).
        """
        raise NotImplementedError

    def _relaxed_structure(self, workchain):
        """Relaxed StructureData returned by a relax-mode defect child.

        ABACUS/VASP expose ``structure``; FLEUR exposes
        ``optimized_structure``. In relax mode this is the geometry the
        final SCF must start from (the input defect structure is still the
        unrelaxed vacancy). Returns ``None`` when no such output exists.
        """
        outputs = getattr(workchain, "outputs", None)
        for port in ("structure", "optimized_structure"):
            try:
                return getattr(outputs, port)
            except (AttributeError, KeyError):
                continue
        return None

    def _read_energy(self, workchain, mode: str | None = None) -> float:
        """Return the total energy (eV) of a finished child workchain.

        ``mode`` is the mode that child actually ran in (``'scf'`` or
        ``'relax'``), which may differ from the workflow-wide mode: the
        perfect host cell always runs a plain SCF (see :meth:`_modes`).
        """
        raise NotImplementedError

    def _read_summary(self, workchain) -> dict:
        """Optional per-child summary used for the runtime columns.

        Returns ``{"time_s": float | None, "scf_steps": int | None}`` (or
        ``{}`` when the backend has no unified summary, e.g. FLEUR — the
        report then prints ``—``). The ABACUS and VASP subclasses delegate
        to :func:`aiida_uranium_workflow.utils.parsers.fetch_summary`
        (ABACUS: wall time + log-derived SCF steps; VASP: CPU time +
        ``run_status`` SCF steps).
        """
        return {}

    def _read_force_metrics(self, workchain, mask=None) -> dict:
        """Optional max force / stress of a child's final SCF.

        Returns ``{"max_force_ev_perA": float, "max_stress_kbar": float}``
        (either key may be absent) or ``{}`` when the backend did not compute
        them. Implemented by the ABACUS subclass (``verify_forces`` /
        ``verify_stress`` in the protocol's ``relax`` block switch on
        ``cal_force`` / ``cal_stress`` for the final SCF) and by the VASP
        subclass (VASP always writes forces / stress for the final static).
        """
        return {}

    def _mode(self) -> str:
        """Resolve the calculation mode: ``'relax'`` (atomic positions
        only) or ``'scf'``."""
        if "wf_parameters" in self.inputs:
            mode = str(
                self.inputs.wf_parameters.get_dict().get(MODE_KEY, "scf")
            ).lower()
        else:
            mode = "scf"
        return mode if mode in ("relax", "scf") else "scf"

    def _modes(self) -> tuple:
        """Return ``(host_mode, defect_mode)`` for this WorkChain.

        The perfect host cell is a crystal with no force to relax: in
        ``relax`` mode it only needs a total energy, so it runs a plain
        **SCF** while the defective cell absorbs the ionic relaxation.
        Relaxing the host wasted a whole relax chain per supercell, and
        with a converged-but-noisy SCF the CG line search then chased the
        symmetry-breaking force noise (measured on α-U: max|F| 0.47 eV/Å
        in a *perfect* 256-atom cell, growing to 43–70 eV/Å once CG moved
        the atoms). In ``scf`` mode both legs are SCF, as before.
        """
        defect_mode = self._mode()
        host_mode = "scf" if defect_mode == "relax" else defect_mode
        return host_mode, defect_mode
