"""Defect WorkChain report generation.

Renders the neutral defect formation energy, the raw energy difference,
the chemical-potential correction and the host / defect cell summary
from the ``output_parameters`` of either backend's defect WorkChain.
"""

from __future__ import annotations

from ._common import (
    render_report_footer,
    render_report_header,
)
from typing import Any, Dict, List


def _fmt(value: Any, prec: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v, prec) for v in value) + "]"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        # supercell matrices / k-meshes are integers — no decimals
        return str(value)
    try:
        return f"{float(value):.{prec}f}"
    except (TypeError, ValueError):
        return str(value)


def generate_summary_table(output_params: Dict[str, Any]) -> str:
    """Render the formation-energy summary."""
    defect = output_params.get("defect") or {}
    n_ok = output_params.get("n_cells")
    n_req = output_params.get("n_cells_requested")
    n_failed = output_params.get("n_cells_failed")
    status = output_params.get("status")
    if status is None:
        status = "partial" if n_failed else "complete"
    rows = [
        ("status", f"**{status}**" if status == "partial" else status),
        (
            "cells computed",
            f"{n_ok} of {n_req}"
            + (f" — **{n_failed} failed**" if n_failed else "")
            if n_req is not None
            else None,
        ),
        ("defect type", defect.get("type")),
        ("defect label", defect.get("label")),
        ("mode", output_params.get("mode")),
        # Only shown when the legs really differ: in relax mode the perfect
        # host runs an SCF (nothing to relax) while the defect relaxes.
        (
            "host mode",
            output_params.get("host_mode")
            if output_params.get("host_mode") != output_params.get("mode")
            else None,
        ),
        ("host atoms", output_params.get("host_natoms")),
        ("defect atoms", output_params.get("defect_natoms")),
        ("host energy", f"{_fmt(output_params.get('host_energy_ev'))} eV"),
        ("defect energy", f"{_fmt(output_params.get('defect_energy_ev'))} eV"),
        ("E_defect − E_host", f"{_fmt(output_params.get('energy_difference_ev'))} eV"),
        ("formation energy", f"{_fmt(output_params.get('formation_energy_ev'))} eV"),
        ("formula", output_params.get("formula")),
    ]
    lines = ["| Property | Value |", "| --- | --- |"]
    for name, value in rows:
        if value is None:
            continue
        lines.append(f"| {name} | {value} |")
    return "\n".join(lines)


def generate_failures_table(output_params: Dict[str, Any]) -> str:
    """Render the cells that could not be computed.

    Present only for a partial scan: one row per failed supercell with the
    reason and the child WorkChain pks / exit statuses, so the missing
    data points are traceable from the report alone.
    """
    failures = output_params.get("failures") or []
    if not failures:
        return ""
    lines = [
        "| supercell | matrix | reason | host pk (exit) | defect pk (exit) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for f in failures:
        host = "—"
        if f.get("host_pk") is not None:
            host = f"{f['host_pk']} (exit={_fmt(f.get('host_exit_status'), 0)})"
        defect = "—"
        if f.get("defect_pk") is not None:
            defect = f"{f['defect_pk']} (exit={_fmt(f.get('defect_exit_status'), 0)})"
        reason = str(f.get("reason") or "—")
        if f.get("error"):
            reason += f": {f['error']}"
        lines.append(
            "| {label} | {matrix} | {reason} | {host} | {defect} |".format(
                label=f.get("label") or "—",
                matrix=_fmt(f.get("matrix")),
                reason=reason,
                host=host,
                defect=defect,
            )
        )
    return "\n".join(lines)


def _fmt_force(value: Any, passed: Any) -> str:
    """Render the verified max|F| of the final SCF (⚠ when above the cutoff)."""
    if value is None:
        return "—"
    try:
        text = f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)
    if passed is False:
        return f"{text} ⚠"
    return text


def _fmt_thr(value: Any) -> str:
    """Render an ``scf_thr`` (scientific, e.g. ``4.32e-04``) or ``—``."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.2e}"
    except (TypeError, ValueError):
        return str(value)


def generate_cells_table(output_params: Dict[str, Any]) -> str:
    """Render the per-supercell formation energies (multi-cell scans).

    One row per computed supercell matrix; a supercell-size scan shows
    whether E_f is converged with respect to the cell size. The runtime
    columns mirror the supercell report (``time`` / ``scf steps``) — here
    split into the host and defect legs, since every cell runs both.
    The ``scf_thr`` columns show the effective threshold when the
    ``scf_thr_per_atom`` switch scaled it (``k × N_atom``; host and defect
    differ because a vacancy removes one atom), and ``—`` otherwise.
    """
    cells = output_params.get("cells") or []
    lines = [
        "| supercell | matrix | k-mesh | N_host | N_defect | E_host (eV) | "
        "E_defect (eV) | E_f (eV) | t_host (s) | t_defect (s) | "
        "steps host | steps defect | scf_thr host | scf_thr defect | "
        "max|F| norm final (eV/Å) | max|F| comp final (eV/Å) | "
        "relax force_cutoff (eV/Å) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
        "--- | --- | --- | --- | --- |",
    ]
    for cell in cells:
        mesh = cell.get("kpoints_mesh")
        if mesh is None and cell.get("kpoints_distance") is not None:
            mesh = f"{_fmt(cell['kpoints_distance'])} Å⁻¹"
        steps_host = cell.get("scf_steps_host")
        steps_defect = cell.get("scf_steps_defect")
        lines.append(
            "| {label} | {matrix} | {mesh} | {nh} | {nd} | {eh} | {ed} | {ef} | "
            "{th} | {td} | {sh} | {sd} | {sth} | {std} | {mf} | {mc} | {fc} |".format(
                label=cell.get("label") or "—",
                matrix=_fmt(cell.get("matrix")),
                mesh=_fmt(mesh) if mesh is not None else "preset",
                nh=cell.get("host_natoms"),
                nd=cell.get("defect_natoms"),
                eh=_fmt(cell.get("host_energy_ev"), 4),
                ed=_fmt(cell.get("defect_energy_ev"), 4),
                ef=_fmt(cell.get("formation_energy_ev"), 4),
                th=_fmt(cell.get("time_host_s"), 0),
                td=_fmt(cell.get("time_defect_s"), 0),
                sh=steps_host if steps_host is not None else "—",
                sd=steps_defect if steps_defect is not None else "—",
                sth=_fmt_thr(cell.get("scf_thr_host")),
                std=_fmt_thr(cell.get("scf_thr_defect")),
                mf=_fmt_force(
                    cell.get("final_max_force_ev_perA"),
                    cell.get("force_check_passed"),
                ),
                mc=_fmt_force(
                    cell.get("final_max_force_component_ev_perA"), None
                ),
                fc=_fmt(cell.get("force_cutoff_ev_perA"), 3),
            )
        )
    return "\n".join(lines)


def _backfill_runtime_metrics(
    output_params: Dict[str, Any], workchain_node, workflow_type: str
) -> Dict[str, Any]:
    """Fill missing ``time_*_s`` / ``scf_steps_*`` from the child nodes.

    ``gather_results`` stores the per-leg runtime / SCF-step columns in
    ``output_parameters`` at run time, so a run computed before the parser
    exposed them (e.g. VASP before ``run_status`` was read, or a FLEUR run
    that has no unified summary) keeps ``None`` there forever. The child
    WorkChain pks *are* stored, so the report can re-derive the two
    columns from the nodes — purely presentational, the stored Dict is
    never modified (a local copy is returned).

    Best-effort by design: a missing / unreadable node, an archive that
    does not contain the children or an unknown backend simply leaves the
    column at ``—``. Nothing here can make a report fail.
    """
    cells = output_params.get("cells") or []
    if workchain_node is None or not cells:
        return output_params
    pending = [
        cell
        for cell in cells
        if any(
            cell.get(key) is None
            for key in ("time_host_s", "time_defect_s", "scf_steps_host", "scf_steps_defect")
        )
        and (cell.get("host_pk") is not None or cell.get("defect_pk") is not None)
    ]
    if not pending:
        return output_params

    try:
        from aiida.orm import load_node

        from aiida_uranium_workflow.utils.parsers import fetch_summary
    except Exception:  # noqa: BLE001 — reporting must never hard-fail
        return output_params

    summaries: Dict[Any, dict] = {}

    def _summary(pk) -> dict:
        if pk not in summaries:
            try:
                summaries[pk] = fetch_summary(load_node(int(pk)), workflow_type) or {}
            except Exception:  # noqa: BLE001 — best-effort, see docstring
                summaries[pk] = {}
        return summaries[pk]

    new_cells = []
    for cell in cells:
        if not any(
            cell.get(key) is None
            for key in ("time_host_s", "time_defect_s", "scf_steps_host", "scf_steps_defect")
        ):
            new_cells.append(cell)
            continue
        cell = dict(cell)
        for pk_key, time_key, steps_key in (
            ("host_pk", "time_host_s", "scf_steps_host"),
            ("defect_pk", "time_defect_s", "scf_steps_defect"),
        ):
            if cell.get(time_key) is not None and cell.get(steps_key) is not None:
                continue
            pk = cell.get(pk_key)
            if pk is None:
                continue
            summary = _summary(pk)
            if cell.get(time_key) is None and summary.get("time_s") is not None:
                cell[time_key] = summary["time_s"]
            if cell.get(steps_key) is None and summary.get("scf_steps") is not None:
                cell[steps_key] = summary["scf_steps"]
        new_cells.append(cell)

    enriched = dict(output_params)
    enriched["cells"] = new_cells
    return enriched


def generate_report(
    output_params: Dict[str, Any],
    pk: int,
    workflow_type: str,
    workchain_node=None,
    figure_dir: str | None = None,
    report_stem: str | None = None,
) -> str:
    """Generate a complete Markdown report for a defect WorkChain."""
    output_params = _backfill_runtime_metrics(
        output_params, workchain_node, workflow_type
    )
    cells = output_params.get("cells") or []
    failures = output_params.get("failures") or []
    lines: List[str] = [
        render_report_header(
            title="Defect Formation Energy Report",
            workflow_type=workflow_type,
            pk=pk,
        ),
        "",
        "## Summary",
        "",
        generate_summary_table(output_params),
        "",
    ]
    if failures:
        lines += [
            "> **Partial result**: "
            f"{output_params.get('n_cells_failed', len(failures))} of "
            f"{output_params.get('n_cells_requested', len(cells) + len(failures))} "
            "supercell(s) failed and are missing below — the remaining "
            "formation energies are complete and usable.",
            "",
        ]
    if workchain_node is not None and not getattr(workchain_node, "is_finished_ok", True):
        lines += [
            "> **WorkChain exit status**: "
            f"`{getattr(workchain_node, 'exit_status', None)}` "
            f"({getattr(workchain_node, 'exit_message', '') or 'no message'}) — "
            "the report covers every cell that finished OK.",
            "",
        ]
    if len(cells) > 1 or failures:
        defect = output_params.get("defect") or {}
        lines += [
            f"## Supercell convergence ({len(cells)} cells"
            + (f", {len(failures)} failed" if failures else "")
            + ")",
            "",
            f"Defect: **{defect.get('type', '?')}**"
            f"{' (' + str(defect.get('label')) + ')' if defect.get('label') else ''}"
            f" — E_f = E_defect − E_host × N_defect/N_host.",
            "",
            generate_cells_table(output_params),
            "",
        ]
        if failures:
            lines += [
                "## Failed cells",
                "",
                generate_failures_table(output_params),
                "",
            ]
    lines += [render_report_footer()]
    return "\n".join(lines)
