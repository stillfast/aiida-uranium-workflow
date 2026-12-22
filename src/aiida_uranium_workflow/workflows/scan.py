"""Ordered parameter grids and partial results shared by calibration WorkChains."""

from itertools import product

from aiida import orm


def convergence_grid(inputs, backend):
    """Keep the original nesting order and plugin-specific k-point units."""
    abacus = backend == "abacus"
    mode = "distance" if abacus else "spacing"
    port = f"kpoints_{mode}_list"
    values = getattr(inputs, port, None)
    if values is None:
        values = getattr(inputs, "kpoints_list", None)
        if values is None:
            raise ValueError(f"Either {port} or kpoints_list must be provided")
        mode = "mesh"
    cuts = (inputs.ecutwfc_list if abacus else inputs.encut_list).get_list()
    grid = values.get_list()
    return mode, list(product(cuts, grid) if abacus else product(grid, cuts))


def gather_scan(process, labels, parser, *, configs=None, **kwargs):
    """Keep failed children for diagnosis and omit missing children in lockstep."""
    pks, matched = [], []
    ok = True
    for index, label in enumerate(labels):
        child = getattr(process.ctx, label, None)
        if child is None:
            ok = False
            continue
        pks.append(child.pk)
        if configs is not None:
            matched.append(configs[index])
        if not child.is_finished_ok:
            ok = False
    if configs is not None:
        kwargs["magmom_configs"] = orm.List(list=matched)
    process.out("output_parameters", parser(child_pks=orm.List(list=pks), **kwargs))
    if not ok:
        return process.exit_codes.ERROR_CHILD


def convergence_report(children, backend, mode=None):
    """Collect cutoff scans in eV while retaining failed point statuses."""
    from aiida_uranium_workflow.utils.labels import (
        format_abacus_convergence_label,
        format_vasp_convergence_sweep_label,
    )
    from aiida_uranium_workflow.utils.parsers import fetch_summary

    result = {
        key: {}
        for key in (
            "total_energy",
            "num_atoms",
            "total_energy_per_atom",
            "wall_time_seconds",
            "status",
        )
    }
    if mode is not None:
        result["kpoints_mode"] = mode.value
    for child in children:
        inputs = child.inputs
        if backend == "abacus":
            cutoff = inputs.abacus.parameters.get_dict()["input"]["ecutwfc"]
            format_label = format_abacus_convergence_label
            spacing = getattr(inputs, "kpoints_distance", None)
        else:
            cutoff = inputs.parameters.get_dict()["incar"]["encut"]
            format_label = format_vasp_convergence_sweep_label
            spacing = getattr(inputs, "kpoints_spacing", None)
        if spacing is not None:
            grid = spacing.value
        elif hasattr(inputs, "kpoints"):
            grid = inputs.kpoints.get_kpoints_mesh()[0]
        else:
            continue
        label = format_label(cutoff, grid)
        result["status"][label] = (
            child.exit_status if child.exit_status is not None else -1
        )
        if not child.is_finished_ok:
            continue
        summary = fetch_summary(child, backend)
        energy, n = summary["energy_ev"], summary["natoms"]
        result["total_energy"][label] = energy
        result["wall_time_seconds"][label] = summary["time_s"]
        if n:
            result["num_atoms"][label] = n
            if energy is not None:
                result["total_energy_per_atom"][label] = energy / n
    return result


def smear_report(children, backend, read_entropy):
    """Extract entropy independently of energy without reusing a previous atom count."""
    from aiida_uranium_workflow.utils.labels import format_smear_label
    from aiida_uranium_workflow.utils.parsers import fetch_summary

    result = {
        key: {}
        for key in (
            "total_energy",
            "num_atoms",
            "eentropy",
            "eentropy_per_atom",
            "wall_time_seconds",
            "scf_steps",
            "status",
        )
    }
    for child in children:
        if backend == "abacus":
            params = child.inputs.abacus.parameters.get_dict()["input"]
            label = format_smear_label(
                params["smearing_method"], params["smearing_sigma"]
            )
        else:
            params = child.inputs.parameters.get_dict()["incar"]
            label = format_smear_label(params["ismear"], params["sigma"])
        result["status"][label] = (
            child.exit_status if child.exit_status is not None else -1
        )
        if not child.is_finished_ok:
            continue
        n = None
        try:
            summary = fetch_summary(child, backend)
            result["total_energy"][label] = summary["energy_ev"]
            result["wall_time_seconds"][label] = summary["time_s"]
            result["scf_steps"][label] = summary["scf_steps"]
            n = summary.get("natoms")
        except Exception as exc:
            result["total_energy"][label] = f"Parsing failed: {exc}"
            result["wall_time_seconds"][label] = None
        try:
            entropy = read_entropy(child.outputs.retrieved)
            result["eentropy"][label] = entropy
            if entropy is not None and n:
                result["num_atoms"][label] = n
                result["eentropy_per_atom"][label] = entropy / n
        except Exception as exc:
            result["eentropy"][label] = f"Parsing failed: {exc}"
    return result
