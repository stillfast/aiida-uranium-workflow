"""Scheduler for the defect workflow.

Binds the defect workflow to:

* ``parameters/defects.yml`` (protocol — per preset, an ``abacus``, a
  ``fleur`` and a ``vasp`` block with the supercell / defect / relax-or-scf / chemical
  potential settings; the same per-backend layout as magmom.yml)
* ``parameters/abacus/scf.yml`` / ``parameters/fleur/scf.yml`` /
  ``parameters/vasp/scf.yml``
  (per-backend SCF base)
* a parser hook that forwards the protocol section into
  ``workflow_data``
* the orchestrator below

Like eos / elastic / relax, defects is **not** a parameter sweep — one
defect WorkChain is submitted per (backend, preset).
"""

from __future__ import annotations

from aiida_uranium_workflow.input_builders.defects import (
    AbacusDefectsAdapter,
    FleurDefectsAdapter,
    VaspDefectsAdapter,
)
from aiida_uranium_workflow.schedulers.base import (
    register_workflow,
    WorkflowOrchestrator,
)
from typing import Any, Dict


#: Backends the defect workflow knows about.
DEFECTS_BACKENDS = ("abacus", "fleur", "vasp")

#: Protocol key whose content is merged into every backend block.
SHARED_KEY = "shared"


def _deep_merge(base: Any, override: Any) -> Any:
    """Recursively merge ``override`` onto ``base`` (override wins).

    Mappings are merged key by key; any other type (including lists, so a
    backend can replace ``supercell_cells`` wholesale) is taken from
    ``override``. Neither argument is modified.
    """
    if isinstance(base, dict) and isinstance(override, dict):
        merged = {key: value for key, value in base.items()}
        for key, value in override.items():
            merged[key] = _deep_merge(base[key], value) if key in base else value
        return merged
    return override


def parse_defects_protocol(protocol: Dict[str, Any]) -> Dict[str, Any]:
    """Split the protocol section into per-backend blocks.

    A preset may carry a ``shared:`` mapping with the settings that do not
    depend on the backend (``supercell_matrix`` / ``supercell_cells`` /
    ``defect`` / ``wf_parameters`` / the backend-agnostic part of
    ``relax_settings`` and of the ``relax`` block). Its content is
    deep-merged into every backend block of the preset, with the backend
    block winning on conflicts — so the usual preset only repeats what is
    genuinely backend-specific::

        vacancy_relax:
          shared:
            supercell_matrices: [[2, 2, 2], [4, 2, 2]]
            defect: {type: vacancy, site_index: 0, element: U, label: vac_U_0}
            wf_parameters: {mode: relax}
            relax: {kpoints_mesh: [2, 2, 2], verify_forces: true}
          abacus:
            relax: {parameters: {scf_thr: 1e-4}}
          vasp:
            relax: {parameters: {encut: 300}}

    Only the backends explicitly listed in the preset are returned (a
    preset with a ``shared:`` section and no backend block applies to all
    backends). Unknown keys produce a warning instead of being silently
    dropped.
    """
    if not protocol:
        return {}
    shared = protocol.get(SHARED_KEY) or {}
    if not isinstance(shared, dict):
        raise ValueError(
            f"defects protocol: '{SHARED_KEY}' must be a mapping "
            f"(got {type(shared).__name__})"
        )
    unknown = sorted(set(protocol) - set(DEFECTS_BACKENDS) - {SHARED_KEY})
    if unknown:
        import warnings

        warnings.warn(
            f"defects protocol: unknown key(s) {unknown} — the allowed keys "
            f"are {list(DEFECTS_BACKENDS)} plus '{SHARED_KEY}'",
            stacklevel=2,
        )
    explicit = [backend for backend in DEFECTS_BACKENDS if backend in protocol]
    targets = explicit or (list(DEFECTS_BACKENDS) if shared else [])
    return {
        backend: _deep_merge(shared, dict(protocol.get(backend) or {}))
        for backend in targets
    }


class DefectsWorkflowOrchestrator(WorkflowOrchestrator):
    """Orchestrator for the defect workflow."""

    ADAPTERS = {
        "abacus": AbacusDefectsAdapter,
        "fleur": FleurDefectsAdapter,
        "vasp": VaspDefectsAdapter,
    }

    BACKENDS = ("abacus", "fleur", "vasp")

    #: Per-backend preset-subkey mapping — both backends share the
    #: unified ``parameters/<backend>/scf.yml``.
    PRESET_SUBKEYS: dict[str, str] = {
        "abacus": "scf",
        "fleur": "scf",
        "vasp": "scf",
    }


register_workflow(
    name="defects",
    protocol_file="defects.yml",
    parser_hook=parse_defects_protocol,
    orchestrator_cls=DefectsWorkflowOrchestrator,
)
