"""Input builders for direct ABACUS and VASP base WorkChains."""

from __future__ import annotations

import copy
from typing import Any

from .base import SoftwareAdapter


def sampling_inputs(entry: dict, distance_key: str) -> dict:
    """Select the plugin's spacing port or an explicit unshifted mesh."""
    from aiida import orm

    if distance_key in entry:
        return {distance_key: orm.Float(float(entry[distance_key]))}
    if "kpoints_mesh" in entry:
        points = orm.KpointsData()
        points.set_kpoints_mesh([int(n) for n in entry["kpoints_mesh"]])
        return {"kpoints": points}
    return {}


def abacus_sampling(entry: dict) -> dict:
    """Shared ABACUS sampling and optional family for base and relax."""
    from aiida import orm

    inputs = sampling_inputs(entry, "kpoints_distance")
    if "pseudo_family" in entry:
        inputs["pseudo_family"] = orm.Str(str(entry["pseudo_family"]))
    return inputs


class AbacusBaseWorkChainAdapter(SoftwareAdapter):
    """Build inputs accepted directly by ``abacus.base``."""

    name = "abacus"

    def _workchain_entry_point(self) -> str:
        return "abacus.base"

    def _build_workchain_inputs(self, structure) -> dict[str, Any]:
        from aiida import orm

        entry = self.software_params
        inputs: dict[str, Any] = {
            "abacus": {
                "code": orm.load_code(self.code_label),
                "parameters": orm.Dict(copy.deepcopy(entry["parameters"])),
                "structure": structure,
                "metadata": {},
            }
        }
        # Forward the preset's ``setting`` block (e.g.
        # ``additional_retrieve_list: ["SPIN1_CHG.cube"]`` /
        # ``retrieve_charge_density: true``) to the abacus.base child,
        # which passes it on to the AbacusCalculation's ``settings``
        # input (controls which OUT.<suffix> files get retrieved).
        setting = entry.get("setting") or entry.get("settings")
        if setting:
            inputs["abacus"]["settings"] = orm.Dict(copy.deepcopy(dict(setting)))
        # Forward ``extra_files`` (SinglefileData / FolderData placed into
        # the calculation folder, e.g. an SPIN1_CHG.cube read by
        # ``init_chg file`` + ``read_file_dir ./chg/``) and the optional
        # destination basepath. The preset syntax::
        #
        #   extra_files:
        #     chg: 379124          # SinglefileData pk or uuid
        #   extra_files_basepath: chg
        #
        # Each key is an arbitrary label; the file lands at
        # ``<extra_files_basepath>/<node.filename>`` in the calc folder.
        from .base import resolve_extra_files

        extra_files = resolve_extra_files(entry.get("extra_files"))
        if extra_files:
            inputs["abacus"]["extra_files"] = extra_files
        if entry.get("extra_files_basepath"):
            inputs["abacus"]["extra_files_basepath"] = orm.Str(
                str(entry["extra_files_basepath"])
            )
        inputs.update(abacus_sampling(entry))
        return inputs


class VaspBaseWorkChainAdapter(SoftwareAdapter):
    """Build inputs accepted directly by ``vasp.v2.vasp``."""

    name = "vasp"

    def _workchain_entry_point(self) -> str:
        return "vasp.v2.vasp"

    def _build_workchain_inputs(self, structure) -> dict[str, Any]:
        from aiida import orm

        entry = self.software_params
        incar = copy.deepcopy(entry.get("parameters", {}).get("incar", {}))
        inputs: dict[str, Any] = {
            "code": orm.load_code(self.code_label),
            "structure": structure,
            "parameters": orm.Dict(dict={"incar": incar}),
            "potential_family": orm.Str(str(entry["potential_family"])),
            "potential_mapping": orm.Dict(dict=entry["potential_mapping"]),
            "calc": {"metadata": {}},
        }
        inputs.update(sampling_inputs(entry, "kpoints_spacing"))
        return inputs
