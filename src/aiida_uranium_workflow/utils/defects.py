"""Defect-structure utilities shared by the ABACUS / FLEUR defect workflows.

Structure generation follows the standard defect methodology (same as
aiida-defects / pymatgen):

1. ``make_supercell`` — scale the (primitive) cell via pymatgen's
   ``make_supercell`` (the supercell is reduced back to the primitive
   cell of the super-lattice).
2. ``create_vacancy`` — remove the atom at ``site_index`` of the
   supercell (a vacancy).
3. ``create_interstitial`` — insert an atom of ``element`` at a
   fractional coordinate inside the supercell (an interstitial).

The neutral formation energy follows aiida-defects::

    E_f = E_defect − E_host − Σ_i n_i·μ_i

with ``n_i`` the atom-count change of species ``i`` (+1 inserted,
−1 removed) and ``μ_i`` its chemical potential (eV, per-atom reference
energy; 0 when not supplied).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def make_supercell(structure, supercell_matrix: List[int]):
    """Return the supercell of ``structure`` as an AiiDA StructureData.

    ``supercell_matrix`` is the [2, 2, 2]-style diagonal repetition
    (``pymatgen.make_supercell`` accepts it directly).
    """
    from aiida.orm import StructureData
    from pymatgen.core import Structure as PmgStructure

    pmg = PmgStructure(
        lattice=structure.cell,
        species=[site.kind_name for site in structure.sites],
        coords=[site.position for site in structure.sites],
        coords_are_cartesian=True,
    )
    pmg.make_supercell(list(supercell_matrix))
    return StructureData(pymatgen=pmg)


def _is_diagonal_triple(value) -> bool:
    """``[n, n, n]`` — the shorthand for a diagonal supercell."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(isinstance(v, (int, float)) for v in value)
        and value[0] == value[1] == value[2]
    )


def normalize_supercell_matrices(spec) -> List[list]:
    """Normalise a preset ``supercell_matrix`` / ``supercell_matrices`` value.

    Accepted forms::

        None                                  -> []
        [2, 2, 2]                             -> [[2, 2, 2]]        (one cell)
        [[2,0,0], [0,2,0], [0,0,2]]           -> [that 3x3 matrix]  (one cell)
        [[2,2,2], [3,3,3]]                    -> two diagonal cells
        [[[2,0,0],[0,2,0],[0,0,2]], [3,3,3]]  -> a 3x3 and a diagonal cell
        [[2,2,2], [3,3,3], [4,4,4]]           -> three diagonal cells
          (three ``[n, n, n]`` rows are read as a *list*; to pass a real
           3x3 matrix use ``supercell_matrices: [[[...]]]`` or write it with
           non-uniform rows)

    Returns a list of matrices, each either a 3-element diagonal shorthand or
    a full 3x3 nested list (both accepted by ``pymatgen.make_supercell``).
    """
    if spec is None:
        return []
    if isinstance(spec, (str, bytes)) or not isinstance(spec, (list, tuple)):
        raise TypeError(
            f"supercell matrix must be a list, got {type(spec).__name__}"
        )
    items = list(spec)
    if not items:
        return []

    # flat [a, b, c] — a single diagonal supercell
    if all(isinstance(v, (int, float)) for v in items):
        if len(items) != 3:
            raise ValueError(
                f"diagonal supercell must have 3 entries, got {items!r}"
            )
        return [items]

    if not all(isinstance(v, (list, tuple)) for v in items):
        raise TypeError(f"malformed supercell matrix {spec!r}")

    # [[a,b,c], [d,e,f], [g,h,i]]: a full 3x3 matrix OR three diagonal cells
    if len(items) == 3 and all(len(v) == 3 for v in items):
        if all(_is_diagonal_triple(v) for v in items):
            return [list(v) for v in items]
        return [[list(v) for v in items]]

    # list of matrices (each a 3x3 or a diagonal triple)
    out = []
    for item in items:
        item = list(item)
        if all(isinstance(v, (int, float)) for v in item):
            if len(item) != 3:
                raise ValueError(
                    f"diagonal supercell must have 3 entries, got {item!r}"
                )
            out.append(item)
        elif len(item) == 3 and all(len(row) == 3 for row in item):
            out.append([list(row) for row in item])
        else:
            raise ValueError(f"malformed supercell matrix entry {item!r}")
    return out


#: ABACUS ``INPUT`` keys a *single* supercell entry may override on top of
#: the shared SCF base preset (``parameters/<backend>/scf.yml``). The key
#: use case is the mixing history: a 249-atom vacancy converges with
#: ``mixing_ndim: 16`` while the 431-atom one needs 20-24 — see the defect
#: protocol header for the measured values.
PER_CELL_SCF_KEYS = (
    "scf_thr",
    "scf_nmax",
    "mixing_type",
    "mixing_beta",
    "mixing_ndim",
    "mixing_gg0",
    "mixing_restart",
    "mixing_dmr",
    # DFT+U convergence knob: ABACUS ramps U from 0 to the preset value in
    # steps of ``uramping`` eV instead of jumping to it. Needs per-cell use on
    # the large vacancy cells (the U=0-free cells are unaffected), and
    # ABACUS >= 3.6.1 (cluster runs v3.10.0).
    "uramping",
    "smearing_method",
    "smearing_sigma",
    "ks_solver",
    "nbands",
    "symmetry",
    "gamma_only",
    "nelec",
)


def normalize_single_matrix(value) -> list:
    """Normalise one supercell matrix: ``[2, 2, 2]`` or a full 3x3 list."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"supercell matrix must be a list, got {value!r}")
    items = list(value)
    if all(isinstance(v, (int, float)) for v in items):
        if len(items) != 3:
            raise ValueError(f"diagonal supercell must have 3 entries, got {items!r}")
        return items
    if len(items) == 3 and all(
        isinstance(row, (list, tuple)) and len(row) == 3 for row in items
    ):
        return [[float(v) if isinstance(v, float) else int(v) for v in row] for row in items]
    raise ValueError(f"malformed supercell matrix {value!r}")


def normalize_supercell_cells(spec) -> List[dict]:
    """Normalise a preset cell list into ``[{'matrix': …, …}, …]``.

    Every entry is either a bare matrix (``[2, 2, 2]`` or a 3x3 list) or a
    mapping with the matrix plus optional per-cell settings::

        - {matrix: [2, 2, 2], kpoints_mesh: [7, 7, 7]}
        - {matrix: [3, 3, 3], kpoints_mesh: [5, 5, 5], label: "3x3x3"}
        - {matrix: [4, 4, 4], kpoints_distance: 0.1}   # 1/A
        - [2, 2, 2]                                    # bare matrix
        - {matrix: null}                               # input cell as host

    Returns a list of dicts with the keys ``matrix`` (or ``None``),
    ``kpoints_mesh``, ``kpoints_distance`` and ``label``.
    """
    if spec is None:
        return []
    if isinstance(spec, (str, bytes)) or not isinstance(spec, (list, tuple)):
        raise TypeError(f"supercell cells must be a list, got {type(spec).__name__}")
    items = list(spec)
    if not items:
        return []

    # a bare matrix given directly ([2,2,2] / 3x3) → single cell
    if all(isinstance(v, (int, float)) for v in items):
        return [{"matrix": normalize_single_matrix(items)}]
    if len(items) == 3 and all(
        isinstance(v, (list, tuple)) and len(v) == 3 for v in items
    ) and not all(_is_diagonal_triple(v) for v in items):
        # rows with off-diagonal elements → one real 3x3 matrix
        return [{"matrix": normalize_single_matrix(items)}]

    out = []
    for item in items:
        if isinstance(item, dict):
            kwargs = dict(item)
            matrix = kwargs.pop("matrix", None)
            cell = {"matrix": normalize_single_matrix(matrix) if matrix is not None else None}
            mesh = kwargs.pop("kpoints_mesh", None)
            if mesh is not None:
                cell["kpoints_mesh"] = [int(v) for v in mesh]
            distance = kwargs.pop("kpoints_distance", None)
            if distance is not None:
                cell["kpoints_distance"] = float(distance)
            label = kwargs.pop("label", None)
            if label is not None:
                cell["label"] = str(label)
            # per-cell SCF overrides (ABACUS INPUT keys) — the larger
            # supercells need a longer mixing history to converge:
            #   - {matrix: [6, 6, 6], mixing_ndim: 24}
            scf = {k: kwargs.pop(k) for k in list(kwargs) if k in PER_CELL_SCF_KEYS}
            # Idempotency: the CLI adapter normalises the protocol once
            # already, so the WorkChain receives entries that carry the
            # collected overrides under the 'scf' key. Accept them as-is
            # (instead of failing with "unknown per-cell keys ['scf']").
            existing = kwargs.pop("scf", None)
            if existing is not None:
                if not isinstance(existing, dict):
                    raise TypeError(
                        f"per-cell 'scf' must be a mapping of ABACUS INPUT "
                        f"keys, got {existing!r}"
                    )
                unknown = sorted(set(existing) - set(PER_CELL_SCF_KEYS))
                if unknown:
                    raise ValueError(
                        f"unknown SCF override keys {unknown} in {item!r} "
                        f"(allowed: {list(PER_CELL_SCF_KEYS)})"
                    )
                scf = {**existing, **scf}
            if scf:
                cell["scf"] = scf
            if kwargs:
                raise ValueError(
                    f"unknown per-cell keys {sorted(kwargs)} in {item!r} "
                    "(allowed: matrix, kpoints_mesh, kpoints_distance, label, "
                    f"plus SCF overrides {list(PER_CELL_SCF_KEYS)})"
                )
            out.append(cell)
        else:
            out.append({"matrix": normalize_single_matrix(item)})
    return out


def supercell_label(matrix) -> str:
    """Short label for a supercell matrix: ``2x2x2`` (diagonal) or ``m3x3``."""
    import numpy as np

    arr = np.asarray(matrix, dtype=float)
    if arr.shape == (3,):
        if arr[0] == arr[1] == arr[2]:
            return f"{int(arr[0])}x{int(arr[1])}x{int(arr[2])}"
        return "diag" + "-".join(str(int(v)) for v in arr)
    if arr.shape == (3, 3):
        diag = np.diag(arr)
        off = arr - np.diag(diag)
        if np.allclose(off, 0):
            return f"{int(diag[0])}x{int(diag[1])}x{int(diag[2])}"
    return "m3x3"


def _to_pymatgen(structure):
    from pymatgen.core import Structure as PmgStructure

    return PmgStructure(
        lattice=structure.cell,
        species=[site.kind_name for site in structure.sites],
        coords=[site.position for site in structure.sites],
        coords_are_cartesian=True,
    )


def _to_aiida(pmg_structure):
    from aiida.orm import StructureData

    return StructureData(pymatgen=pmg_structure)


def create_vacancy(supercell, site_index: int):
    """Return ``supercell`` with the atom at ``site_index`` removed.

    ``site_index`` indexes the sites of the supercell (0-based). The
    cell is unchanged — only the atom is removed. Kinds are preserved
    explicitly (rather than round-tripped through pymatgen) so that
    same-element kinds such as ``U_dzp`` / ``U_sz`` survive.
    """
    from aiida import orm

    sites = list(supercell.sites)
    n_sites = len(sites)
    if not 0 <= site_index < n_sites:
        raise ValueError(
            f"vacancy site_index {site_index} out of range "
            f"(supercell has {n_sites} sites)"
        )
    removed = sites[site_index]
    vacancy = orm.StructureData(cell=supercell.cell)
    for index, site in enumerate(sites):
        if index == site_index:
            continue
        kind = supercell.get_kind(site.kind_name)
        vacancy.append_atom(
            symbols=kind.symbol,
            name=site.kind_name,
            position=site.position,
        )
    return vacancy, removed.kind_name


def create_interstitial(supercell, element: str, position_frac: List[float]):
    """Return ``supercell`` with an atom of ``element`` inserted.

    ``position_frac`` is the fractional coordinate of the interstitial
    site inside the supercell cell (e.g. ``[0.5, 0.5, 0.5]`` for a body
    centre). The user is responsible for choosing a sensible interstitial
    site (tetrahedral / octahedral / high-symmetry position).
    """
    pmg = _to_pymatgen(supercell)
    pmg.append(element, list(position_frac), coords_are_cartesian=False)
    return _to_aiida(pmg)


def formation_energy(
    defect_energy_ev: float,
    host_energy_ev: float,
    defect_natoms: int,
    host_natoms: int,
) -> Dict[str, Any]:
    """Compute the defect formation energy without chemical potentials.

    Uses the atom-count-scaled formula::

        E_f = E_defect − E_host × (N_defect / N_host)

    where the perfect-cell energy is scaled to the defect cell's atom
    count (each atom contributes the same average energy), so no chemical
    potential (μ) is needed. For a vacancy (N_defect = N_host − 1) this
    equals E_defect − E_host×(N−1)/N.

    Returns the formation energy plus the raw energy difference
    (E_defect − E_host, unscaled) as a reference.
    """
    scale = defect_natoms / host_natoms if host_natoms else 1.0
    e_f = defect_energy_ev - host_energy_ev * scale
    return {
        "formation_energy_ev": float(e_f),
        "formula": "E_defect − E_host × N_defect/N_host",
        "defect_energy_ev": float(defect_energy_ev),
        "host_energy_ev": float(host_energy_ev),
        "host_natoms": int(host_natoms),
        "defect_natoms": int(defect_natoms),
        "energy_difference_ev": float(defect_energy_ev - host_energy_ev),
    }


def analyse_defect_species(host, defect) -> Dict[str, Dict[str, int]]:
    """Return ``{"removed": {...}, "inserted": {...}}`` atom-count changes.

    Compares the host and defect structures element-wise; used to build
    the chemical-potential terms of the formation energy.
    """
    from collections import Counter

    host_counts = Counter(site.kind_name for site in host.sites)
    defect_counts = Counter(site.kind_name for site in defect.sites)

    removed: Dict[str, int] = {}
    inserted: Dict[str, int] = {}
    for species in set(host_counts) | set(defect_counts):
        diff = defect_counts.get(species, 0) - host_counts.get(species, 0)
        if diff < 0:
            removed[species] = -diff
        elif diff > 0:
            inserted[species] = diff
    return {"removed": removed, "inserted": inserted}


def count_atoms(structure) -> Dict[str, int]:
    """Element → atom-count map of a structure."""
    from collections import Counter

    return dict(Counter(site.kind_name for site in structure.sites))


def defect_center(host_structure, defect: Dict[str, Any]) -> np.ndarray:
    """Cartesian position of the defect site in the host supercell frame.

    For a vacancy the centre is the *removed* site (``site_index`` in the
    host supercell); for an interstitial it is the inserted fractional
    ``position`` converted with the host cell. Used to build selective
    relaxation flags (only atoms near the defect move).
    """
    d = dict(defect)
    cell = np.asarray(host_structure.cell, dtype=float)
    if str(d.get("type", "")).lower() == "vacancy":
        index = int(d["site_index"])
        sites = list(host_structure.sites)
        if index < 0 or index >= len(sites):
            raise ValueError(
                f"vacancy site_index {index} out of range for a host cell "
                f"with {len(sites)} sites"
            )
        return np.asarray(sites[index].position, dtype=float)
    # interstitial: fractional coordinate inside the supercell
    return np.asarray(d["position"], dtype=float) @ cell


def selective_dynamics_flags(structure, center, radius: float):
    """Per-atom ``[move_x, move_y, move_z]`` flags for selective relaxation.

    Atoms whose minimum-image distance to ``center`` is ``<= radius`` are
    free to move (``[True, True, True]``), all others are fixed
    (``[False, False, False]``). ``radius <= 0`` returns ``None`` (= relax
    every atom), which is what the backends expect when selective
    relaxation is disabled.
    """
    radius = float(radius)
    if radius <= 0.0:
        return None
    cell = np.asarray(structure.cell, dtype=float)
    inv_cell = np.linalg.inv(cell)
    center = np.asarray(center, dtype=float)
    flags = []
    for site in structure.sites:
        frac = (np.asarray(site.position, dtype=float) - center) @ inv_cell
        frac -= np.round(frac)  # minimum image
        distance = float(np.linalg.norm(frac @ cell))
        flags.append(
            [True, True, True] if distance <= radius else [False, False, False]
        )
    return flags


def apply_defect_operations(host_structure, operations: List[Dict[str, Any]]):
    """Apply a list of remove/insert operations to ``host_structure``.

    Every ``site_index`` in a ``remove`` operation refers to the original,
    unmodified ``host_structure`` (0-based); indices are validated for
    uniqueness and bounds before any atom is removed, so two removals in
    arbitrary order cannot shift each other. Inserted atoms take the
    ``kind_name`` of the host's first site so pseudopotential kinds are
    preserved. The cell is unchanged.

    Each item is ``{'op': 'remove', 'site_index': int}`` or
    ``{'op': 'insert', 'fractional': [x, y, z]}`` (fractional in the host
    cell, wrapped modulo 1).
    """
    from aiida import orm

    sites = list(host_structure.sites)
    n_sites = len(sites)
    if not sites:
        raise ValueError("host_structure has no sites")
    if not isinstance(operations, list) or not operations:
        raise ValueError("operations must be a non-empty list of dicts")

    remove_indices: List[int] = []
    insert_fracs: List[np.ndarray] = []
    for item in operations:
        if not isinstance(item, dict):
            raise ValueError(f"operation must be a dict, got {item!r}")
        op = item.get("op")
        if op == "remove":
            idx = item.get("site_index")
            if (
                isinstance(idx, bool)
                or not isinstance(idx, (int, np.integer))
                or not (0 <= int(idx) < n_sites)
            ):
                raise ValueError(
                    f"remove site_index {idx!r} out of range [0, {n_sites})"
                )
            remove_indices.append(int(idx))
        elif op == "insert":
            try:
                frac = np.asarray(item["fractional"], dtype=float)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"bad insert fractional {item!r}: {exc}") from exc
            if frac.shape != (3,) or not np.all(np.isfinite(frac)):
                raise ValueError(f"insert fractional must be 3 finite numbers: {item!r}")
            insert_fracs.append(frac % 1.0)
        else:
            raise ValueError(f"unknown operation op {op!r} in {item!r}")

    if len(set(remove_indices)) != len(remove_indices):
        raise ValueError(f"duplicate site_index in remove operations: {remove_indices}")

    remove_set = set(remove_indices)
    cell = np.asarray(host_structure.cell, dtype=float)
    ref_kind_name = sites[0].kind_name
    ref_symbol = host_structure.get_kind(ref_kind_name).symbol

    out = orm.StructureData(cell=host_structure.cell)
    for index, site in enumerate(sites):
        if index in remove_set:
            continue
        kind = host_structure.get_kind(site.kind_name)
        out.append_atom(
            symbols=kind.symbol,
            name=site.kind_name,
            position=tuple(float(v) for v in site.position),
        )
    for frac in insert_fracs:
        cart = frac @ cell
        out.append_atom(
            symbols=ref_symbol,
            name=ref_kind_name,
            position=tuple(float(v) for v in cart),
        )
    return out


def defect_centers_cartesian(host_structure, defect: Dict[str, Any]) -> List[np.ndarray]:
    """Cartesian positions of all defect centers in ``host_structure``.

    Legacy ``type: vacancy`` / ``type: interstitial`` dictionaries return a
    single-element list (same position as :func:`defect_center`). Dictionaries
    carrying ``operations`` return one Cartesian position per remove (removed
    site position) and per insert (inserted atom position).
    """
    d = dict(defect)
    if "operations" in d:
        ops = d["operations"] or []
        if not ops:
            raise ValueError("defect operations list is empty")
        cell = np.asarray(host_structure.cell, dtype=float)
        sites = list(host_structure.sites)
        centers = []
        for item in ops:
            op = item.get("op")
            if op == "remove":
                idx = int(item["site_index"])
                if not (0 <= idx < len(sites)):
                    raise ValueError(f"remove site_index {idx} out of range")
                centers.append(np.asarray(sites[idx].position, dtype=float))
            elif op == "insert":
                frac = np.asarray(item["fractional"], dtype=float) % 1.0
                centers.append(frac @ cell)
            else:
                raise ValueError(f"unknown operation op {op!r}")
        return centers
    return [np.asarray(defect_center(host_structure, d), dtype=float)]


def multi_selective_dynamics_flags(structure, centers, radius: float):
    """Per-atom flags: movable if within ``radius`` of ANY center (minimum image).

    Returns ``None`` (relax all) when ``radius <= 0`` or ``centers`` is empty,
    matching the convention of :func:`selective_dynamics_flags`.
    """
    radius = float(radius)
    center_list = [np.asarray(c, dtype=float) for c in (centers or [])]
    if radius <= 0.0 or not center_list:
        return None
    cell = np.asarray(structure.cell, dtype=float)
    inv_cell = np.linalg.inv(cell)
    flags = []
    for site in structure.sites:
        pos = np.asarray(site.position, dtype=float)
        movable = False
        for center in center_list:
            frac = (pos - center) @ inv_cell
            frac -= np.round(frac)
            if float(np.linalg.norm(frac @ cell)) <= radius:
                movable = True
                break
        flags.append([True, True, True] if movable else [False, False, False])
    return flags
