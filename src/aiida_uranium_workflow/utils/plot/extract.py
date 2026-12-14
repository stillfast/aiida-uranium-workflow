"""Extract normalized band / DOS data from an AiiDA WorkChain pk.

This module is the *normalization* layer: regardless of which DFT
backend produced the data (ABACUS, FLEUR, …), the rest of the package
can rely on a single, backend-agnostic :class:`BandData` /
:class:`DosData` schema.

Adding a new backend means adding one extractor function and
registering it in :data:`EXTRACTORS`. The downstream plotting code in
:mod:`.plot` does not need to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Normalized data containers
# ---------------------------------------------------------------------------


@dataclass
class BandData:
    """Backend-agnostic band structure.

    Attributes
    ----------
    energies : np.ndarray, shape (nbands, nk)
        Band energies in eV.
    kpoints : np.ndarray, shape (nk, 3)
        k-point coordinates in reciprocal Å⁻¹.
    labels : list[str]
        High-symmetry labels for the seekpath (if any).
    label_numbers : list[int]
        Indices into ``kpoints`` that correspond to each label.
    fermi_energy : float
        Fermi energy in eV (used to shift the y-axis so E_F = 0).
    workchain_pk : Optional[int]
        The AiiDA pk of the source WorkChain (for plotting annotations).
    weights : Optional[np.ndarray], shape (nk,)
        k-point weights (degeneracy / path segment lengths) when the
        backend stores them — used by the band-comparison metrics to
        weight the (band, k) sum.
    """

    energies: np.ndarray
    kpoints: np.ndarray
    labels: List[str] = field(default_factory=list)
    label_numbers: List[int] = field(default_factory=list)
    fermi_energy: float = 0.0
    workchain_pk: Optional[int] = None
    weights: Optional[np.ndarray] = None


@dataclass
class DosData:
    """Backend-agnostic density-of-states.

    Attributes
    ----------
    energy : np.ndarray, shape (nenergy,)
        Energy axis in eV.
    total : np.ndarray, shape (nenergy,)
        Total DOS in 1/eV.
    spin : dict[str, np.ndarray]
        Spin-projected channels (e.g. ``{"dos_mx": …, "dos_my": …}``).
        Empty for the spin-summed total DOS.
    fermi_energy : float
        Fermi energy in eV.
    workchain_pk : Optional[int]
        The AiiDA pk of the source WorkChain (for plotting annotations).
    natoms : Optional[int]
        Number of atoms in the cell the DOS was computed in — the
        denominator of a per-atom (``eV⁻¹ atom⁻¹``) DOS. It is the
        seekpath *primitive* cell for the band WorkChains (α-U: the
        4-atom conventional cell is a 2-atom primitive cell), see
        :func:`_natoms_from_workchain`. ``None`` when it could not be
        determined.
    """

    energy: np.ndarray
    total: np.ndarray
    spin: Dict[str, np.ndarray] = field(default_factory=dict)
    fermi_energy: float = 0.0
    workchain_pk: Optional[int] = None
    natoms: Optional[int] = None


@dataclass
class PdosData:
    """Backend-agnostic projected density of states.

    Attributes
    ----------
    energy : np.ndarray, shape (nenergy,)
        Energy axis in eV (absolute scale; ``fermi_energy`` is given
        separately so the renderer can shift to E_F).
    orbitals : dict[str, np.ndarray]
        Orbital-projected DOS in 1/eV, grouped by angular momentum
        (``"s"`` / ``"p"`` / ``"d"`` / ``"f"``) and summed over all
        atoms and spin channels.
    total : np.ndarray, shape (nenergy,)
        Sum of all orbitals (= total DOS).
    fermi_energy : float
        Fermi energy in eV.
    workchain_pk : Optional[int]
        The AiiDA pk of the source WorkChain (for plotting annotations).
    natoms : Optional[int]
        Number of atoms in the cell the PDOS was computed in, i.e. the
        denominator of a per-atom (``eV⁻¹ atom⁻¹``) PDOS. See
        :func:`_natoms_from_workchain`; ``None`` when it could not be
        determined.
    """

    energy: np.ndarray
    orbitals: Dict[str, np.ndarray]
    total: np.ndarray
    fermi_energy: float = 0.0
    workchain_pk: Optional[int] = None
    natoms: Optional[int] = None


# ---------------------------------------------------------------------------
# Backend-specific extractors
# ---------------------------------------------------------------------------


def _ensure_profile_loaded():
    """Ensure an AiiDA profile is loaded.

    Calling ``load_profile()`` is idempotent, so this is safe to call
    once at the top of every extractor.
    """
    from aiida import load_profile
    load_profile()


def _resolve_pk(pk_or_uuid):
    """Load a node by pk (int) or UUID (str)."""
    from aiida.orm import load_node
    return load_node(pk_or_uuid)


def _read_fermi_eV(node, prefer=("fermi_energy_band", "fermi_energy_scf")):
    """Return the Fermi energy in eV, picking the first available key.

    The node may be a ``BandsData`` / ``XyData`` / ``WorkChain``. We
    look in (in order):

    1. ``base.attributes.get("fermi_level")`` — preferred (ABACUS).
    2. The output_parameters Dict's ``fermi_energy_band`` / ``..._scf``
       (FLEUR stores Hartree, so we convert).
    """
    attributes = getattr(getattr(node, "base", None), "attributes", None)
    raw = None
    if isinstance(attributes, dict):
        raw = attributes.get("fermi_level")
    elif attributes is not None:
        # ``AttributeManager.get`` raises AttributeError (older versions:
        # KeyError) for a missing key; the plain dict from ``.all`` returns
        # ``None`` instead.
        try:
            raw = attributes.get("fermi_level")
        except (AttributeError, KeyError):
            raw = dict(attributes.all).get("fermi_level")
    if raw is None:
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _read_optional_array(node, name: str):
    """Read a repository array, returning ``None`` when absent.

    Wraps :meth:`get_array` so extractors can carry optional extra
    arrays (e.g. k-point weights) without failing on backends that do
    not store them.
    """
    try:
        return np.asarray(node.get_array(name))
    except (KeyError, AttributeError, OSError):
        return None


def extract_abacus(wc) -> Dict[str, Any]:
    """Extract band + DOS from an ``AbacusBandWorkChain`` (pk=339125 family)."""
    bands = wc.outputs.band_structure
    try:
        dos = wc.outputs.dos
    except Exception:
        # ``dos`` is a ``required=False`` port of AbacusBandWorkChain —
        # band-only runs (run_dos=False) carry no DOS output; the band
        # data must still be plottable on its own.
        dos = None

    # Bands — ABACUS stores ``array|bands`` as (1, nk, nbands) in eV.
    energies = np.asarray(bands.get_array("bands"))
    kpoints = np.asarray(bands.get_array("kpoints"))
    if energies.ndim == 3 and energies.shape[0] == 1:
        energies = energies.squeeze(0).T  # (nbands, nk)
    elif energies.ndim == 2 and energies.shape[0] == len(kpoints):
        energies = energies.T

    band_data = BandData(
        energies=energies,
        kpoints=kpoints,
        labels=list(bands.base.attributes.get("labels") or []),
        label_numbers=list(bands.base.attributes.get("label_numbers") or []),
        fermi_energy=_read_fermi_eV(bands),
        workchain_pk=wc.pk,
        weights=_read_optional_array(bands, "weights"),
    )

    # DOS — pk=339399 style: array|energy / array|tdos (already in eV).
    if dos is None:
        dos_data = None
    else:
        energy = np.asarray(dos.get_array("energy"))
        tdos = np.asarray(dos.get_array("tdos"))
        dos_data = DosData(
            energy=energy,
            total=tdos,
            fermi_energy=_read_fermi_eV(dos) or band_data.fermi_energy,
            workchain_pk=wc.pk,
        )
    return {"band": band_data, "dos": dos_data}


def _kpath_labels_from_kpoints(kpoints, cell, symprec=1e-5):
    """Reconstruct seekpath path labels and map them onto ``kpoints``.

    aiida-fleur's banddos ``BandsData`` does not store the seekpath path
    labels, but its k-points ARE the seekpath explicit k-points of the
    (primitive) cell, so each special point appears verbatim in the
    k-point list. We re-run seekpath on the cell to get the ordered
    vertex sequence and match every vertex to its index in ``kpoints``.

    Returns ``(labels, label_numbers)``; both empty when the k-points do
    not match a seekpath path (e.g. other ``kpath`` modes), in which case
    the renderer falls back to plain integer ticks.
    """
    import warnings
    from ase import Atoms

    if cell is None:
        return [], []

    kpoints = np.asarray(kpoints)
    cell = np.asarray(cell)
    # One atom at the origin is enough for seekpath to identify the
    # (primitive) Bravais lattice and its special points.
    atoms = Atoms(cell=cell, scaled_positions=[[0.0, 0.0, 0.0]], numbers=[1], pbc=True)
    import contextlib
    import io
    import seekpath

    # seekpath's hpkot (via spglib's dict interface and typing_extensions'
    # ``deprecated`` decorator) emits a harmless DeprecationWarning
    # ("dict interface is deprecated"). It cannot be suppressed reliably
    # through the warnings filters — spglib re-registers its own filter at
    # import time — so swallow stderr for the duration of the call.
    err_buffer = io.StringIO()
    with contextlib.redirect_stderr(err_buffer):
        kpath = seekpath.get_path(
            (atoms.get_cell(), atoms.get_scaled_positions(), atoms.get_atomic_numbers()),
            with_time_reversal=True,
            symprec=symprec,
        )

    point_coords = kpath["point_coords"]
    vertices: list = []
    for start, end in kpath["path"]:
        if not vertices or vertices[-1][0] != start:
            vertices.append((start, np.asarray(point_coords[start], dtype=float)))
        vertices.append((end, np.asarray(point_coords[end], dtype=float)))

    labels: list[str] = []
    label_numbers: list[int] = []
    search_from = 0
    for label, coord in vertices:
        found = None
        for idx in range(search_from, len(kpoints)):
            if np.allclose(kpoints[idx], coord, atol=1e-6):
                found = idx
                break
        if found is None:
            return [], []  # not a seekpath path — leave ticks default
        labels.append(label)
        label_numbers.append(found)
        search_from = found + 1
    return labels, label_numbers


def _scf_fermi_offset_ev(para: dict) -> float:
    """Return ``(E_F_scf - E_F_run)`` in eV for one ``output_banddos_wc_para``.

    aiida-fleur stores the band / DOS energies already shifted by the
    band / DOS run's own Fermi energy (the masci-tools recipe applies
    ``- fermi_energy``). Per fleur.md §4.3 the E_F of a path run can be
    unreliable — re-referencing to the SCF E_F shifts the plotted data by
    this offset. Returns 0.0 when either value is missing.
    """
    from aiida_uranium_workflow.utils.plot._constants import HA_TO_EV

    scf = para.get("fermi_energy_scf")
    run = para.get("fermi_energy_band")
    if scf is None or run is None:
        return 0.0
    return (float(scf) - float(run)) * HA_TO_EV


def extract_fleur(wc) -> Dict[str, Any]:
    """Extract band + DOS from a ``FleurBandAndDosWorkChain`` (or wc)."""
    bands = wc.outputs.band_structure
    try:
        dos = wc.outputs.dos
    except Exception:
        # Band-only runs carry no DOS output; the band data must still
        # be plottable on its own.
        dos = None

    # FLEUR data produced by aiida-fleur's banddos WorkChain (via the
    # masci-tools FleurSimpleBands / FleurDOS recipes) is stored in
    # **eV already shifted so that E_F = 0**: the recipes apply
    # ``shift_by_attribute('fermi_energy', negative=True)`` followed by
    # ``multiply_scalar(HTR_TO_EV)`` to the Hartree eigenvalues, and
    # FLEUR's DOS energy grid is itself (E - E_F). Do NOT multiply by
    # HA_TO_EV again, and use fermi_energy = 0 so the renderer's
    # ``zero_to_efermi`` shift is a no-op.
    energies = np.asarray(bands.get_array("bands"))
    kpoints = np.asarray(bands.get_array("kpoints"))
    if energies.ndim == 3 and energies.shape[0] == 1:
        energies = energies.squeeze(0).T
    elif energies.ndim == 2 and energies.shape[0] == len(kpoints):
        energies = energies.T

    labels = list(bands.base.attributes.get("labels") or [])
    label_numbers = list(bands.base.attributes.get("label_numbers") or [])
    if not labels:
        # aiida-fleur does not store the seekpath path labels on the
        # BandsData; rebuild them from the k-point coordinates.
        labels, label_numbers = _kpath_labels_from_kpoints(
            kpoints, bands.base.attributes.get("cell")
        )

    out_para = wc.outputs.output_parameters.get_dict()
    band_offset = _scf_fermi_offset_ev(out_para.get("band", {}))
    dos_offset = _scf_fermi_offset_ev(out_para.get("dos", {}))

    band_data = BandData(
        energies=energies,
        kpoints=kpoints,
        labels=labels,
        label_numbers=label_numbers,
        # Stored energies are relative to the band run's E_F; offset
        # re-references them to the SCF E_F (fleur.md §4.3).
        fermi_energy=band_offset,
        workchain_pk=wc.pk,
        weights=_read_optional_array(bands, "weights"),
    )

    # FLEUR DOS — XyData: the x channel is stored as ``x_array`` and the
    # y channels as ``y_array_0..N`` with human-readable names in the
    # ``y_names`` attribute (e.g. ``Total_up`` for the spin-up total).
    # There is no ``dos_tot`` array.
    if dos is None:
        dos_data = None
    else:
        energy = np.asarray(dos.get_array("x_array"))
        y_names = list(dos.base.attributes.get("y_names") or [])
        tdos = None
        # Recipe-path SOC runs split the total DOS into spin channels
        # (Total_up + Total_down); a single "Total" channel only exists
        # for legacy fallback output. Sum the spin channels when both
        # are present.
        if "Total_up" in y_names and "Total_down" in y_names:
            idx_up = y_names.index("Total_up")
            idx_dn = y_names.index("Total_down")
            tdos = np.asarray(dos.get_array(f"y_array_{idx_up}")) + np.asarray(
                dos.get_array(f"y_array_{idx_dn}"))
        else:
            # Single spin channel (non-SOC recipe): only ``Total_up``
            # exists (no ``Total_down``); legacy fallback output uses
            # ``dos_tot``.
            for preferred in ("Total", "Total_up", "dos_tot", "dos_total"):
                if preferred in y_names:
                    idx = y_names.index(preferred)
                    tdos = np.asarray(dos.get_array(f"y_array_{idx}"))
                    break
        if tdos is None and y_names:
            # No recognizable total channel — fall back to the first one.
            tdos = np.asarray(dos.get_array("y_array_0"))
        if tdos is None:
            tdos = np.zeros_like(energy)

        spin: Dict[str, np.ndarray] = {}
        for name in ("dos_mx", "dos_my", "dos_mz"):
            try:
                spin[name] = np.asarray(dos.get_array(name))
            except Exception:
                continue

        dos_data = DosData(
            energy=energy,
            total=tdos,
            spin=spin,
            fermi_energy=dos_offset,  # re-reference to the SCF E_F (see above)
            workchain_pk=wc.pk,
        )
    return {"band": band_data, "dos": dos_data}


_L_LABELS = {0: "s", 1: "p", 2: "d", 3: "f"}


def extract_abacus_pdos(wc) -> PdosData:
    """Extract projected DOS from an ``AbacusBandWorkChain``.

    Reads ``outputs.dos_projected`` (XyData / ArrayData) which carries
    ``array|energy`` (eV), ``array|orbital_pdos`` with shape
    ``(norbitals, nenergy, nspin)`` and the ``orbital_metadata``
    attribute (one dict per orbital with an ``l`` key). Orbitals are
    summed across all atoms and both spin channels, grouped by angular
    momentum ``l`` (0=s, 1=p, 2=d, 3=f).

    The ``dos_projected`` output is only produced by the ABACUS band
    WorkChain when ``band_settings['run_proj_dos']`` is True.
    """
    pdos = wc.outputs.dos_projected
    energy = np.asarray(pdos.get_array("energy"))
    pdos_arr = np.asarray(pdos.get_array("orbital_pdos"))
    metadata = pdos.base.attributes.get("orbital_metadata") or []
    fermi_ev = float(pdos.base.attributes.get("fermi_level") or 0.0)

    orbitals: Dict[str, np.ndarray] = {}
    for idx, entry in enumerate(metadata):
        l_int = int(entry["l"])
        label = _L_LABELS.get(l_int, f"l{l_int}")
        if label not in orbitals:
            orbitals[label] = np.zeros(pdos_arr.shape[1])
        orbitals[label] += pdos_arr[idx].sum(axis=1)

    total = pdos_arr.sum(axis=(0, 2))
    return PdosData(
        energy=energy,
        orbitals=orbitals,
        total=total,
        fermi_energy=fermi_ev,
        workchain_pk=wc.pk,
    )


def extract_fleur_pdos(wc) -> PdosData:
    """Extract projected DOS from a ``FleurBandAndDosWorkChain``'s ``dos``.

    The FLEUR DOS run (``output/@dos=T``, see fleur.md §4.4) writes
    LOCAL.1/LOCAL.2 files whose columns are energy + projected DOS per
    MT sphere and angular momentum. aiida-fleur's FleurDOS recipe stores
    these in the ``dos`` XyData with ``y_names`` such as ``MT:1s_up`` /
    ``MT:1p_up`` / ``MT:1d_up`` / ``MT:1f_up`` / ``INT_up`` / ``Sym_up`` /
    ``Total_up`` (1/eV; the energy axis is already relative to E_F).

    The per-l channels of all atom types are summed into ``s`` / ``p`` /
    ``d`` / ``f`` curves (no extra FLEUR calculation is needed).
    """
    import re

    dos = wc.outputs.dos
    energy = np.asarray(dos.get_array("x_array"))
    y_names = list(dos.base.attributes.get("y_names") or [])

    def _y(name):
        return np.asarray(dos.get_array(f"y_array_{y_names.index(name)}"))

    orbitals: Dict[str, np.ndarray] = {}
    for l_ch, l_name in (("s", "s"), ("p", "p"), ("d", "d"), ("f", "f")):
        channels = [n for n in y_names if re.match(rf"^MT:\d+{l_ch}_", n)]
        if channels:
            orbitals[l_name] = sum(_y(n) for n in channels)

    total = None
    # Recipe-path SOC runs store the total DOS split into spin channels
    # (Total_up + Total_down); a single "Total" channel only exists for
    # legacy fallback output. Sum the spin channels when both are present.
    if "Total_up" in y_names and "Total_down" in y_names:
        total = _y("Total_up") + _y("Total_down")
    else:
        # Single spin channel (non-SOC recipe): only ``Total_up`` exists;
        # fall back to legacy names for old fallback output.
        for name in ("Total", "Total_up", "dos_total", "dos_tot"):
            if name in y_names:
                total = _y(name)
                break
    if total is None:
        total = sum(orbitals.values()) if orbitals else np.zeros_like(energy)

    return PdosData(
        energy=energy,
        orbitals=orbitals,
        total=total,
        fermi_energy=0.0,  # FLEUR DOS energy axis is already relative to E_F
        workchain_pk=wc.pk,
    )


#: DOSCAR channel name (parsevasp ``Doscar`` field) -> orbital summary key.
_DOSCAR_LM_TO_ORBITAL = {
    "s": "s",
    "p": "p",
    "py": "p", "px": "p", "pz": "p",
    "d": "d",
    "dxy": "d", "dyz": "d", "dz2": "d", "dxz": "d", "dx2-y2": "d", "x2-y2": "d",
    "f": "f",
    "fy(3x2-y2)": "f", "fxyz": "f", "fyz2": "f", "fz3": "f",
    "fxz2": "f", "fz(x2-y2)": "f", "fx(x2-3y2)": "f",
}


def _vasp_dos_retrieved(wc):
    """The ``retrieved`` folder of the DOS pass (``VaspWorkChain`` child)."""
    try:
        links = list(wc.base.links.get_outgoing().all())
    except AttributeError:
        return None
    for link in links:
        if link.link_label != "dos":
            continue
        try:
            children = list(link.node.base.links.get_outgoing().all())
        except AttributeError:
            continue
        for out in children:
            if out.link_label == "retrieved" and hasattr(out.node, "list_object_names"):
                return out.node
    return None


def _parse_doscar(retrieved):
    """Parse ``DOSCAR`` with parsevasp's ``Doscar`` (returns ``(total, pdos)``).

    parsevasp's DOSCAR reader supports every column layout VASP writes —
    including the 1+16 lm-decomposed block of f-electron POTCARs (U) — which
    is exactly what the vasprun ``<partial>`` reader does NOT handle.
    """
    if retrieved is None:
        return None
    try:
        names = retrieved.list_object_names()
    except (AttributeError, OSError):
        return None
    if "DOSCAR" not in names:
        return None

    from parsevasp.doscar import Doscar

    with retrieved.open("DOSCAR", "r") as handler:
        doscar = Doscar(file_handler=handler)
    return doscar.get_dos(), doscar.get_pdos()


def _doscar_total(dos_array):
    """``(energy, total)`` from a parsed DOSCAR total block (spin-summed)."""
    energy = np.asarray(dos_array["energy"], dtype=float)
    total = np.asarray(dos_array["total"], dtype=float)
    if total.ndim == 2:  # ISPIN=2: (nenergy, 2) -> spin sum
        total = total.sum(axis=1)
    return energy, total


def _doscar_orbitals(pdos_arrays):
    """Collapse per-atom lm-decomposed DOSCAR arrays into s / p / d / f."""
    arrays = list(pdos_arrays)
    if not arrays:
        return {}
    names = arrays[0].dtype.names or ()
    orbitals: Dict[str, np.ndarray] = {}
    for field in names:
        if field == "energy":
            continue
        orbital = _DOSCAR_LM_TO_ORBITAL.get(field)
        if orbital is None:
            continue
        summed = np.zeros_like(np.asarray(arrays[0][field], dtype=float), dtype=float)
        for array in arrays:
            values = np.asarray(array[field], dtype=float)
            if values.ndim == 2:  # per-energy spin channels -> spin sum
                values = values.sum(axis=-1)
            summed = summed + values
        orbitals[orbital] = orbitals.get(orbital, 0.0) + summed
    return orbitals


def _vasp_labels(bands) -> tuple[list, list]:
    """Recover the seekpath labels stored on a ``VaspBandsWorkChain`` band node.

    ``compose_labelled_bands`` copies the ``labels`` attribute off the input
    ``KpointsData`` (a list of ``(kpoint_index, label)`` pairs) but leaves
    ``label_numbers`` unset, so the pairs are unpacked here.
    """
    attrs = dict(bands.base.attributes.all)
    raw = list(attrs.get("labels") or [])
    labels: list = []
    numbers: list = []
    for entry in raw:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            index, name = entry
            numbers.append(int(index))
            labels.append(str(name))
        else:
            labels.append(str(entry))
    if not numbers:
        numbers = list(attrs.get("label_numbers") or [])
    return labels, numbers


def extract_vasp(wc) -> Dict[str, Any]:
    """Extract band + DOS from a ``VaspBandsWorkChain`` (aiida-vasp v2).

    ``vasp.v2.bands`` stores the band pass as an ``orm.BandsData`` whose
    k-points carry the seekpath labels and whose ``fermi_level`` attribute
    is the one VASP printed (already eV). The DOS pass is an ``orm.ArrayData``
    with ``energy`` / ``tdos`` (``(nspin, nenergy)`` for ISPIN=2, else
    ``(nenergy,)``) and — when ``run_proj_dos`` set ``LORBIT=11`` — ``pdos``
    (``(natoms, nenergy, 9)``, l-major: s / py pz px / dxy dyz dz2 dxz dx2-y2).
    """
    bands = wc.outputs.band_structure
    energies = np.asarray(bands.get_bands(), dtype=float)
    kpoints = np.asarray(bands.get_kpoints(), dtype=float)

    # aiida stores ``array|bands`` as (nk, nbands) — or (nspin, nk, nbands)
    # for ISPIN=2 / SOC, where the plot wants one curve per (band, k) and
    # therefore averages the exchange-split channels.
    if energies.ndim == 3:
        energies = energies.mean(axis=0)
    if energies.ndim == 2 and len(kpoints) and energies.shape[0] == len(kpoints):
        energies = energies.T  # (nk, nbands) -> (nbands, nk)

    labels, label_numbers = _vasp_labels(bands)
    band_data = BandData(
        energies=energies,
        kpoints=kpoints,
        labels=labels,
        label_numbers=label_numbers,
        fermi_energy=_read_fermi_eV(bands),
        workchain_pk=wc.pk,
        weights=_read_optional_array(bands, "weights"),
    )

    try:
        dos = wc.outputs.dos
    except Exception:
        # ``dos`` is a required=False output: band-only runs carry none, and
        # LORBIT=11 runs lose it because parsevasp cannot read the 17-column
        # vasprun <partial> block of f-electron POTCARs.
        dos = None

    if dos is None:
        dos_data = None
        parsed = _parse_doscar(_vasp_dos_retrieved(wc))
        if parsed is not None:
            energy, total = _doscar_total(parsed[0])
            dos_data = DosData(
                energy=energy,
                total=total,
                fermi_energy=band_data.fermi_energy,
                workchain_pk=wc.pk,
            )
    else:
        energy = np.asarray(dos.get_array("energy"))
        tdos = np.asarray(dos.get_array("tdos"))
        spin: Dict[str, np.ndarray] = {}
        if tdos.ndim == 2 and tdos.shape[0] == 2:
            # aiida-vasp stacks (spin-up, spin-down) — NOT a spin sum.
            total = tdos[0] + tdos[1]
            spin = {"dos_up": tdos[0], "dos_dn": tdos[1]}
        else:
            total = tdos
        dos_data = DosData(
            energy=energy,
            total=total,
            spin=spin,
            fermi_energy=_read_fermi_eV(dos) or band_data.fermi_energy,
            workchain_pk=wc.pk,
        )
    return {"band": band_data, "dos": dos_data}


def extract_vasp_pdos(wc) -> PdosData:
    """Extract projected DOS from a ``VaspBandsWorkChain``'s ``dos`` array.

    Only populated when the protocol block set ``run_proj_dos: true`` (the
    adapter then puts ``LORBIT=11`` on the DOS pass only). The stored
    ``pdos`` is ``(natoms, nenergy, 9)`` for collinear runs and
    ``(nspin, natoms, nenergy, 9)`` otherwise; the 9 columns are l-major
    (``s``, ``py pz px``, ``dxy dyz dz2 dxz dx2-y2``), so ``s`` / ``p`` /
    ``d`` are the only orbital channels available from VASP's vasprun.
    """
    parsed = _parse_doscar(_vasp_dos_retrieved(wc))
    if parsed is not None:
        # DOSCAR carries the per-atom lm-decomposed DOS (s / py px pz /
        # 5 x d / 7 x f for U) and parsevasp reads every layout, so this is
        # the primary source. A 1+9 spd block works just as well.
        energy, total = _doscar_total(parsed[0])
        orbitals = _doscar_orbitals(parsed[1])
        if not orbitals:
            raise ValueError(
                "VASP DOSCAR has no partial-DOS channels: the DOS pass ran "
                "without LORBIT=11. Set run_proj_dos: true in the preset's "
                "'vasp' block of parameters/banddos.yml."
            )
        return PdosData(
            energy=energy,
            orbitals=orbitals,
            total=total,
            fermi_energy=_read_fermi_eV(wc.outputs.band_structure),
            workchain_pk=wc.pk,
        )

    # Fallback: the `pdos` array aiida-vasp composes from vasprun.xml — only
    # available when parsevasp could read the <partial> block (spd POTCARs).
    try:
        dos = wc.outputs.dos
    except Exception:
        dos = None
    if dos is None:
        raise ValueError(
            "VASP pdos unavailable: no DOSCAR in the DOS pass' retrieved folder "
            "and no vasprun `dos` node. Set run_proj_dos: true (the adapter then "
            "adds LORBIT=11 and retrieves DOSCAR)."
        )
    try:
        pdos = np.asarray(dos.get_array("pdos"), dtype=float)
    except (KeyError, AttributeError):
        raise ValueError(
            "VASP pdos array not found: the DOS pass ran without LORBIT=11. "
            "Set run_proj_dos: true in the preset's 'vasp' block of "
            "parameters/banddos.yml so the adapter adds LORBIT=11."
        )
    energy = np.asarray(dos.get_array("energy"), dtype=float)

    if pdos.ndim == 4:  # (nspin, natoms, nenergy, 9) — sum the spin channels
        pdos = pdos.sum(axis=0)
    if pdos.ndim == 3:
        if pdos.shape[2] == len(energy):
            pdos = np.transpose(pdos, (0, 2, 1))  # (natoms, 9, nenergy)
        elif pdos.shape[1] != len(energy):
            raise ValueError(
                f"unexpected pdos shape {pdos.shape}: expected (natoms, nenergy, 9)"
            )

    # per-atom, per-lm DOS -> orbital summary (sum over atoms, keep energy)
    s_ch = pdos[:, :, 0].sum(axis=0)
    p_ch = pdos[:, :, 1:4].sum(axis=(0, 2))
    d_ch = pdos[:, :, 4:].sum(axis=(0, 2))
    orbitals = {"s": s_ch, "p": p_ch, "d": d_ch}
    return PdosData(
        energy=energy,
        orbitals=orbitals,
        total=s_ch + p_ch + d_ch,
        fermi_energy=_read_fermi_eV(dos) or _read_fermi_eV(wc.outputs.band_structure),
        workchain_pk=wc.pk,
    )


# PDOS dispatch — by WorkChain process class name.
PDOS_EXTRACTORS: Dict[str, Callable[..., PdosData]] = {
    "AbacusBandWorkChain": extract_abacus_pdos,
    "FleurBandAndDosWorkChain": extract_fleur_pdos,
    "VaspBandsWorkChain": extract_vasp_pdos,
}


def _natoms_from_workchain(wc) -> Optional[int]:
    """Number of atoms in the cell the band / DOS was computed in.

    The band WorkChains run on the seekpath **primitive** cell (ABACUS
    and VASP always primitivise; the FLEUR wrapper passes
    ``use_primitive_cell=True``), so the input structure is *not* the
    right denominator for a per-atom DOS: α-U's 4-atom conventional cell
    maps to a 2-atom primitive cell, and dividing by 4 would report half
    the true ``eV⁻¹ atom⁻¹`` value.

    Resolution order:

    1. ``outputs.primitive_structure`` — emitted by ``AbacusBandWorkChain``
       / ``VaspBandsWorkChain``;
    2. the VASP DOS ``pdos`` array, whose first axis *is* the atom axis;
    3. the WorkChain's input structure (``structure``, or ``scf.structure``
       for the FLEUR wrapper, whose children may all be primitive cells
       already).

    Returns ``None`` when none of these is available — the renderer then
    asks for an explicit ``figure.natoms`` instead of guessing.
    """
    # 1. the primitive cell the band / DOS run used
    try:
        return len(wc.outputs.primitive_structure.sites)
    except Exception:  # noqa: BLE001 — no such output (e.g. FLEUR)
        pass
    # 2. VASP DOS: per-atom PDOS, (natoms, nenergy, norbitals)
    try:
        pdos = np.asarray(wc.outputs.dos.get_array("pdos"))
        if pdos.ndim == 3 and pdos.shape[0] > 0:
            return int(pdos.shape[0])
    except Exception:  # noqa: BLE001 — XyData DOS / ABACUS layout
        pass
    # 3. the input structure (primitive already for the FLEUR wrapper)
    for path in ("structure", "scf.structure"):
        target = wc.inputs
        try:
            for key in path.split("."):
                target = getattr(target, key)
            return len(target.sites)
        except Exception:  # noqa: BLE001 — path absent
            continue
    return None


def extract_pdos(pk_or_uuid) -> PdosData:
    """Top-level entry point for projected-DOS extraction.

    Raises ``ValueError`` when no PDOS extractor is registered for
    ``workchain.process_class``, or when the WorkChain has no
    ``dos_projected`` output (i.e. it was run without
    ``band_settings['run_proj_dos']``).
    """
    _ensure_profile_loaded()
    wc = _resolve_pk(pk_or_uuid)
    class_name = wc.process_class.__name__
    extractor = PDOS_EXTRACTORS.get(class_name)
    if extractor is None:
        raise ValueError(
            f"No PDOS extractor registered for WorkChain {class_name!r} "
            f"(pk={wc.pk}). Supported: {sorted(PDOS_EXTRACTORS)}"
        )
    try:
        data = extractor(wc)
    except (AttributeError, KeyError) as exc:
        raise ValueError(_no_data_message(wc, class_name, exc)) from exc
    if data.natoms is None:
        data.natoms = _natoms_from_workchain(wc)
    return data


# Registry — dispatch by WorkChain process class name.
EXTRACTORS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "AbacusBandWorkChain":          extract_abacus,
    "FleurBandAndDosWorkChain":     extract_fleur,
    "VaspBandsWorkChain":           extract_vasp,
    # Future: "FleurBandDosWorkChain": extract_fleur_legacy,
}


def extract_band_dos(pk_or_uuid) -> Dict[str, Any]:
    """Top-level entry point.

    Returns
    -------
    dict
        ``{"band": BandData, "dos": DosData}`` (and any future keys
        like ``"pdos"`` the backend adds). Raises ``ValueError`` when
        no extractor is registered for ``workchain.process_class``.
    """
    _ensure_profile_loaded()
    wc = _resolve_pk(pk_or_uuid)
    class_name = wc.process_class.__name__
    extractor = EXTRACTORS.get(class_name)
    if extractor is None:
        raise ValueError(
            f"No band/dos extractor registered for WorkChain "
            f"{class_name!r} (pk={wc.pk}). "
            f"Supported: {sorted(EXTRACTORS)}"
        )
    try:
        bundle = extractor(wc)
    except (AttributeError, KeyError) as exc:
        # ``wc.outputs.<x>`` raises NotExistent (an AttributeError) when the
        # output link was never created — almost always because the
        # WorkChain itself excepted/failed. Say so instead of only naming the
        # missing link: the state and exit status are what the user needs.
        raise ValueError(_no_data_message(wc, class_name, exc)) from exc
    dos = bundle.get("dos")
    if dos is not None and getattr(dos, "natoms", None) is None:
        dos.natoms = _natoms_from_workchain(wc)
    return bundle


def _no_data_message(wc, class_name: str, exc: Exception) -> str:
    """Explain why a band/DOS extraction found no data."""
    state = wc.process_state.value if wc.process_state else "?"
    exit_status = wc.exit_status
    parts = [f"{class_name}<{wc.pk}> produced no band/DOS data"]
    if state != "finished" or (exit_status not in (None, 0)):
        parts.append(f"state={state} exit_status={exit_status}")
    traceback = dict(wc.base.attributes.all).get("exception")
    if traceback:
        last = [line for line in str(traceback).strip().splitlines() if line.strip()][-1]
        parts.append(f"exception: {last}")
    parts.append(f"output lookup failed: {exc}")
    return "; ".join(parts) + ". Re-submit the workflow (and check `verdi process report <pk>`)."


__all__ = [
    "BandData",
    "DosData",
    "PdosData",
    "EXTRACTORS",
    "PDOS_EXTRACTORS",
    "extract_band_dos",
    "extract_pdos",
    "extract_abacus",
    "extract_fleur",
    "extract_abacus_pdos",
    "extract_fleur_pdos",
    "extract_vasp",
    "extract_vasp_pdos",
    "_scf_fermi_offset_ev",
    "_natoms_from_workchain",
]