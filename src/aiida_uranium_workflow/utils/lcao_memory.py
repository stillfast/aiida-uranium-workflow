"""LCAO dense-matrix memory estimate.

ABACUS keeps the LCAO matrices dense: the Hamiltonian ``H``, the overlap
``S`` and the density matrix ``DMK`` are each ``NLOCAL x NLOCAL`` real
arrays, and the wavefunction coefficients need ``NLOCAL x NBANDS``.  For a
basis with many orbitals per atom the ``NLOCAL^2`` term dominates, so a
supercell ladder that looks affordable on paper can silently exceed the
memory of a node and die with ``SIGKILL`` (or, for the largest cell,
``std::length_error`` inside ``std::vector``).

The estimate here is deliberately crude and conservative - it is a
submission-time sanity check, not a model of ABACUS' allocator: 3 dense
matrices (``H``, ``S``, ``DMK``), the wavefunction coefficients, and
``nbands_mul`` times the number of occupied bands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Number of Cartesian channels of each angular momentum shell.
CHANNELS_PER_SHELL = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9, "h": 11, "i": 13}

#: ABACUS stores the dense LCAO matrices as real doubles.
BYTES_PER_ELEMENT = 8

GB = 1e9
TB = 1e12

#: Dense matrices kept in memory during SCF: H, S and the density kernel.
DEFAULT_N_MATRICES = 3

#: ABACUS ``nbands_mul`` default.
DEFAULT_NBANDS_MUL = 1.2

#: Uranium 14-valence pseudopotential (6s2 6p6 5f3 6d1).
DEFAULT_VALENCE_ELECTRONS = 14


def orbitals_per_atom(electron_config: str) -> int:
    """Return the number of atomic orbitals encoded in a basis tag.

    The ABACUS orbital filename carries the shell content, e.g.
    ``U_gga_12au_125Ry_4s2p2d2f1g.orb`` -> ``"4s2p2d2f1g"``, and each shell
    ``nl`` contributes ``n`` radial functions of ``2l + 1`` channels:

    >>> orbitals_per_atom("4s2p2d2f1g")
    43
    >>> orbitals_per_atom("2s1p1d1f")
    17
    """
    matches = re.findall(r"(\d+)([spdfghi])", electron_config)
    if not matches:
        raise ValueError(
            f"cannot parse the electron configuration {electron_config!r}; "
            "expected something like '4s2p2d2f1g'"
        )
    return sum(int(count) * CHANNELS_PER_SHELL[shell] for count, shell in matches)


def format_bytes(value: float) -> str:
    """Format a byte count with a binary-friendly unit (``1.14 TB``)."""
    if value >= TB:
        return f"{value / TB:.2f} TB"
    if value >= GB:
        return f"{value / GB:.1f} GB"
    return f"{value / 1e6:.0f} MB"


@dataclass(frozen=True)
class LcaoMemoryEstimate:
    """Memory footprint of one LCAO SCF calculation."""

    natoms: int
    nlocal: int
    nbands: int
    n_matrices: int
    dense_bytes: int
    """Size of a single ``NLOCAL x NLOCAL`` matrix."""
    wavefunction_bytes: int
    """Size of the ``NLOCAL x NBANDS`` coefficient matrix."""
    total_bytes: int

    def summary(self) -> str:
        """Return a single line suitable for a work chain report."""
        return (
            f"N={self.natoms} NLOCAL={self.nlocal} NBANDS={self.nbands}: "
            f"{self.n_matrices} x {format_bytes(self.dense_bytes)} dense + "
            f"{format_bytes(self.wavefunction_bytes)} wavefunction = "
            f"{format_bytes(self.total_bytes)}"
        )

    def exceeds(self, memory_per_node_gb: float, max_fraction: float = 0.8) -> bool:
        """Return whether the estimate exceeds the usable memory of the node."""
        return self.total_bytes > memory_per_node_gb * GB * max_fraction


def estimate_lcao_memory(
    natoms: int,
    orbitals_per_atom_value: int,
    valence_electrons: int = DEFAULT_VALENCE_ELECTRONS,
    nbands_mul: float = DEFAULT_NBANDS_MUL,
    n_matrices: int = DEFAULT_N_MATRICES,
) -> LcaoMemoryEstimate:
    """Estimate the memory needed by an unpolarised, gamma-only LCAO SCF.

    ``NBANDS`` is derived from the electron count the way ABACUS does it:
    ``nbands_mul * natoms * valence_electrons / 2`` bands for a
    non-spin-polarised calculation, rounded down and then incremented.
    That reproduces every ``NBANDS`` ABACUS actually chose in this project,
    including the exact-integer case (4000 atoms x 14 e -> 33 601, not
    33 600): 5324 -> 44 722, 6912 -> 58 061, 8788 -> 73 820.
    """
    if natoms <= 0:
        raise ValueError("natoms must be positive")
    if orbitals_per_atom_value <= 0:
        raise ValueError("orbitals_per_atom_value must be positive")

    nlocal = natoms * orbitals_per_atom_value
    nbands = int(nbands_mul * natoms * valence_electrons / 2) + 1
    dense_bytes = nlocal * nlocal * BYTES_PER_ELEMENT
    wavefunction_bytes = nlocal * nbands * BYTES_PER_ELEMENT
    return LcaoMemoryEstimate(
        natoms=natoms,
        nlocal=nlocal,
        nbands=nbands,
        n_matrices=n_matrices,
        dense_bytes=dense_bytes,
        wavefunction_bytes=wavefunction_bytes,
        total_bytes=n_matrices * dense_bytes + wavefunction_bytes,
    )
