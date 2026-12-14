"""Tests for ``utils/lcao_memory.py``.

The reference numbers are the ones ABACUS actually produced for the bcc
uranium supercell ladder, so the estimate can be checked against measured
values instead of being a pure unit test:

* 4000 atoms with ``U_gga_12au_125Ry_4s2p2d2f1g.orb`` (43 orbitals/atom)
  -> NLOCAL 172 000, NBANDS 33 601;
* 8788 atoms with the same basis -> NLOCAL 377 884, NBANDS 73 820;
* 6912 atoms with ``U_gga_12au_125Ry_2s1p1d1f.orb`` (17 orbitals/atom)
  -> NLOCAL 117 504, NBANDS 58 061.
"""

from __future__ import annotations

import pytest

from aiida_uranium_workflow.utils.lcao_memory import (
    estimate_lcao_memory,
    format_bytes,
    orbitals_per_atom,
)


class TestOrbitalsPerAtom:
    """The basis tag in the orbital filename is the only place the size is encoded."""

    def test_full_basis(self):
        # 4*1 (s) + 2*3 (p) + 2*5 (d) + 2*7 (f) + 1*9 (g)
        assert orbitals_per_atom("4s2p2d2f1g") == 43

    def test_reduced_basis(self):
        # 2*1 + 1*3 + 1*5 + 1*7
        assert orbitals_per_atom("2s1p1d1f") == 17

    def test_rejects_unparsable_tag(self):
        with pytest.raises(ValueError):
            orbitals_per_atom("U_gga_12au_125Ry")


class TestEstimate:
    """Compare the estimate with what ABACUS reported for real runs."""

    def test_four_thousand_atoms_full_basis(self):
        estimate = estimate_lcao_memory(4000, orbitals_per_atom("4s2p2d2f1g"))

        assert estimate.nlocal == 172_000
        assert estimate.nbands == 33_601
        # H, S and DMK are 172000**2 doubles each (~237 GB), the
        # wavefunction coefficients add ~46 GB.
        assert estimate.dense_bytes == pytest.approx(2.366720e11)
        assert estimate.total_bytes == pytest.approx(7.56250976e11)

    def test_eight_thousand_atoms_full_basis(self):
        estimate = estimate_lcao_memory(8788, orbitals_per_atom("4s2p2d2f1g"))

        assert estimate.nlocal == 377_884
        assert estimate.nbands == 73_820
        assert format_bytes(estimate.dense_bytes) == "1.14 TB"
        assert format_bytes(estimate.total_bytes) == "3.65 TB"

    def test_reduced_basis_at_6912_atoms(self):
        """Same atom count, 17 orbitals instead of 43: an order of magnitude less memory."""
        estimate = estimate_lcao_memory(6912, orbitals_per_atom("2s1p1d1f"))

        assert estimate.nlocal == 6912 * 17
        assert estimate.nbands == 58_061
        assert estimate.total_bytes < 5e11

    def test_rejects_non_positive_input(self):
        with pytest.raises(ValueError):
            estimate_lcao_memory(0, 43)
        with pytest.raises(ValueError):
            estimate_lcao_memory(100, 0)


class TestExceeds:
    """The preflight decision that keeps a doomed job off the cluster."""

    def test_large_cell_does_not_fit_one_node(self):
        estimate = estimate_lcao_memory(8788, 43)

        assert estimate.exceeds(memory_per_node_gb=1500)
        assert estimate.exceeds(memory_per_node_gb=4000, max_fraction=0.95) is False

    def test_reduced_basis_fits(self):
        estimate = estimate_lcao_memory(2048, 17)

        assert estimate.total_bytes < 4e10
        assert not estimate.exceeds(memory_per_node_gb=1500)

    def test_summary_is_single_line(self):
        summary = estimate_lcao_memory(4000, 43).summary()

        assert "\n" not in summary
        assert "NLOCAL=172000" in summary
        assert "NBANDS=33601" in summary


class TestFormatBytes:
    """Human-readable sizes for the work chain report."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1.14e12, "1.14 TB"),
            (2.36672e11, "236.7 GB"),
            (4.6e10, "46.0 GB"),
            (9.0e8, "900 MB"),
        ],
    )
    def test_units(self, value, expected):
        assert format_bytes(value) == expected
