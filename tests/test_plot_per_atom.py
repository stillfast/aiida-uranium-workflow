"""Per-atom (``eV⁻¹ atom⁻¹``) DOS / PDOS normalisation.

The band WorkChains run on the seekpath **primitive** cell, so the atom
count a curve is divided by is *not* the input structure's: α-U's 4-atom
conventional cell maps to a 2-atom primitive cell. The tests pin

* the resolution order of :func:`_natoms_from_workchain`
  (primitive structure → VASP per-atom PDOS axis → input structure),
* the ``figure.per_atom`` / ``figure.natoms`` spec keys,
* the renderer: curves divided by the atom count and the y-label
  switching to ``DOS/PDOS (eV⁻¹ atom⁻¹)``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from aiida_uranium_workflow.utils.plot.extract import (
    DosData,
    PdosData,
    _natoms_from_workchain,
)


class _Sites:
    """Minimal ``StructureData`` stand-in: only ``len(sites)`` is used."""

    def __init__(self, natoms: int):
        self.sites = [None] * natoms


def _wc(*, outputs=None, primitive=None, structure=None, scf_structure=None, pdos=None):
    """Build a WorkChain stand-in with the attributes the helper probes."""
    out = SimpleNamespace()
    if primitive is not None:
        out.primitive_structure = _Sites(primitive)
    if pdos is not None:
        out.dos = SimpleNamespace(get_array=lambda name: pdos)
    inputs = SimpleNamespace()
    if structure is not None:
        inputs.structure = _Sites(structure)
    if scf_structure is not None:
        inputs.scf = SimpleNamespace(structure=_Sites(scf_structure))
    return SimpleNamespace(outputs=out, inputs=inputs)


class TestNatomsResolution:
    """``_natoms_from_workchain`` order: primitive → VASP pdos → input."""

    def test_primitive_structure_wins_over_input(self):
        """ABACUS / VASP: the 4-atom input ran on a 2-atom primitive cell."""
        wc = _wc(primitive=2, structure=4)
        assert _natoms_from_workchain(wc) == 2

    def test_vasp_pdos_axis_is_used_when_no_primitive_output(self):
        wc = _wc(structure=4, pdos=np.zeros((2, 10, 16)))
        assert _natoms_from_workchain(wc) == 2

    def test_input_structure_is_the_last_resort(self):
        """FLEUR wrapper: no primitive output, no per-atom DOS array."""
        wc = _wc(structure=4)
        assert _natoms_from_workchain(wc) == 4

    def test_scf_namespace_structure(self):
        """FLEUR banddos keeps its structure under ``inputs.scf``."""
        wc = _wc(scf_structure=6)
        assert _natoms_from_workchain(wc) == 6

    def test_unknown_returns_none(self):
        assert _natoms_from_workchain(_wc()) is None

    def test_dataclasses_default_to_none(self):
        energy = np.linspace(0, 1, 5)
        assert DosData(energy=energy, total=energy).natoms is None
        assert PdosData(energy=energy, orbitals={}, total=energy).natoms is None


class TestSpecParsing:
    """``figure.per_atom`` / ``figure.natoms`` are read from the JSON."""

    @staticmethod
    def _spec(tmp_path, figure):
        import json

        path = tmp_path / "dos.json"
        path.write_text(
            json.dumps(
                {
                    "mode": "dos",
                    "data": {"abacus": {"pks": ["1"], "labels": ["lcao"]}},
                    "figure": figure,
                }
            )
        )
        from aiida_uranium_workflow.cli.plot._loading import load_spec

        return load_spec(path)

    def test_default_is_per_atom(self, tmp_path):
        """A spec without the key is normalised per atom (the default)."""
        spec = self._spec(tmp_path, {})
        assert spec.figure.per_atom is True
        assert spec.figure.natoms is None

    def test_per_atom_can_be_disabled(self, tmp_path):
        spec = self._spec(tmp_path, {"per_atom": False})
        assert spec.figure.per_atom is False

    def test_per_atom_and_natoms(self, tmp_path):
        spec = self._spec(tmp_path, {"per_atom": True, "natoms": 2})
        assert spec.figure.per_atom is True
        assert spec.figure.natoms == 2


class TestRendering:
    """The renderer divides by the atom count and relabels the y-axis."""

    @staticmethod
    def _dos_spec(per_atom=True, natoms=None, ylabel=""):
        from aiida_uranium_workflow.cli.plot._loading import FigureSpec, PlotSpec

        return PlotSpec(
            mode="dos",
            figure=FigureSpec(
                per_atom=per_atom, natoms=natoms, ylabel=ylabel,
                zero_to_efermi=False,
            ),
        )

    def test_dos_per_atom(self):
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        total = np.full_like(energy, 6.0)
        data = DosData(energy=energy, total=total, natoms=2)
        fig, ax = plt.subplots()
        _render_dos(ax, [(data, "abacus", "lcao")], self._dos_spec())
        assert np.allclose(ax.lines[0].get_ydata(), 3.0)
        assert ax.get_ylabel() == "DOS (eV$^{-1}$ atom$^{-1}$)"
        plt.close(fig)

    def test_dos_without_per_atom_is_unchanged(self):
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0), natoms=2)
        fig, ax = plt.subplots()
        _render_dos(ax, [(data, "abacus", "lcao")], self._dos_spec(per_atom=False))
        assert np.allclose(ax.lines[0].get_ydata(), 6.0)
        assert ax.get_ylabel() == "DOS (1/eV)"
        plt.close(fig)

    def test_explicit_natoms_override(self):
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0), natoms=2)
        fig, ax = plt.subplots()
        _render_dos(ax, [(data, "fleur", "lapw")], self._dos_spec(natoms=6))
        assert np.allclose(ax.lines[0].get_ydata(), 1.0)
        plt.close(fig)

    def test_unknown_natoms_falls_back_to_cell_total(self, capsys):
        """per_atom is the default; an unknown atom count must not crash.

        The curves stay cell-total and the y-label says ``1/eV`` so the
        axis unit always matches the data; a warning names the node.
        """
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0))
        fig, ax = plt.subplots()
        _render_dos(ax, [(data, "abacus", "lcao")], self._dos_spec())
        assert np.allclose(ax.lines[0].get_ydata(), 6.0)
        assert ax.get_ylabel() == "DOS (1/eV)"
        assert "atom count is unknown" in capsys.readouterr().err
        plt.close(fig)

    def test_explicit_ylabel_wins(self):
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0), natoms=2)
        fig, ax = plt.subplots()
        _render_dos(
            ax, [(data, "abacus", "lcao")], self._dos_spec(ylabel="my DOS")
        )
        assert ax.get_ylabel() == "my DOS"
        plt.close(fig)

    def test_bare_dos_ylabel_gets_the_unit_in_per_atom_mode(self):
        """Old specs carry ``"ylabel": "DOS"``; per_atom must add the unit."""
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0), natoms=2)
        fig, ax = plt.subplots()
        _render_dos(ax, [(data, "abacus", "lcao")], self._dos_spec(ylabel="DOS"))
        assert ax.get_ylabel() == "DOS (eV$^{-1}$ atom$^{-1}$)"
        plt.close(fig)

    def test_bare_dos_ylabel_gets_the_cell_total_unit(self):
        """Without per_atom the bare label becomes ``DOS (1/eV)``."""
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._rendering import _render_dos

        energy = np.linspace(-2, 2, 11)
        data = DosData(energy=energy, total=np.full_like(energy, 6.0), natoms=2)
        fig, ax = plt.subplots()
        _render_dos(
            ax, [(data, "abacus", "lcao")],
            self._dos_spec(per_atom=False, ylabel="DOS"),
        )
        assert ax.get_ylabel() == "DOS (1/eV)"
        plt.close(fig)

    def test_pdos_per_atom(self):
        import matplotlib.pyplot as plt

        from aiida_uranium_workflow.cli.plot._loading import FigureSpec, PlotSpec
        from aiida_uranium_workflow.cli.plot._rendering import _render_pdos

        energy = np.linspace(-2, 2, 11)
        s = np.full_like(energy, 4.0)
        d = np.full_like(energy, 2.0)
        data = PdosData(
            energy=energy, orbitals={"s": s, "d": d}, total=s + d, natoms=2
        )
        spec = PlotSpec(mode="pdos", figure=FigureSpec(per_atom=True, zero_to_efermi=False))
        fig, ax = plt.subplots()
        _render_pdos(ax, [(data, "abacus", "lcao", [])], spec)
        # 2 orbital curves + 1 total, all divided by 2 atoms
        assert np.allclose(ax.lines[0].get_ydata(), 2.0)
        assert np.allclose(ax.lines[1].get_ydata(), 1.0)
        assert np.allclose(ax.lines[2].get_ydata(), 3.0)
        assert ax.get_ylabel() == "PDOS (eV$^{-1}$ atom$^{-1}$)"
        plt.close(fig)


class TestCliFlags:
    """The unified CLI exposes ``--per-atom`` / ``--no-per-atom`` / ``--natoms``."""

    def test_plot_parser_accepts_flags(self):
        from aiida_uranium_workflow.cli._common import build_unified_parser

        args = build_unified_parser().parse_args(
            ["plot", "-i", "dos.json", "--per-atom", "--natoms", "2"]
        )
        assert args.per_atom is True
        assert args.natoms == 2

    def test_plot_parser_defaults_keep_the_spec_value(self):
        """``None`` = do not override ``figure.per_atom`` (default: on)."""
        from aiida_uranium_workflow.cli._common import build_unified_parser

        args = build_unified_parser().parse_args(["plot", "-i", "dos.json"])
        assert args.per_atom is None
        assert args.natoms is None

    def test_no_per_atom_flag(self):
        from aiida_uranium_workflow.cli._common import build_unified_parser

        args = build_unified_parser().parse_args(
            ["plot", "-i", "dos.json", "--no-per-atom"]
        )
        assert args.per_atom is False
