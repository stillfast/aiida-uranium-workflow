"""FLEUR band + DOS WorkChain.

This WorkChain runs ``FleurBandDosWorkChain`` twice in parallel — once
with ``wf_parameters['mode'] = 'band'`` and once with
``mode = 'dos'`` — both reusing the same SCF inputs. It then exposes
the per-mode outputs plus a combined ``output_parameters`` carrying
both Fermi levels (eV).

Layout::

    inputs
    ├── scf               (Dict) — SCF namespace shared by both runs
    ├── band_inputs       (Dict) — band-mode ``wf_parameters`` overrides
    ├── dos_inputs        (Dict) — DOS-mode ``wf_parameters`` overrides
    ├── structure, codes, options ... (mirrors ``test_fleur_band.py``)
    outputs
    ├── band_structure    (BandsData) — band k-points + energies
    ├── dos               (XyData)   — DOS arrays
    └── output_parameters (Dict)    — {fermi_level_band, fermi_level_dos,
                                       bandgap_band, bandgap_dos, mode, …}

Usage example (mirrors ``test_fleur_band.py``'s ``submit_banddos``)::

    wc = submit(FleurBandAndDosWorkChain, structure=structure,
                fleur=load_code('fleur@yunhe'),
                inpgen=load_code('inpgen@yunhe'),
                scf=Dict(dict=scf_namespace),
                band_wf=Dict(dict={'kpath': 'seek',
                                   'kpoints_distance': 0.02,
                                   'proj': {...}}),
                dos_wf=Dict(dict={'kpath': 'auto',
                                  'kpoints_distance': 0.1,
                                  'energy_range': {...}}))

    Both children are submitted with ``use_primitive_cell=True`` (FLEUR
    runs SCF / band / DOS on the seekpath primitive cell, matching the
    ABACUS band WorkChain's convention, so the band k-points of the two
    codes correspond).
"""

from __future__ import annotations

from aiida import orm
from aiida.engine import calcfunction, WorkChain
from aiida.plugins import WorkflowFactory

HA_TO_EV = 27.211386245988  # FLEUR reports energies in Hartree.

# Underlying plugin workflow we run twice.
FleurBandDosWorkChain = WorkflowFactory("fleur.banddos")


class FleurBandAndDosWorkChain(WorkChain):
    """Run FLEUR band + DOS and surface both sets of outputs.

    Outline: submit_children → gather_results

    Exit codes
    ----------
    * 0   ``SUCCESS``          — both band and DOS calculations finished.
    * 300 ``ERROR_CHILD``      — one of the children failed.
    * 305 ``ERROR_PARSER``     — could not read the per-run output ports.
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)

        spec.input("structure", valid_type=orm.StructureData)
        spec.input("fleur", valid_type=orm.InstalledCode)
        spec.input("inpgen", valid_type=orm.InstalledCode, required=False)
        spec.input("options", valid_type=orm.Dict)
        spec.input("options_inpgen", valid_type=orm.Dict, required=False)
        spec.input_namespace("scf", help="SCF inputs shared by both branches.")
        spec.input("scf.structure", valid_type=orm.StructureData)
        for key in ("wf_parameters", "calc_parameters"):
            spec.input(f"scf.{key}", valid_type=orm.Dict)
        for key in ("fleur", "inpgen"):
            spec.input(f"scf.{key}", valid_type=orm.InstalledCode, required=False)
        for key in ("options", "options_inpgen"):
            spec.input(f"scf.{key}", valid_type=orm.Dict, required=False)
        for mode in ("band", "dos"):
            spec.input(
                f"{mode}_wf",
                valid_type=orm.Dict,
                help=f"FLEUR {mode} workflow parameters.",
            )
        spec.output("band_structure", valid_type=orm.BandsData)
        spec.output("dos", valid_type=orm.XyData)
        spec.output(
            "output_parameters",
            valid_type=orm.Dict,
            help="Branch summaries, Fermi levels (eV) and identifiers.",
        )
        spec.outline(cls.submit_children, cls.gather_results)

        spec.exit_code(0, "SUCCESS", "band + DOS completed successfully.")
        spec.exit_code(300, "ERROR_CHILD", "A child FleurBandDosWorkChain failed.")
        spec.exit_code(
            305,
            "ERROR_PARSER",
            "Failed to parse band / DOS outputs from the children.",
        )

    # ------------------------------------------------------------------
    # Outline steps
    # ------------------------------------------------------------------

    def _build_run_inputs(self, wf_parameters: dict, mode: str) -> dict:
        """Compose one ``FleurBandDosWorkChain`` inputs dict.

        ``wf_parameters`` already carries ``mode`` / ``kpath`` /
        ``proj`` / ``energy_range``; we only make sure ``mode`` matches
        the requested branch.

        Both children run with ``use_primitive_cell=True``: FLEUR then
        runs the SCF / band / DOS on the seekpath primitive cell — the
        same convention ABACUS's band WorkChain enforces — so the two
        codes' band k-points correspond. Requires aiida-fleur with the
        ``use_primitive_cell`` wf_parameter support.
        """
        wf = dict(wf_parameters)
        wf["mode"] = mode
        # ``kpath`` defaults mirror test_fleur_band.py
        wf.setdefault("kpath", "seek" if mode == "band" else "auto")
        # Run on the seekpath primitive cell so the FLEUR band k-points
        # match ABACUS (which always primitivises via seekpath).
        wf["use_primitive_cell"] = True
        # NOTE: do NOT switch the DOS to bzIntegration mode='tria' here —
        # FLEUR's tetrahedron method needs a *tria-bulk* k-point set
        # ("'tria' tetrahedron decomposition for bulk systems needs a
        # tria-bulk k-point set"), which the SCF 11x11x11 mesh is not.
        # The DOS therefore uses the same (gauss) smearing as the SCF /
        # band; smoothness is controlled via the ``sigma`` wf_parameter.
        # (To really use tria, regenerate the k-point set with
        # calc_parameters.kpt.tria=true so inpgen emits a tria-bulk mesh.)

        # Copy the SCF namespace into a plain dict so we can extend
        # it with ``fleur`` / ``inpgen`` / ``options_inpgen`` /
        # ``structure`` before forwarding to the child WorkChain.
        scf = dict(self.inputs.scf)
        scf["fleur"] = self.inputs.fleur
        if "inpgen" in self.inputs:
            scf["inpgen"] = self.inputs.inpgen
        if "options_inpgen" in self.inputs:
            scf["options_inpgen"] = self.inputs.options_inpgen
        # The SCF namespace must always carry the structure.
        scf["structure"] = self.inputs.structure

        return {
            "fleur": self.inputs.fleur,
            "wf_parameters": orm.Dict(wf),
            "options": self.inputs.options,
            "scf": scf,
            "metadata": {
                "label": f"fleur-banddos-{mode}",
                "description": f"FLEUR {mode} run (combined band+DOS wc)",
            },
        }

    def submit_children(self):
        """Submit the band and DOS ``FleurBandDosWorkChain`` instances."""
        for mode in ("band", "dos"):
            parameters = self.inputs[f"{mode}_wf"].get_dict()
            inputs = self._build_run_inputs(parameters, mode)
            try:
                child = self.submit(FleurBandDosWorkChain, **inputs)
            except Exception as exc:
                self.report(f"{mode} submission failed: {exc}")
                return self.exit_codes.ERROR_CHILD
            self.to_context(**{f"{mode}_run": child})

    def gather_results(self):
        """Forward band / DOS outputs and merge ``output_parameters``."""
        band_run = getattr(self.ctx, "band_run", None)
        dos_run = getattr(self.ctx, "dos_run", None)

        if band_run is None or dos_run is None:
            return self.exit_codes.ERROR_PARSER

        if not band_run.is_finished_ok or not dos_run.is_finished_ok:
            return self.exit_codes.ERROR_CHILD

        try:
            band_bands = band_run.outputs.output_banddos_wc_bands
            dos_dos = dos_run.outputs.output_banddos_wc_dos
            band_para = band_run.outputs.output_banddos_wc_para
            dos_para = dos_run.outputs.output_banddos_wc_para
        except AttributeError as exc:
            self.report(
                f"missing expected outputs from children: {exc}; "
                f"band outputs: {sorted(band_run.outputs.keys())}, "
                f"dos outputs: {sorted(dos_run.outputs.keys())}"
            )
            return self.exit_codes.ERROR_PARSER

        self.out("band_structure", band_bands)
        self.out("dos", dos_dos)

        self.out(
            "output_parameters",
            _combine_outputs(
                band_para_node=band_para,
                dos_para_node=dos_para,
                band_run_pk=band_run.pk,
                dos_run_pk=dos_run.pk,
                band_run_uuid=str(band_run.uuid),
                dos_run_uuid=str(dos_run.uuid),
            ),
        )
        return None  # SUCCESS


# ---------------------------------------------------------------------------
# calcfunction: merge the two ``output_banddos_wc_para`` dicts and convert
# Hartree → eV for the Fermi levels. Inputs are the two output Dict nodes
# plus plain provenance values — a calcfunction cannot accept WorkChainNode
# inputs (``TypeError: Cannot convert value of type WorkChainNode``).
# ---------------------------------------------------------------------------


@calcfunction
def _combine_outputs(
    band_para_node, dos_para_node, band_run_pk, dos_run_pk, band_run_uuid, dos_run_uuid
):
    """Return a Dict combining both runs' summary dicts + metadata.

    :param band_para_node: the ``output_banddos_wc_para`` Dict of the band run
    :param dos_para_node:  the ``output_banddos_wc_para`` Dict of the DOS run
    :param band_run_pk / dos_run_pk / band_run_uuid / dos_run_uuid:
        plain provenance identifiers of the two child WorkChains (they are
        passed as plain values because a calcfunction cannot take
        ``WorkChainNode`` inputs).
    """
    band_para = band_para_node.get_dict()
    dos_para_dict = dos_para_node.get_dict()

    def _fermi_ev(para: dict) -> float | None:
        """Pull the Fermi energy (Hartree) → eV; ``None`` if missing.

        Prefer the **SCF** Fermi energy: per fleur.md §4.3 the E_F from a
        band/DOS path run can be unreliable, the SCF value is the
        reference of choice.
        """
        for key in ("fermi_energy_scf", "fermi_energy_band"):
            if para.get(key) is None:
                continue
            units = str(para.get("fermi_energy_units", "Htr")).strip().lower()
            value = float(para[key])
            return value if units == "ev" else value * HA_TO_EV
        return None

    combined = {
        # Band-mode summary (Hartree fields stay as-is; convenience eV
        # versions are added below).
        "band": dict(band_para),
        "dos": dict(dos_para_dict),
        # Convenience fields: Fermi levels in eV (the script-friendly
        # unit used by the FLEUR UI and our plotting helpers).
        "fermi_level_band": _fermi_ev(band_para),
        "fermi_level_dos": _fermi_ev(dos_para_dict),
        "fermi_level_units": "eV",
        # Diff between band / DOS runs (bandgap_scf should be 0.0 for
        # both runs when re-using the same SCF density).
        "bandgap_band": band_para.get("bandgap_band"),
        "bandgap_dos": dos_para_dict.get("bandgap_band"),
        "diff_bandgap": (
            (band_para.get("bandgap_band") or 0.0)
            - (dos_para_dict.get("bandgap_band") or 0.0)
        ),
        # Provenance: pks / uuids of the two child workchains (passed
        # in as plain values, see the function docstring).
        "band_run_pk": band_run_pk,
        "band_run_uuid": band_run_uuid,
        "dos_run_pk": dos_run_pk,
        "dos_run_uuid": dos_run_uuid,
    }
    return orm.Dict(combined)
