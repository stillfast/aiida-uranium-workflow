# aiida-uranium-workflow

AiiDA workflow orchestration for uranium (and other) DFT calculations across
**ABACUS / VASP / FLEUR**. One JSON input drives parameter sweeps, property
calculations and cross-code comparisons; one CLI produces reports, figures,
archives and copied remote folders.

```
input.json  ──►  aiida-uranium run     ──►  WorkChains in AiiDA
                     │
                     └──►  output.json  ──►  aiida-uranium report / plot / archive / copy
```

## Features

* **8 methods × 3 backends** — smear, convergence, magmom, banddos (ABACUS /
  FLEUR band WorkChains, and VASP via aiida-vasp's `vasp.v2.bands`), relax,
  elastic, EOS, phonopy (see the support matrix below).
* **JSON-driven orchestration** — `input.json` (workflow, per-backend presets,
  structure, profile, codes) → `output.json` (WorkChain UUID map). No Python
  scripting needed for routine runs.
* **Unified CLI** — `aiida-uranium {run, report, archive, copy, check,
  example, plot}`; `check` dry-runs an input.json and prints the resolved
  parameters that reach each WorkChain (SCF preset content, parsed
  protocol, scheduler options) — with `--out DIR` it additionally
  dry-runs each input builder against the live profile and writes one
  YAML per planned WorkChain with the exact inputs it would receive
  (post-adapter: resolved codes, pseudo families, k-points, final SCF
  parameters). `example` writes a
  reference input.json, and `plot` renders band / DOS / phonon figures
  (band_compare included) by spec `mode` — superseding the legacy
  `aiida-uranium-plot-banddos` / `aiida-uranium-plot-phonon` scripts.
* **Markdown reports** per method (`utils/report/`), **matplotlib figures**
  (`utils/plot/`), **AiiDA archive export** and **remote-folder copy**.
* **Band comparison** — pairwise η_v / max η / ω metrics (PRB 98, 085117,
  BFC) for cross-code band-structure agreement, with k-point weights,
  energy-window state pairing and optional occupied-only max η.
* **AiiDA-free pure functions** — comparison, elastic fitting and extraction
  layers are plain numpy/pymatgen code, unit-testable without a profile.

## Support matrix

| Method            | ABACUS | VASP | FLEUR |
|-------------------|:------:|:----:|:-----:|
| `smear`           |   ✓    |  ✓   |       |
| `convergence`     |   ✓    |  ✓   |       |
| `magmom`          |   ✓    |  ✓   |   ✓   |
| `banddos`         |   ✓    |  ✓   |   ✓   |
| `relax`           |   ✓*   |  ✓*  |   ✓*  |
| `elastic`         |   ✓    |  ✓   |   ✓   |
| `eos`             |   ✓    |      |   ✓   |
| `phonopy`         |   ✓    |  ✓†  |   ✓   |

\* `relax` has no custom WorkChain — it calls the plugin relax WorkChains
(`abacus.relax` / `vasp.relax` / `fleur.relax`) directly. The `vasp` block
keeps the ABACUS vocabulary (`relax_type` / `relax_method` /
`max_ionic_steps` / `force_cutoff` / `meta_convergence` /
`volume_convergence` / `max_meta_convergence_iterations`); the adapter
translates it into aiida-vasp's `RelaxOptions` (ISIF / IBRION / NSW /
EDIFFG), and a raw `relax_settings:` mapping is merged last as the escape
hatch.

† `vasp` `phonopy` is frozen-phonon like ABACUS / FLEUR: one **static force
run** per displaced supercell (`IBRION=-1` / `NSW=0` / `ISIF=2`, forces from
`misc['forces']` in eV/Å, tags from the `vasp.incar` block of
`parameters/phonopy.yml`) plus the `phonopy.phonopy` post-processing. Its
`input.json` needs **two** codes:

```json
"code": {"vasp": "vaspstd@yeesuan", "phonopy": "phonopy@cloud"}
```

## Quick start

### 1. Install

```bash
pip install -e .          # from the repo root (src layout)
verdi profile setup ...   # or reuse an existing profile
verdi code setup ...      # abacus / vasp / pw.x codes
```

> **Entry points**: after any change to `[project.entry-points."aiida.workflows"]`
> re-run `pip install -e .` and, if AiiDA cached the old list,
> `verdi devel refresh-entry-point-cache`.

### 2. Write an input JSON

```json
{
  "workflow": "magmom",
  "parameters": {
    "abacus": {"magmom": "test"},
    "vasp":   {"magmom": "test"},
    "fleur":  {"magmom": "test"}
  },
  "static": {"structure": "bcc-uranium", "metadata": "yeesuan"},
  "profile": "aiida_profile",
  "code": {
    "abacus": "abacus@yeesuan",
    "vasp":   "vaspstd@yeesuan",
    "fleur":  "fleur@yeesuan"
  }
}
```

Per-method JSON layouts live under `src/aiida_uranium_workflow/example/`;
real case files (banddos / relax_test / elastic_test / magmom_test / …) live
in the companion `aiida-uranium-scripts/` repository.

### 3. Run, report, plot

```bash
aiida-uranium run -i input.json --method magmom
aiida-uranium report -i output.json --method magmom     # Markdown report
aiida-uranium plot -i band.json / band_compare.json     # band / DOS / compare figures
```

## Architecture

```
aiida_uranium_workflow/
├── workflows/        custom WorkChains (wrap plugin WorkChains)
│   └── <method>/<backend>.py
├── input_builders/   SoftwareAdapter: parameters/*.yml  →  AiiDA inputs dict
│   └── <method>/<backend>.py          (_workchain_entry_point, _build_workchain_inputs)
├── schedulers/       WorkflowOrchestrator + register_workflow() registry
│   └── <method>.py                    (ADAPTERS / BACKENDS / PRESET_SUBKEYS)
├── parameters/       frozen fallback copy of the preset YAML (see below)
│   ├── <method>.yml                   top-level protocol blocks
│   └── <backend>/<category>.yml       scf.yml / test.yml / temporary.yml
├── utils/
│   ├── config.py     ConfigLoader (presets, no silent fallback)
│   ├── common.py     data-root resolution (parameters/ + static/)
│   ├── plot/         extract.py (backend-agnostic BandData/DosData),
│   │                 compare.py (η_v / max η / ω), plot.py, phonon.py
│   ├── report/       Markdown report generators per method
│   └── elastic.py    pymatgen-based deformation / fitting (stress & energy)
├── cli/              aiida-uranium {run,check,report,archive,copy} + plot CLIs
└── static/           frozen fallback copy of the site tables
```

Key conventions (see `AGENT.md` for the full spec):

* **Entry points** are `uranium.<method>.<backend>` — never bare
  `abacus.*` / `vasp.*` / `fleur.*` (those belong to the plugins).
* **Single source of truth for parameters** — presets are read from
  `parameters/`, missing presets raise instead of silently falling back.
* **Data root** — the preset tables (`parameters/`) and the site tables
  (`static/`: queues, wall-times, structures) are resolved as a pair:

  ```
  --data-dir DIR  →  $AIIDA_URANIUM_DATA  →  nearest ancestor of input.json
     that carries parameters/  →  the copy shipped in the package (frozen)
  ```

  Put your own `parameters/` + `static/` next to your `input.json`s (e.g. in
  a scripts repository) and they are picked up automatically; the packaged
  copy is the **reference / test fixture** (it also serves as the fallback
  for inputs that have no data root of their own) — edit the data root, not
  the package.
  `aiida-uranium check -i input.json` prints the root it used; a run that
  finds no data root at all falls back to the packaged copy and says so.
  (`utils.common.snapshot_drift()` can compare the two explicitly, but the
  run path does not warn about it — the packaged copy is expected to move
  on, and a deliberately forked tree differs from it by design.)
* **Adding a method** = one WorkChain (optional), one adapter per backend,
  one scheduler (self-registering), one report generator, one `MethodSpec`
  entry in `cli/_common.py`.

## Development

```bash
pip install -e '.[dev]'
pytest tests/            # 400+ tests, pure-function tests need no AiiDA profile
```

Install the local aiida-abacus wheel before development setup if it is
unavailable from your package index. The paired repro-scripts repository
lists tested plugin versions in `requirements-replay.txt`.

The packaged base example uses ABACUS `lcao` and VASP `sr` SCF presets.
Loader tests use temporary tables for legacy layouts. The PEXSI tests
check the packaged `lcao_1q_pexsi_chg` and `lcao_1q_pexsi_mu` presets.
To also compare the historical `lcao_1q_pexsi` and `lcao_1q_fdref` pair,
set `AIIDA_URANIUM_DATA` to a data root containing both presets and run
`pytest tests/test_pexsi_presets.py -rs`. The bundled data lacks the
original PEXSI preset, so this comparison skips by default.

See `AGENT.md` for repository conventions (naming, entry points, parameters,
testing, how to add a method) and `docs/` for the design notes.

## License

MIT

### Vacancy and supercell workflows

The entry points remain `uranium.defects.abacus` and `uranium.supercell.abacus`.
For single-basis vacancies put the host and final SCF parameters in `base`,
set `wf_parameters.mode` to `relax` and supply a nonempty `relax` Dict
with the ionic grid and parameter overrides. The plugin uses `base_final_scf`
after relaxation. Set the radius in Å in `relax_settings.selective_relax_radius`.
The final SCF force norm is a diagnostic. For ABACUS relax_new the ionic
criterion uses the largest absolute free Cartesian component at the final ionic step.

The supercell scan links generated structures to their transformation and
returns available results even for exit 300. Filter on each cell's status.
An explicit cell threshold wins over `scf_thr_per_atom * N`.
New summaries link the available ABACUS misc nodes directly. Existing archives
remain readable with their original links. Finish active scans before upgrading,
then restart the daemon before new submissions because the outline and
calcfunction inputs have changed. No entry point refresh is needed.

## Elastic and EOS reproducibility

The elastic calcfunction delegates to `utils.elastic.fit_elastic_data`.
Pass the archived `fit_data` dictionary to the same function for an offline
refit. The stress convention is compression-positive at input. FLEUR SCF
energies are converted from Hartree, while relaxation energies are already eV.

ABACUS uses a geometric volume grid and QE a linear lattice grid. Both
scale the cell and positions together, preserving fractional coordinates.
Check earlier multi-site scans for fixed Cartesian positions before reuse.
FLEUR continues to use the independent `fleur.eos` plugin.

## Phonons and electronic spectra

ABACUS, VASP and FLEUR share the finite-displacement sequence in
`workflows/phonopy/base.py`. Each backend supplies displaced-cell inputs
and forces in eV/Å. QE retains its native DFPT path. FLEUR band and DOS
runs use separate children and record their Fermi energies in eV.

Run the focused tests with the backend plugins installed.

```sh
python -m pytest -q tests/test_phonopy*.py tests/test_banddos*.py tests/workflows/phonopy
```

For numerical checks against archived forces, see `replay-spectra` in
the companion aiida-uranium-repro-scripts repository.

## SCF and structural relaxation

Direct SCF and relaxation adapters share k-point construction in
`input_builders/base_workchain.py`. ABACUS uses `kpoints_distance` and
VASP uses `kpoints_spacing`. A preset specifying only `kpoints_mesh`
keeps that mesh fixed as the cell changes. Explicit spacing takes precedence
when a preset supplies both. Plugin relaxation entry points are unchanged.

## Parameter scans

Convergence, smearing and initial magnetic moment scans share ordered
child collection in `workflows/scan.py`. ABACUS loops over cutoff first,
VASP over k-point spacing or mesh first. Spacing and explicit mesh inputs
are mutually exclusive on each child. Missing jobs return ERROR_CHILD
without shifting magnetic configuration labels. A failed energy parse
cannot supply an atom count for another point's entropy.

```sh
python -m pytest -q tests/workflows/{convergence,smear,magmom,test_scan.py}
```
