"""Tests for the elastic workflow's in-WorkChain recovery of failed cells.

``retry_failed`` re-submits just the strained cells that failed (their
inner SCF oscillates with ABACUS' default mixing), with the SCF overridden
by ``retry_parameters``; ``allow_missing`` then lets the tensor be fitted
from whatever points remain. These tests cover the retry bookkeeping, the
parameter merge, and the provenance of a partially salvaged fit.
"""

from __future__ import annotations

pytest_plugins = ["aiida.tools.pytest_fixtures"]

from types import SimpleNamespace

import pytest

from aiida import orm

from aiida_uranium_workflow.workflows.elastic import abacus as abacus_elastic
from aiida_uranium_workflow.workflows.elastic.abacus import (
    DEFAULT_RETRY_PARAMETERS,
    MIN_STRESS_POINTS,
    AbacusElasticWorkChain,
    _combine_elastic_result,
)


class _Ports(dict):
    """``in``-able namespace with attribute access, like AiiDA's inputs."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - attribute must be set
            raise AttributeError(item) from exc


def _fake_workchain(*, outcomes, attempts=None, retry_failed=True, max_retries=1):
    """Minimal WorkChain stand-in exposing only what the retry helpers touch.

    ``object.__new__`` bypasses plumpy's process initialisation, and the
    private ``_context`` / ``_parsed_inputs`` slots are what the public
    ``ctx`` / ``inputs`` properties read.
    """
    ctx = SimpleNamespace(
        deformed_structures=[None] * len(outcomes),
        attempts=attempts or {idx: 1 for idx in range(len(outcomes))},
        retried=[],
    )
    for idx, ok in enumerate(outcomes):
        setattr(ctx, f"scf_{idx}", SimpleNamespace(is_finished_ok=ok, pk=1000 + idx))
    workchain = object.__new__(AbacusElasticWorkChain)
    workchain._context = ctx
    workchain._parsed_inputs = _Ports(
        retry_failed=orm.Bool(retry_failed), max_retries=orm.Int(max_retries)
    )
    workchain.report = lambda *args, **kwargs: None
    return workchain


class TestRetryBookkeeping:
    def test_defaults(self, aiida_profile_clean):
        fake = _fake_workchain(outcomes=[True])
        fake.inputs.pop("retry_failed")
        fake.inputs.pop("max_retries")
        assert AbacusElasticWorkChain._retry_failed(fake) is True
        assert AbacusElasticWorkChain._max_retries(fake) == 1

    def test_no_failure_means_no_retry(self, aiida_profile_clean):
        fake = _fake_workchain(outcomes=[True, True, True])
        assert AbacusElasticWorkChain._pending_retries(fake) == []
        assert AbacusElasticWorkChain.retry_needed(fake) is False

    def test_failed_cells_are_pending(self, aiida_profile_clean):
        fake = _fake_workchain(outcomes=[True, False, True, False])
        assert AbacusElasticWorkChain._pending_retries(fake) == [1, 3]
        assert AbacusElasticWorkChain.retry_needed(fake) is True

    def test_budget_is_respected(self, aiida_profile_clean):
        # idx 1 already used its one retry (attempt 2 > max_retries 1)
        fake = _fake_workchain(
            outcomes=[True, False, False],
            attempts={0: 1, 1: 2, 2: 1},
        )
        assert AbacusElasticWorkChain._pending_retries(fake) == [2]
        fake.ctx.attempts[2] = 2
        assert AbacusElasticWorkChain._pending_retries(fake) == []
        assert AbacusElasticWorkChain.retry_needed(fake) is False

    def test_retry_failed_false_disables_loop(self, aiida_profile_clean):
        fake = _fake_workchain(outcomes=[False], retry_failed=False)
        assert AbacusElasticWorkChain._pending_retries(fake) == [0]
        assert AbacusElasticWorkChain.retry_needed(fake) is False

    def test_zero_retries_disables_loop(self, aiida_profile_clean):
        fake = _fake_workchain(outcomes=[False], max_retries=0)
        assert AbacusElasticWorkChain._pending_retries(fake) == []


class TestRetryParameters:
    def test_defaults_harden_the_scf(self):
        assert DEFAULT_RETRY_PARAMETERS["mixing_type"] == "broyden"
        assert DEFAULT_RETRY_PARAMETERS["mixing_beta"] == pytest.approx(0.2)
        assert DEFAULT_RETRY_PARAMETERS["mixing_gg0"] == pytest.approx(1.5)
        assert DEFAULT_RETRY_PARAMETERS["scf_nmax"] >= 100

    def test_overrides_merge_into_input_and_leave_base_untouched(
        self, aiida_profile_clean
    ):
        parameters = orm.Dict(
            dict={"input": {"ecutwfc": 125, "scf_thr": 1e-7, "calculation": "relax"}}
        )
        base = {
            "abacus": {"code": orm.Str("code"), "parameters": parameters},
            "pseudo_family": orm.Str("sg15"),
        }
        merged = AbacusElasticWorkChain._with_parameter_overrides(
            base, {"mixing_beta": 0.2, "scf_nmax": 150}
        )
        out = merged["abacus"]["parameters"].get_dict()["input"]
        assert out["mixing_beta"] == pytest.approx(0.2)
        assert out["scf_nmax"] == 150
        # original SCF settings survive the merge
        assert out["ecutwfc"] == 125
        assert out["calculation"] == "relax"
        assert merged["pseudo_family"] is base["pseudo_family"]
        # the caller's Dict is not mutated
        original = base["abacus"]["parameters"].get_dict()["input"]
        assert "mixing_beta" not in original


class TestPartialFitProvenance:
    def test_missing_and_retried_indices_are_recorded(self, aiida_profile_clean):
        """A cubic-like tensor from a strain set with two cells dropped."""
        import numpy as np

        c11, c12, c44 = 200.0, 100.0, 60.0
        tensor = np.zeros((6, 6))
        tensor[:3, :3] = c12
        tensor[0, 0] = tensor[1, 1] = tensor[2, 2] = c11
        tensor[3, 3] = tensor[4, 4] = tensor[5, 5] = c44
        voigt_to_matrix = {3: (1, 2), 4: (0, 2), 5: (0, 1)}

        strains, stresses = [], []

        def add(voigt):
            voigt = np.asarray(voigt, dtype=float)
            # ABACUS reports compression as positive → σ_abacus = −C·ε, and
            # the tensor is in GPa while the input stress is in kbar (×10).
            sigma = -(tensor @ voigt) * 10.0
            matrix = np.zeros((3, 3))
            for idx in range(3):
                matrix[idx, idx] = sigma[idx]
            for idx, (i, j) in voigt_to_matrix.items():
                matrix[i, j] = matrix[j, i] = sigma[idx]
            strains.append(voigt.tolist())
            stresses.append(matrix.tolist())

        # 3 normal + 3 shear signs: 12 points, then two more that go missing
        for axis in range(3):
            for amount in (-0.01, 0.005):
                voigt = [0.0] * 6
                voigt[axis] = amount
                add(voigt)
        for voigt_index in (3, 4, 5):
            for amount in (-0.01, 0.005):
                voigt = [0.0] * 6
                voigt[voigt_index] = amount
                add(voigt)
        # the two "lost" cells are computed but then treated as missing here
        add([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
        add([0.0, 0.0, 0.0, 0.01, 0.0, 0.0])
        assert len(strains) >= MIN_STRESS_POINTS

        n = len(strains)
        result = _combine_elastic_result(
            orm.Dict(
                dict={
                    # the fit only receives the surviving points
                    "strain_voigts": strains[: n - 2],
                    "stress_tensors": stresses[: n - 2],
                    "equilibrium_structure_source": "input",
                    "strain_indices": list(range(n - 2)),
                    "missing_indices": [n - 2, n - 1],
                    "retried_indices": [0, 1],
                }
            )
        ).get_dict()
        assert result["missing_indices"] == [n - 2, n - 1]
        assert result["retried_indices"] == [0, 1]
        assert len(result["strain_indices"]) == n - 2
        assert result["lattice_relaxed"] is False
        fitted = result["elastic_tensor_gpa"]
        assert fitted[0][0] == pytest.approx(c11, rel=0.02)
        assert fitted[0][1] == pytest.approx(c12, rel=0.05)
        assert fitted[3][3] == pytest.approx(c44, rel=0.02)
        assert result["elastic_tensor_gpa"][0][0] > 0
