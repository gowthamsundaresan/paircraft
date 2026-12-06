from collections.abc import Callable

import numpy as np
import pytest

from paircraft.design.xu2021_local_recovery import (
    XuLocalBaseline,
    XuLocalRecoverySpecification,
    build_local_linear_model,
    certify_local_linear_model,
    local_gaussian_posterior,
    select_local_baselines,
    shared_reference_contrast_covariance,
)


def _ridge_report() -> dict[str, object]:
    candidates: list[dict[str, object]] = []
    for kf, kr, scale, rms, boundary in (
        (7.0, 9.0, 0.25, 0.004, False),
        (5.0, 5.0, 19.0, 0.009, False),
        (9.0, 9.0, 34.0, 0.010, False),
        (4.0, 4.0, 0.01, 0.001, True),
    ):
        candidates.append(
            {
                "log10_forward_rate_per_second": kf,
                "log10_back_recombination_rate_per_second": kr,
                "profiled_dimensionless_optical_scale": scale,
                "scaled_mapping_rms_residual": rms,
                "profiled_scale_on_domain_boundary": boundary,
            }
        )
    return {"coarse_candidates": candidates}


def _affine_yield(field: float, back: float, forward: float) -> float:
    return float(1.0 + field * (2e-3 * np.log10(forward) + 3e-3 * np.log10(back)))


def _curved_yield(field: float, back: float, forward: float) -> float:
    competition = np.log10(forward) - np.log10(back)
    return float(1.0 + 1e4 * field * competition**2)


def test_baseline_selection_excludes_boundary_candidates_and_is_deterministic() -> None:
    selected = select_local_baselines(_ridge_report())

    assert [(item.log10_kf_per_second, item.log10_kr_per_second) for item in selected] == [
        (7.0, 9.0),
        (5.0, 5.0),
        (9.0, 9.0),
    ]


def test_affine_evaluator_passes_disjoint_local_certificate() -> None:
    baseline = select_local_baselines(_ridge_report())[0]
    specification = XuLocalRecoverySpecification(local_error_limit=1e-8)
    model = build_local_linear_model(
        baseline,
        _affine_yield,
        evaluator_model_identity="test-affine-v1",
        specification=specification,
    )
    certificate = certify_local_linear_model(
        model,
        _affine_yield,
        evaluator_model_identity="test-affine-v1",
        specification=specification,
    )

    assert certificate["passed"] is True
    assert certificate["certificate_points_are_disjoint_from_finite_difference_points"] is True


def test_curved_evaluator_blocks_recovery_when_linearization_fails() -> None:
    baseline = XuLocalBaseline(7.0, 9.0, 1.0, 0.1)
    specification = XuLocalRecoverySpecification(local_error_limit=1e-10)
    model = build_local_linear_model(
        baseline,
        _curved_yield,
        evaluator_model_identity="test-curved-v1",
        specification=specification,
    )
    certificate = certify_local_linear_model(
        model,
        _curved_yield,
        evaluator_model_identity="test-curved-v1",
        specification=specification,
    )

    assert certificate["passed"] is False
    assert certificate["status"] == "refused_local_linearization_error"


def test_shared_reference_covariance_has_positive_off_diagonals() -> None:
    covariance = shared_reference_contrast_covariance(0.01, 5, (0.0, 0.1, -0.1))

    assert covariance.shape == (3, 3)
    assert covariance[0, 1] > 0.0
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)


def test_independent_constraints_reduce_only_the_targeted_posterior_variance() -> None:
    jacobian = np.asarray(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    covariance = np.eye(3)
    free = local_gaussian_posterior(jacobian, covariance, (1.0, 1.0, 1.0))
    scale = local_gaussian_posterior(jacobian, covariance, (1.0, 1.0, 1.0), scale_constraint_sd=0.1)
    forward = local_gaussian_posterior(
        jacobian, covariance, (1.0, 1.0, 1.0), direct_log10_kf_constraint_sd=0.1
    )

    assert scale[2, 2] < free[2, 2]
    assert scale[0, 0] == pytest.approx(free[0, 0])
    assert forward[0, 0] < free[0, 0]
    assert forward[2, 2] == pytest.approx(free[2, 2])


def test_zero_field_is_not_a_contrast_row_or_candidate_field() -> None:
    specification = XuLocalRecoverySpecification()

    assert 0.0 not in specification.candidate_fields_tesla
    assert (
        specification.field_counts_including_zero[-1]
        == len(specification.candidate_fields_tesla) + 1
    )


def test_local_model_rejects_mismatched_evaluator_and_non_spd_covariance() -> None:
    baseline = select_local_baselines(_ridge_report())[0]
    model = build_local_linear_model(
        baseline, _affine_yield, evaluator_model_identity="test-affine-v1"
    )

    with pytest.raises(ValueError, match="evaluator"):
        certify_local_linear_model(model, _curved_yield, evaluator_model_identity="test-curved-v1")
    with pytest.raises(ValueError, match="positive definite"):
        local_gaussian_posterior(
            np.eye(3),
            np.asarray(((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
            (1.0, 1.0, 1.0),
        )


def test_specification_rejects_nonfinite_withheld_field_and_noise() -> None:
    with pytest.raises(ValueError):
        XuLocalRecoverySpecification(withheld_field_tesla=float("nan"))
    with pytest.raises(ValueError):
        XuLocalRecoverySpecification(noise_fractions=(0.001, float("nan")))


@pytest.mark.parametrize(
    "builder",
    [
        lambda: XuLocalRecoverySpecification(rate_difference_step_decades=0.05),
        lambda: shared_reference_contrast_covariance(0.0, 1, (0.1,)),
        lambda: local_gaussian_posterior(np.ones((2, 2)), np.eye(2), (1.0, 1.0, 1.0)),
        lambda: select_local_baselines(_ridge_report(), count=4),
    ],
)
def test_invalid_local_design_inputs_fail_closed(builder: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        builder()
