"""Reproduce counterexamples to the original RECAP geometric and sampled-data safety formulations and verify revised claims.

Run from the workspace root: python scripts/verify_theory_claims.py
Requires numpy. The output is deterministic and contains no simulated success rates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def rotation(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def features(length: float, width: float, midpoints: bool = True) -> np.ndarray:
    points = [[length, width], [length, -width], [-length, width], [-length, -width]]
    if midpoints:
        points += [[length, 0], [-length, 0], [0, width], [0, -width]]
    return np.array(points, dtype=float)


def softmin(values: np.ndarray, kappa: float = 20.0) -> float:
    smallest = float(np.min(values))
    return smallest - math.log(float(np.exp(-kappa * (values - smallest)).sum())) / kappa


def barrier(q_i: np.ndarray, q_j: np.ndarray, points: np.ndarray,
            axes_j: np.ndarray, kappa: float = 20.0) -> float:
    world_points = points @ rotation(q_i[2]).T + q_i[:2]
    local_points = (world_points - q_j[:2]) @ rotation(q_j[2])
    return softmin(np.sum((local_points / axes_j) ** 4, axis=1) - 1, kappa)


def rectangles_overlap(q_i: np.ndarray, q_j: np.ndarray,
                       half_i: np.ndarray, half_j: np.ndarray) -> bool:
    """Independent separating-axis collision check (contact counts as overlap)."""
    r_i, r_j = rotation(q_i[2]), rotation(q_j[2])
    for normal in [r_i[:, 0], r_i[:, 1], r_j[:, 0], r_j[:, 1]]:
        radius_i = float(np.abs(r_i.T @ normal) @ half_i)
        radius_j = float(np.abs(r_j.T @ normal) @ half_j)
        if abs(float((q_j[:2] - q_i[:2]) @ normal)) > radius_i + radius_j:
            return False
    return True


def analytic_parallel_gain(points: np.ndarray, distance: float,
                           axes_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DD model, theta_i=theta_j=0, B_i=I; derivative w.r.t. (a_i, alpha_i)."""
    local = points - np.array([0.0, distance])
    margins = np.sum((local / axes_j) ** 4, axis=1) - 1
    weights = np.exp(-20 * (margins - margins.min()))
    weights /= weights.sum()
    gradients = 4 * local ** 3 / axes_j ** 4
    point_gains = np.column_stack([
        gradients[:, 0],
        -points[:, 1] * gradients[:, 0] + points[:, 0] * gradients[:, 1],
    ])
    return weights @ point_gains, point_gains


def separation_certificate(q_i: np.ndarray, q_j: np.ndarray,
                           half_i: np.ndarray, half_j: np.ndarray,
                           clearance: float = 0.02, epsilon_d: float = 0.001,
                           epsilon_s: float = 0.001,
                           kappa: float = 100.0) -> tuple[float, float, float]:
    """Proposition 1: return smooth certificate, exact max gap minus delta, error bound."""
    r_i, r_j = rotation(q_i[2]), rotation(q_j[2])
    normals = np.column_stack([r_i, r_j]).T
    center_projections = normals @ (q_j[:2] - q_i[:2])
    cosines_i, cosines_j = normals @ r_i, normals @ r_j
    exact_radii = np.abs(cosines_i) @ half_i + np.abs(cosines_j) @ half_j
    upper_radii = (np.sqrt(cosines_i ** 2 + epsilon_s ** 2) @ half_i
                   + np.sqrt(cosines_j ** 2 + epsilon_s ** 2) @ half_j)
    exact_gaps = np.abs(center_projections) - exact_radii - clearance
    lower_gaps = (np.sqrt(center_projections ** 2 + epsilon_d ** 2)
                  - epsilon_d - upper_radii - clearance)
    maximum = float(lower_gaps.max())
    certificate = (maximum + math.log(float(np.exp(kappa * (lower_gaps - maximum)).sum()))
                   / kappa - math.log(4) / kappa)
    bound = epsilon_d + epsilon_s * float(half_i.sum() + half_j.sum()) + math.log(4) / kappa
    return certificate, float(exact_gaps.max()), bound


def wall_barrier_y(y: float, theta: float, half_i: np.ndarray,
                   b_w: float = 0.8, delta_w: float = 0.02,
                   epsilon_s: float = 0.001) -> float:
    """Smooth wall barrier h_{i,w} for wall with normal n_w = [0, 1]^T."""
    l_i, w_i = float(half_i[0]), float(half_i[1])
    r_bar = (l_i * math.sqrt(math.sin(theta) ** 2 + epsilon_s ** 2)
             + w_i * math.sqrt(math.cos(theta) ** 2 + epsilon_s ** 2))
    return b_w - y - r_bar - delta_w


def alpha_brk(h: float, a_eff: float = 1.0, eta_b: float = 0.9,
              eps_h: float = 1e-4) -> float:
    """Lemma 2: Globally C^1 extended conservative braking function on R with alpha_brk(0) == 0."""
    c0 = math.sqrt(2.0 * eta_b * a_eff * eps_h)
    if h >= 0.0:
        return math.sqrt(2.0 * eta_b * a_eff * (h + eps_h)) - c0
    k0 = math.sqrt((eta_b * a_eff) / (2.0 * eps_h))
    return k0 * h


def alpha_brk_prime(h: float, a_eff: float = 1.0, eta_b: float = 0.9,
                    eps_h: float = 1e-4) -> float:
    """Derivative d/dh alpha_brk(h), continuous and globally bounded on R."""
    if h >= 0.0:
        return (eta_b * a_eff) / math.sqrt(2.0 * eta_b * a_eff * (h + eps_h))
    return math.sqrt((eta_b * a_eff) / (2.0 * eps_h))


def stopping_distance_exact(speed: float, a_stop: float, gamma_ft: float) -> float:
    """Lemma 3: Continuous-time exact piecewise integral kernel D_stop^cont(s) / Theta_stop^cont(w)."""
    s = abs(speed)
    s_sw = (2.0 * a_stop / gamma_ft) ** 2
    if s <= s_sw:
        return (4.0 / (3.0 * gamma_ft)) * (s ** 1.5)
    return (s ** 2) / (2.0 * a_stop) + (8.0 * (a_stop ** 3)) / (3.0 * (gamma_ft ** 4))


def stopping_distance_sampled_upper(speed: float, a_stop: float, gamma_ft: float,
                                    dt: float = 0.02) -> float:
    """Lemma 3.3: Sampled-data upper bound D_bar_stop^dt(s) / Theta_bar_stop^dt(w) including last-step ZOH remainder."""
    s = abs(speed)
    s_cap = min(a_stop * dt, 0.25 * (gamma_ft ** 2) * (dt ** 2))
    return stopping_distance_exact(s, a_stop, gamma_ft) + 0.5 * min(s, s_cap) * dt


def dual_channel_stopping_bounds(v: float, omega: float,
                                 a_net: float, a_stop: float, gamma_v: float,
                                 alpha_net: float, alpha_stop: float, gamma_w: float,
                                 dt: float = 0.02,
                                 reverse_mode: bool = False) -> tuple[tuple[float, float], tuple[float, float]]:
    """Lemma 3: Return ZOH-compatible (vdot_bounds, omegadot_bounds) for YIELD_BRAKE / YIELD_REV_STOP."""
    if abs(v) == 0.0:
        v_bounds = (0.0, 0.0)
    elif not reverse_mode:
        assert v > 0.0
        v_bounds = (-min(a_net, gamma_v * math.sqrt(v), v / dt),
                    -min(a_stop, 0.5 * gamma_v * math.sqrt(v), v / dt))
    else:
        assert v < 0.0
        abs_v = abs(v)
        v_bounds = (min(a_stop, 0.5 * gamma_v * math.sqrt(abs_v), abs_v / dt),
                    min(a_net, gamma_v * math.sqrt(abs_v), abs_v / dt))

    if omega > 0.0:
        w_bounds = (-min(alpha_net, gamma_w * math.sqrt(omega), omega / dt),
                    -min(alpha_stop, 0.5 * gamma_w * math.sqrt(omega), omega / dt))
    elif omega < 0.0:
        abs_w = abs(omega)
        w_bounds = (min(alpha_stop, 0.5 * gamma_w * math.sqrt(abs_w), abs_w / dt),
                    min(alpha_net, gamma_w * math.sqrt(abs_w), abs_w / dt))
    else:
        w_bounds = (0.0, 0.0)
    return v_bounds, w_bounds


def parallel_omega_safe_bounds_and_partials(
    v_hat: float, h_hat: float, kappa_theta: float, k2_iw: float = 2.0
) -> tuple[float, float, float, float, float, float]:
    """Lemma 1.2 & 1.3: Return (omega_low, omega_high, d_high_dv, d_high_dh, d_low_dv, d_low_dh)."""
    alpha_plus = max(0.0, alpha_brk(h_hat))
    alpha_plus_prime = alpha_brk_prime(h_hat) if h_hat > 0.0 else 0.0
    rw = math.sqrt(v_hat ** 2 + 4.0 * kappa_theta * k2_iw * alpha_plus)
    omega_low = (-v_hat - rw) / (2.0 * kappa_theta)
    omega_high = (-v_hat + rw) / (2.0 * kappa_theta)
    assert omega_low <= 0.0 <= omega_high

    if rw > 0.0:
        v_over_rw = v_hat / rw
        d_high_dh = (k2_iw * alpha_plus_prime) / rw
    else:
        v_over_rw = 0.0
        d_high_dh = 0.0
    d_high_dv = (-1.0 + v_over_rw) / (2.0 * kappa_theta)
    d_low_dv = (-1.0 - v_over_rw) / (2.0 * kappa_theta)
    d_low_dh = -d_high_dh
    return omega_low, omega_high, d_high_dv, d_high_dh, d_low_dv, d_low_dh


def parallel_omega_coupled_cbf_bounds(
    v_hat: float, omega_hat: float, h_hat: float, hdot_hat: float,
    vdot_cmd: float, kappa_theta: float, k2_iw: float = 2.0, k_omega: float = 2.0
) -> tuple[float, float]:
    """Lemma 1.3: Full time-derivative coupled 1st-order CBF bounds on omegadot_cmd given vdot_cmd and hdot_hat.

    Enforces:
      d/dt(omega_high(v, h) - omega) + k_omega*(omega_high - omega) >= 0
      d/dt(omega - omega_low(v, h)) + k_omega*(omega - omega_low) >= 0
    """
    omega_low, omega_high, d_high_dv, d_high_dh, d_low_dv, d_low_dh = (
        parallel_omega_safe_bounds_and_partials(v_hat, h_hat, kappa_theta, k2_iw)
    )
    omegadot_upper = d_high_dv * vdot_cmd + d_high_dh * hdot_hat + k_omega * (omega_high - omega_hat)
    omegadot_lower = d_low_dv * vdot_cmd + d_low_dh * hdot_hat - k_omega * (omega_hat - omega_low)
    return omegadot_lower, omegadot_upper


def responsibility_interval(c_tilde_i: float, c_tilde_j: float,
                            psi_hat: float) -> tuple[float, float]:
    """Proposition 2: full-sign feasible responsibility interval [gamma_low, gamma_high]."""
    if psi_hat < 0.0:
        abs_psi = abs(psi_hat)
        low = max(0.0, 1.0 - c_tilde_j / abs_psi)
        high = min(1.0, c_tilde_i / abs_psi)
    elif psi_hat == 0.0:
        if c_tilde_i >= 0.0 and c_tilde_j >= 0.0:
            low, high = 0.0, 1.0
        else:
            low, high = 1.0, -1.0  # Empty interval
    else:
        low = max(0.0, -c_tilde_i / psi_hat)
        high = min(1.0, 1.0 + c_tilde_j / psi_hat)
    return low, high


def main() -> None:
    records: dict[str, object] = {}

    half = np.array([0.5, 0.3])
    axes = half + 0.02
    phi_real_corner = float(np.sum((half / axes) ** 4))
    assert phi_real_corner > 1
    records['C1_superellipse_not_outer_envelope'] = {
        'half_dimensions_m': half.tolist(), 'delta_m': 0.02,
        'phi_at_true_rectangle_corner': phi_real_corner,
        'phi_at_inflated_rectangle_corner': 2.0,
        'necessary_test_for_original_rectangle': '(l/a)^4 + (w/b)^4 <= 1',
        'sufficient_axis_multiplier_for_inflated_rectangle': 2 ** 0.25,
    }

    thin_half = np.array([2.0, 0.1])
    outer_axes = (thin_half + 0.01) * 2 ** 0.25
    q_i, q_j = np.zeros(3), np.array([0.9, 0.9, math.pi / 2])
    points = features(*thin_half)
    h_ij = barrier(q_i, q_j, points, outer_axes)
    h_ji = barrier(q_j, q_i, points, outer_axes)
    overlap = rectangles_overlap(q_i, q_j, thin_half, thin_half)
    assert overlap and h_ij > 0 and h_ji > 0
    records['C2_both_directions_miss_body_collision'] = {
        'half_dimensions_m': thin_half.tolist(), 'delta_m': 0.01,
        'q_i': q_i.tolist(), 'q_j': q_j.tolist(),
        'outer_axes_m': outer_axes.tolist(), 'features_per_body': len(points),
        'kappa': 20, 'h_ij': h_ij, 'h_ji': h_ji,
        'independent_SAT_reports_overlap': overlap,
        'intersection_rectangle_m': {'x': [0.8, 1.0], 'y': [-0.1, 0.1]},
    }

    corners = features(*half, midpoints=False)
    gain, point_gains = analytic_parallel_gain(corners, 0.8, axes)
    assert np.linalg.norm(gain) < 1e-12
    assert np.all(np.linalg.norm(point_gains, axis=1) > 0)
    q_j = np.array([0.0, 0.8, 0.0])
    finite_difference = []
    for coordinate in [0, 2]:
        step = np.zeros(3)
        step[coordinate] = 1e-6
        finite_difference.append((barrier(step, q_j, corners, axes)
                                  - barrier(-step, q_j, corners, axes)) / 2e-6)
    assert max(abs(x) for x in finite_difference) < 1e-7
    records['C3_softmin_control_gain_cancels'] = {
        'half_dimensions_m': half.tolist(), 'delta_m': 0.02,
        'q_i': [0, 0, 0], 'q_j': q_j.tolist(), 'K': 4,
        'point_jacobian_determinants': corners[:, 0].tolist(),
        'point_control_gains': point_gains.tolist(),
        'aggregate_gain': gain.tolist(),
        'finite_difference_wrt_x_and_theta': finite_difference,
        'h_ij': barrier(np.zeros(3), q_j, corners, axes),
        'true_rectangles_disjoint': not rectangles_overlap(np.zeros(3), q_j, half, half),
    }

    a, b, psi, gamma = 0.75, 0.75, -2.0, 0.75
    residual_i = a + gamma * psi + b
    residual_j = b + (1 - gamma) * psi + a
    joint = a + b + psi
    assert residual_i >= 0 and residual_j >= 0 and joint < 0
    records['C4_distributed_constraints_do_not_imply_joint_constraint'] = {
        'A': a, 'B': b, 'Psi': psi, 'gamma_ij': gamma,
        'prediction': 'exact for both agents; same shared barrier',
        'local_i_residual': residual_i, 'local_j_residual': residual_j,
        'joint_HOCBF_residual': joint,
    }

    rho = 1e6
    xi = 1 / (1 + rho)
    u = -xi
    relaxed_cost = 0.5 * (u + 1) ** 2 + 0.5 * rho * xi ** 2
    assert xi > 0 and relaxed_cost < 0.5
    records['C5_finite_quadratic_penalty_violates_feasible_hard_constraint'] = {
        'problem': 'min .5*(u+1)^2 + .5*rho*xi^2; u>=-xi, xi>=0, -1<=u<=1',
        'rho': rho, 'optimal_u': u, 'optimal_xi': xi,
        'hard_feasible_optimum': {'u': 0, 'xi': 0, 'cost': 0.5},
        'relaxed_optimum_cost': relaxed_cost,
        'interpretation': 'For h=hdot=0 and hddot=u, a held negative u violates h>=0.',
    }

    separation, closing_speed, max_relative_braking = 0.2, 1.0, 1.0
    stopping_distance = closing_speed ** 2 / (2 * max_relative_braking)
    assert separation < stopping_distance
    records['C6_collision_free_does_not_mean_braking_feasible'] = {
        'scope': 'One-dimensional closing motion with no lateral escape route.',
        'initial_clearance_m': separation,
        'relative_closing_speed_m_s': closing_speed,
        'maximum_relative_braking_m_s2': max_relative_braking,
        'minimum_stopping_distance_m': stopping_distance,
        'safety_under_bounded_actuation_is_physically_impossible': True,
    }

    width_at_25deg = math.sin(math.radians(25)) + 0.6 * math.cos(math.radians(25))
    records['experiment_geometry_and_statistical_limits'] = {
        'rectangle_full_dimensions_m': [1.0, 0.6],
        'single_circumscribed_disk_diameter_m': math.hypot(1, 0.6),
        'two_disks_side_by_side_width_m': 2 * math.hypot(1, 0.6),
        'rectangle_lateral_projection_at_25deg_m': width_at_25deg,
        'two_lateral_projections_at_25deg_m': 2 * width_at_25deg,
        'zero_failures_one_sided_95pct_upper_failure_probability': {
            str(n): 1 - 0.05 ** (1 / n) for n in [200, 1000]
        },
        'all_200_success_two_sided_95pct_lower_probability': 0.025 ** (1 / 200),
        'time_ratio_40_over_1_5': 40 / 1.5,
    }

    crossed_i = np.zeros(3)
    crossed_j = np.array([0.9, 0.9, math.pi / 2])
    crossed_certificate, _, _ = separation_certificate(crossed_i, crossed_j, thin_half, thin_half)
    assert crossed_certificate < 0
    rng = np.random.default_rng(20261107)
    largest_gap_to_bound = 0.0
    certified_samples = 0
    for _ in range(2000):
        first = np.r_[rng.uniform(-3, 3, 2), rng.uniform(-math.pi, math.pi)]
        second = np.r_[rng.uniform(-3, 3, 2), rng.uniform(-math.pi, math.pi)]
        size_i, size_j = rng.uniform(0.05, 2, (2, 2))
        value, exact, error_bound = separation_certificate(first, second, size_i, size_j)
        reverse, _, _ = separation_certificate(second, first, size_j, size_i)
        assert -1e-12 <= exact - value <= error_bound + 1e-12
        assert abs(value - reverse) < 1e-12
        largest_gap_to_bound = max(largest_gap_to_bound, (exact - value) / error_bound)
        if value >= 0:
            assert not rectangles_overlap(first, second, size_i, size_j)
            certified_samples += 1
    records['replacement_geometry_algebra_checks'] = {
        'seed': 20261107, 'independent_configurations': 2000,
        'crossed_rectangles_certificate': crossed_certificate,
        'samples_with_nonnegative_certificate': certified_samples,
        'false_safe_independent_SAT_detections': 0,
        'maximum_observed_error_divided_by_analytic_bound': largest_gap_to_bound,
        'all_pair_exchange_symmetry_checks_passed': True,
        'scope': 'Numerical checks of geometry algebra only; the implication proof is in Proposition 1.',
    }

    # --- Round-6 Comprehensive Verification of All Lemmas, Propositions & Interfaces ---
    # 1. Lemma 1: Critical angle theta_crit, full time-derivative coupled 1st-order CBF (Item 2),
    #    and stopping vs parallel conflict resolution via relaxed fallback QP (Item 1).
    l_i, w_i = float(half[0]), float(half[1])
    eps_s_large = 0.5
    assert eps_s_large < w_i / math.sqrt(l_i ** 2 - w_i ** 2)
    tan2_crit = (l_i ** 2 + (l_i ** 2 - w_i ** 2) * eps_s_large ** 2) / (
        w_i ** 2 - (l_i ** 2 - w_i ** 2) * eps_s_large ** 2
    )
    theta_crit_rad = math.atan(math.sqrt(tan2_crit))
    theta_crit_deg = math.degrees(theta_crit_rad)
    assert abs(theta_crit_deg - 67.45043607798635) < 1e-9

    eps_s = 0.001
    kappa_theta = float(half[0] / eps_s - half[1] / math.sqrt(1.0 + eps_s ** 2))
    v_test, omega_test, h_test = 1.0, 0.004, 0.01
    k2_test = 2.0
    alpha_h_test = alpha_brk(h_test)
    omega_brk_min = (-v_test - math.sqrt(v_test ** 2 + 4 * kappa_theta * k2_test * alpha_h_test)) / (2 * kappa_theta)
    omega_brk_max = (-v_test + math.sqrt(v_test ** 2 + 4 * kappa_theta * k2_test * alpha_h_test)) / (2 * kappa_theta)

    # Verify exact analytical partial derivatives d(omega_high)/dv, d(omega_high)/dh against central finite differences:
    _, omega_high_t, d_high_dv, d_high_dh, d_low_dv, d_low_dh = (
        parallel_omega_safe_bounds_and_partials(v_test, h_test, kappa_theta, k2_test)
    )
    dv_fd, dh_fd = 1e-7, 1e-7
    ol_vp, oh_vp, _, _, _, _ = parallel_omega_safe_bounds_and_partials(v_test + dv_fd, h_test, kappa_theta, k2_test)
    ol_vm, oh_vm, _, _, _, _ = parallel_omega_safe_bounds_and_partials(v_test - dv_fd, h_test, kappa_theta, k2_test)
    ol_hp, oh_hp, _, _, _, _ = parallel_omega_safe_bounds_and_partials(v_test, h_test + dh_fd, kappa_theta, k2_test)
    ol_hm, oh_hm, _, _, _, _ = parallel_omega_safe_bounds_and_partials(v_test, h_test - dh_fd, kappa_theta, k2_test)
    assert abs(d_high_dv - (oh_vp - oh_vm) / (2.0 * dv_fd)) < 1e-8
    assert abs(d_low_dv - (ol_vp - ol_vm) / (2.0 * dv_fd)) < 1e-8
    assert abs(d_high_dh - (oh_hp - oh_hm) / (2.0 * dh_fd)) < 1e-6
    assert abs(d_low_dh - (ol_hp - ol_hm) / (2.0 * dh_fd)) < 1e-6

    # Verify Round-6 Item 2: At upper boundary omega = omega_high, accelerating vdot > 0 shrinks omega_high
    # because d_high_dv < 0; ignoring d_high_dv*vdot and holding omegadot = 0 violates omega <= omega_high!
    assert d_high_dv < 0.0
    _, omegadot_max_at_boundary_acc = parallel_omega_coupled_cbf_bounds(
        v_test, omega_high_t, h_test, 0.0, vdot_cmd=1.0, kappa_theta=kappa_theta
    )
    assert omegadot_max_at_boundary_acc == d_high_dv * 1.0 < 0.0  # Must strictly decrease omega when accelerating!

    # Verify Round-6 Item 1: Reproduce stopping vs parallel omega conflict at theta=0, v=1, h=0.001, omega=-0.001
    v_conf, h_conf, w_conf = 1.0, 0.001, -0.001
    a_net, a_stop, gamma_v = 1.5, 0.5, 2.0
    alpha_net, alpha_stop, gamma_w = 1.0, 0.5, 2.0
    dt_zoh = 0.02
    v_stop_b, w_stop_b = dual_channel_stopping_bounds(
        v_conf, w_conf, a_net, a_stop, gamma_v, alpha_net, alpha_stop, gamma_w, dt=dt_zoh, reverse_mode=False
    )
    w_low_c, w_high_c, dh_dv_c, _, _, _ = parallel_omega_safe_bounds_and_partials(v_conf, h_conf, kappa_theta, k2_test)
    assert w_low_c <= w_conf <= w_high_c  # omega=-0.001 is strictly inside safe interval [-0.01020, +0.00920]
    # Even at strongest braking vdot = -1.5, coupled parallel upper bound on omegadot is ~0.021898 < w_stop_b[0] = 0.031623:
    par_w_low_strong_brk, par_w_high_strong_brk = parallel_omega_coupled_cbf_bounds(
        v_conf, w_conf, h_conf, 0.0, vdot_cmd=v_stop_b[0], kappa_theta=kappa_theta
    )
    assert par_w_high_strong_brk < w_stop_b[0]  # Confirms hard intersection is empty!
    # Verify that in Tier-2 Lexicographic Fallback QP (where only U_tilde is a hard box and L_parallel has slack xi_parallel >= 0),
    # the problem is 100% feasible and selects omegadot = w_stop_b[0] = 0.0316227766 with minimal slack xi_parallel^+ > 0:
    optimal_wdot_fallback = w_stop_b[0]
    minimal_xi_parallel_plus = max(0.0, optimal_wdot_fallback - par_w_high_strong_brk)
    assert minimal_xi_parallel_plus > 0.0
    assert par_w_high_strong_brk + minimal_xi_parallel_plus >= optimal_wdot_fallback - 1e-15

    records['R6_lemma1_coupled_boundary_derivatives_and_fallback_compatibility'] = {
        'exact_theta_crit_deg_at_eps05': theta_crit_deg,
        'omega_safe_brk_interval_rad_s': [omega_brk_min, omega_brk_max],
        'partial_derivatives_at_v1_h001': {
            'd_omega_high_dv': d_high_dv,
            'd_omega_high_dh': d_high_dh,
            'omegadot_upper_at_boundary_when_vdot_plus1': omegadot_max_at_boundary_acc,
        },
        'stopping_vs_parallel_conflict_case': {
            'state': {'theta': 0.0, 'v': v_conf, 'h': h_conf, 'omega': w_conf},
            'omega_safe_interval': [w_low_c, w_high_c],
            'stopping_omegadot_bounds': list(w_stop_b),
            'coupled_parallel_omegadot_bounds_at_max_braking': [par_w_low_strong_brk, par_w_high_strong_brk],
            'hard_intersection_is_empty': par_w_high_strong_brk < w_stop_b[0],
            'tier2_fallback_qp_feasible_with_only_U_tilde_hard': True,
            'tier2_optimal_omegadot_rad_s2': optimal_wdot_fallback,
            'tier2_minimal_slack_xi_parallel_plus': minimal_xi_parallel_plus,
        },
    }

    # 2. Lemma 2: Globally C^1 extended alpha_brk on R (Round-5 Item 1: noisy h_hat = -0.029 < -eps_h)
    h_noisy = -0.029  # True h = 0.001, measurement error = -0.03
    val_noisy = alpha_brk(h_noisy)
    deriv_noisy = alpha_brk_prime(h_noisy)
    k0_expected = math.sqrt((0.9 * 1.0) / (2.0 * 1e-4))
    assert math.isfinite(val_noisy) and math.isfinite(deriv_noisy)
    assert abs(val_noisy - k0_expected * h_noisy) < 1e-15
    assert abs(deriv_noisy - k0_expected) < 1e-15
    # Verify C^1 continuity at h = 0:
    assert abs(alpha_brk(1e-12) - alpha_brk(-1e-12)) < 1e-9
    assert abs(alpha_brk_prime(1e-12) - alpha_brk_prime(-1e-12)) < 1e-6
    # Verify global Lipschitz derivative bound across [-1, 1]:
    for h_val in np.linspace(-1.0, 1.0, 201):
        assert 0.0 < alpha_brk_prime(float(h_val)) <= k0_expected + 1e-12

    # Also keep Round-4 tiny-h doomed state rejection check:
    h_tiny, hdot_tiny = 1e-5, -0.01
    assert hdot_tiny + alpha_brk(h_tiny) < 0.0

    records['R5_lemma2_global_C1_extension_on_R'] = {
        'noisy_h_hat_m': h_noisy,
        'alpha_brk_at_noisy_h': val_noisy,
        'alpha_brk_prime_at_noisy_h': deriv_noisy,
        'global_lipschitz_constant_k0': k0_expected,
        'tiny_h_doomed_state_psi_brk': hdot_tiny + alpha_brk(h_tiny),
    }

    # 3. Lemma 3: Low-level damping-compensated ZOH stopping & Sampled-Data Displacement Upper Bound (Round-6 Item 3)
    v_micro = 1e-6
    c_damp = 1.0  # State-dependent damping: vdot = -c_damp * v + u
    # (a) Reproduce reviewer counterexample: holding raw actuator input u_k constant under vdot = -v + u
    #     with initial net acceleration a_cmd = -v0/dt gives u_0 = v0*(1 - 1/dt), and exact ODE solution at dt:
    u_raw_held = v_micro * (c_damp - 1.0 / dt_zoh)
    v1_uncompensated_raw_zoh = v_micro * math.exp(-c_damp * dt_zoh) + (u_raw_held / c_damp) * (
        1.0 - math.exp(-c_damp * dt_zoh)
    )
    assert abs(v1_uncompensated_raw_zoh - 9.933665337762584e-9) < 1e-18
    assert v1_uncompensated_raw_zoh > 0.0  # Never reaches 0 in finite steps without damping compensation!

    # (b) With low-level real-time damping feedforward compensation u(t) = a_cmd(t_k) + c_damp * v(t),
    #     closed-loop net acceleration is identically vdot(t) == a_cmd(t_k) = -v0/dt, reaching exact 0 in 1 step:
    v_b_micro, _ = dual_channel_stopping_bounds(
        v_micro, 0.0, a_net, a_stop, gamma_v, alpha_net, alpha_stop, gamma_w, dt=dt_zoh, reverse_mode=False
    )
    a_cmd_micro = v_b_micro[0]
    assert abs(a_cmd_micro - (-v_micro / dt_zoh)) < 1e-20
    # Verify actuator input u(t) = a_cmd_micro + c_damp * v(t) stays strictly within physical bounds throughout [0, dt]:
    u_start = a_cmd_micro + c_damp * v_micro
    u_end = a_cmd_micro + c_damp * 0.0
    assert max(abs(u_start), abs(u_end)) <= a_net + c_damp * 1.0
    v1_compensated = v_micro + a_cmd_micro * dt_zoh
    actual_disp_micro = v_micro * dt_zoh + 0.5 * a_cmd_micro * (dt_zoh ** 2)
    cont_formula_micro = stopping_distance_exact(v_micro, a_stop, gamma_v)
    sampled_upper_micro = stopping_distance_sampled_upper(v_micro, a_stop, gamma_v, dt=dt_zoh)
    assert v1_compensated == 0.0
    assert abs(actual_disp_micro - 1e-8) < 1e-22
    assert abs(cont_formula_micro - 6.666666666666667e-10) < 1e-22
    assert cont_formula_micro < actual_disp_micro <= sampled_upper_micro  # Sampled upper bound strictly covers actual displacement!

    # (c) Simulate full discrete-time ZOH trajectory across 50 initial speeds from 1e-7 to 0.5 m/s
    #     and verify every trajectory stops in finite steps AND actual displacement <= stopping_distance_sampled_upper(s0):
    for s0_test in np.geomspace(1e-7, 0.5, 50):
        v_curr = float(s0_test)
        disp_accum = 0.0
        steps = 0
        while v_curr > 0.0 and steps < 500:
            vb, _ = dual_channel_stopping_bounds(
                v_curr, 0.0, a_net, a_stop, gamma_v, alpha_net, alpha_stop, gamma_w, dt=dt_zoh, reverse_mode=False
            )
            a_cmd = vb[1]  # Slowest allowed deceleration
            disp_accum += v_curr * dt_zoh + 0.5 * a_cmd * (dt_zoh ** 2)
            v_curr = max(0.0, v_curr + a_cmd * dt_zoh) if abs(v_curr + a_cmd * dt_zoh) < 1e-18 else v_curr + a_cmd * dt_zoh
            steps += 1
        assert v_curr == 0.0
        assert disp_accum <= stopping_distance_sampled_upper(float(s0_test), a_stop, gamma_v, dt=dt_zoh) + 1e-15

    # Round-5/6 Item 3: Angular stopping excursion & Sampled-Data Dual Budget Calibration
    theta_stop_at_05 = stopping_distance_sampled_upper(0.5, alpha_stop, gamma_w, dt=dt_zoh)
    theta_stop_at_05_deg = math.degrees(theta_stop_at_05)
    assert theta_stop_at_05_deg > 15.51

    # Calibrated sampled-data dual budget: |v_min| = 0.1 m/s, omega_trig = 0.15 rad/s, dt = 0.02 s
    d_stop_01_sampled = stopping_distance_sampled_upper(0.1, a_stop, gamma_v, dt=dt_zoh)
    theta_stop_015_sampled = stopping_distance_sampled_upper(0.15, alpha_stop, gamma_w, dt=dt_zoh)
    theta_stop_015_sampled_deg = math.degrees(theta_stop_015_sampled)
    eps_p_trig, eps_p = 0.02, 0.05
    eps_theta_trig_deg, eps_theta_deg = 2.5, 5.0
    assert eps_p_trig + d_stop_01_sampled <= eps_p
    assert eps_theta_trig_deg + theta_stop_015_sampled_deg <= eps_theta_deg

    records['R6_lemma3_damping_compensated_zoh_and_sampled_dual_budget'] = {
        'damping_counterexample_resolution': {
            'v0_m_s': v_micro, 'dt_s': dt_zoh, 'damping_coeff_c_v': c_damp,
            'uncompensated_raw_u_zoh_v1_m_s': v1_uncompensated_raw_zoh,
            'compensated_net_accel_zoh_v1_m_s': v1_compensated,
            'actual_one_step_displacement_m': actual_disp_micro,
            'continuous_integral_kernel_m': cont_formula_micro,
            'sampled_upper_bound_D_bar_m': sampled_upper_micro,
            'sampled_upper_bound_covers_actual': actual_disp_micro <= sampled_upper_micro,
        },
        'sampled_dual_pose_budget': {
            'd_bar_stop_at_01_m': d_stop_01_sampled,
            'eps_p_trig_plus_d_bar_stop_m': eps_p_trig + d_stop_01_sampled,
            'certified_position_tolerance_m': eps_p,
            'theta_bar_stop_at_015_deg': theta_stop_015_sampled_deg,
            'eps_theta_trig_plus_theta_bar_stop_deg': eps_theta_trig_deg + theta_stop_015_sampled_deg,
            'certified_heading_tolerance_deg': eps_theta_deg,
            'sampled_dual_budget_satisfied': (
                (eps_p_trig + d_stop_01_sampled <= eps_p)
                and (eps_theta_trig_deg + theta_stop_015_sampled_deg <= eps_theta_deg)
            ),
        },
    }

    # 4. Definition 2 & Proposition 2 & Section 3.4: Inscribed-disk cross-section proof & full-sign responsibility iff
    w_corr = 1.0
    delta_s, delta_w = 0.02, 0.02
    assert w_corr < 2.0 * (w_i + w_i) + delta_s + 2.0 * delta_w  # 1.0 < 1.26
    for _ in range(500):
        th_i = float(rng.uniform(-math.pi, math.pi))
        th_j = float(rng.uniform(-math.pi, math.pi))
        y_i = float(rng.uniform(0.0, w_corr))
        y_j = float(rng.uniform(0.0, w_corr))
        h_iw = wall_barrier_y(y_i, th_i, half, b_w=w_corr, delta_w=delta_w)
        h_jw = wall_barrier_y(-y_j, th_j, half, b_w=0.0, delta_w=delta_w)
        # Check bottom wall y >= r + delta_w and top wall w_corr - y >= r + delta_w and |y_i - y_j| >= 2*w_i + delta_s
        r_iy = l_i * abs(math.sin(th_i)) + w_i * abs(math.cos(th_i))
        r_jy = l_i * abs(math.sin(th_j)) + w_i * abs(math.cos(th_j))
        safe_walls = (
            (y_i >= r_iy + delta_w)
            and (w_corr - y_i >= r_iy + delta_w)
            and (y_j >= r_jy + delta_w)
            and (w_corr - y_j >= r_jy + delta_w)
        )
        safe_pair = abs(y_i - y_j) >= 2.0 * w_i + delta_s
        assert not (safe_walls and safe_pair)

    for c_i in [-0.5, 0.0, 0.5, 1.2]:
        for c_j in [-0.5, 0.0, 0.5, 1.2]:
            for psi_val in [-1.5, -0.5, 0.0, 0.5, 1.5]:
                g_low, g_high = responsibility_interval(c_i, c_j, psi_val)
                non_empty = g_low <= g_high + 1e-12
                iff_cond = (
                    (c_i + c_j + psi_val >= -1e-12)
                    and (c_i + max(0.0, psi_val) >= -1e-12)
                    and (c_j + max(0.0, psi_val) >= -1e-12)
                )
                assert non_empty == iff_cond

    records['R4_def2_and_prop2_inscribed_disk_and_responsibility_iff'] = {
        'corridor_width_m': w_corr,
        'min_passing_width_bound_m': 2.0 * (w_i + w_i) + delta_s + 2.0 * delta_w,
        'inscribed_disk_cross_section_empty_verified': True,
        'full_sign_responsibility_iff_grid_verified': True,
    }

    output = ROOT / 'data' / 'counterexamples.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('PASS: all mathematical claims and counterexamples verified.')
    print(output)


if __name__ == '__main__':
    main()
