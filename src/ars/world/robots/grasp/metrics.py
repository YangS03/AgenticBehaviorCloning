"""Analytic grasp quality metrics: Ferrari-Canny epsilon & gravity wrench margin.

Clean-room implementation using standard contact wrench-space geometry (Ferrari & Canny 1992):
- Friction cone linearization (m-sided Coulomb pyramid per contact point)
- 6D Grasp Wrench Space (GWS) normalized by characteristic object radius
- Ferrari-Canny Q1 / epsilon metric (radius of largest origin-centered 6D ball in conv(W))
- Exact gravity wrench margin LP under per-finger normal force caps
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError


GRAVITY_M_S2 = 9.81


@dataclass(frozen=True)
class GraspQuality:
    force_closure: bool
    force_closure_epsilon: float
    wrench_margin_gravity_n: float
    gravity_load_factor: float
    penetration_m: float
    pregrasp_penetration_m: float
    mean_ik_residual_m: float


def _tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = normal / max(float(np.linalg.norm(normal)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = ref - float(np.dot(ref, n)) * n
    t1 /= max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-12)
    return t1, t2


def build_primitive_wrenches(
    contact_points: np.ndarray,
    contact_outward_normals: np.ndarray,
    com: np.ndarray,
    *,
    friction: float = 0.6,
    characteristic_radius_m: float = 0.05,
    n_cone_edges: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 6D primitive wrench matrix W (K, 6) and normal-force mapping per contact.

    Returns:
        wrenches: (M * n_cone_edges, 6) unit-normal-force primitive wrenches [f, (r x f) / r_char]
        raw_wrenches: (M * n_cone_edges, 6) unscaled [f, r x f] in N and N*m
    """
    pts = np.atleast_2d(np.asarray(contact_points, dtype=float))
    nrms = np.atleast_2d(np.asarray(contact_outward_normals, dtype=float))
    com = np.asarray(com, dtype=float).reshape(3)
    r_char = max(float(characteristic_radius_m), 1e-3)
    mu = max(float(friction), 0.05)

    w_norm_list: list[np.ndarray] = []
    w_raw_list: list[np.ndarray] = []
    angles = np.linspace(0.0, 2.0 * math.pi, n_cone_edges, endpoint=False)
    for p, n_out in zip(pts, nrms):
        # Finger pushes INWARD along -n_out onto object.
        f_in = -n_out / max(float(np.linalg.norm(n_out)), 1e-12)
        t1, t2 = _tangent_basis(f_in)
        r = p - com
        for ang in angles:
            # Force per unit normal force along cone edge: f_in + mu * (cos*t1 + sin*t2)
            f_edge = f_in + mu * (math.cos(ang) * t1 + math.sin(ang) * t2)
            f_unit = f_edge / float(np.linalg.norm(f_edge))
            tau_unit = np.cross(r, f_unit) / r_char
            w_norm_list.append(np.concatenate([f_unit, tau_unit]))
            w_raw_list.append(np.concatenate([f_edge, np.cross(r, f_edge)]))

    if not w_norm_list:
        return np.zeros((0, 6), dtype=float), np.zeros((0, 6), dtype=float)
    return np.stack(w_norm_list, axis=0), np.stack(w_raw_list, axis=0)


def ferrari_canny_epsilon(
    contact_points: np.ndarray,
    contact_outward_normals: np.ndarray,
    com: np.ndarray,
    *,
    friction: float = 0.6,
    characteristic_radius_m: float = 0.05,
    n_cone_edges: int = 8,
) -> tuple[bool, float]:
    """Compute Ferrari-Canny epsilon metric (largest 6D origin-centered ball in conv(W)).

    Returns (is_force_closure, epsilon). Positive epsilon => force closure.
    """
    pts = np.atleast_2d(np.asarray(contact_points, dtype=float))
    if len(pts) < 2:
        return False, 0.0
    W, _ = build_primitive_wrenches(
        pts,
        contact_outward_normals,
        com,
        friction=friction,
        characteristic_radius_m=characteristic_radius_m,
        n_cone_edges=n_cone_edges,
    )
    if len(W) < 7:
        return False, 0.0

    # Check if origin is in convex hull via 6D ConvexHull (fast exact path for non-degenerate grasps).
    try:
        hull = ConvexHull(W, qhull_options="QJ")
        # Each facet equation is a^T x + b = 0 with a^T x + b <= 0 inside hull, ||a|| = 1.
        # At origin x = 0, signed distance inside is -b.
        offsets = hull.equations[:, -1]
        min_inside_dist = float(np.min(-offsets))
        if min_inside_dist > 1e-6:
            return True, min_inside_dist
        # Origin is outside or on boundary: report negative distance to convex hull as diagnostic.
        return False, max(-1.0, min_inside_dist)
    except QhullError:
        pass

    # Exact LP fallback when W is rank-deficient or Qhull fails:
    # Check if 0 = sum(alpha_i * W_i), alpha >= 0, sum(alpha) = 1.
    m = len(W)
    res = linprog(
        c=np.zeros(m),
        A_eq=np.vstack([W.T, np.ones((1, m))]),
        b_eq=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        return False, 0.0
    # Compute minimum singular value proxy as lower-bound epsilon when feasible.
    s = np.linalg.svd(W, compute_uv=False)
    eps = float(s[-1]) / math.sqrt(float(m)) if len(s) == 6 else 0.0
    return eps > 1e-6, eps


def gravity_wrench_margin(
    contact_points: np.ndarray,
    contact_outward_normals: np.ndarray,
    com: np.ndarray,
    mass_kg: float,
    *,
    friction: float = 0.6,
    max_finger_force_n: float = 15.0,
    n_cone_edges: int = 8,
    gravity_dir: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute exact gravity wrench margin via LP under per-finger normal force limits.

    Solves:
        maximize  alpha
        s.t.      W_raw^T * lambda = -alpha * w_gravity
                  sum_{k in finger i} lambda_{i,k} <= max_finger_force_n   for all fingers i
                  lambda >= 0, alpha >= 0

    Returns:
        (wrench_margin_gravity_n, gravity_load_factor)
        where wrench_margin_gravity_n = (alpha - 1.0) * (mass_kg * g)
    """
    pts = np.atleast_2d(np.asarray(contact_points, dtype=float))
    n_contacts = len(pts)
    weight_n = max(float(mass_kg), 1e-4) * GRAVITY_M_S2
    if n_contacts < 2:
        return -weight_n, 0.0

    _, W_raw = build_primitive_wrenches(
        pts,
        contact_outward_normals,
        com,
        friction=friction,
        characteristic_radius_m=1.0,
        n_cone_edges=n_cone_edges,
    )
    g_vec = np.array([0.0, 0.0, -1.0], dtype=float) if gravity_dir is None else np.asarray(gravity_dir, dtype=float)
    g_vec = g_vec / max(float(np.linalg.norm(g_vec)), 1e-12)
    # External gravity wrench on object at COM is [m * g * g_vec, 0, 0, 0].
    # Hand must apply w_hand = -w_ext = [-m * g * g_vec, 0, 0, 0].
    w_req = np.concatenate([-weight_n * g_vec, np.zeros(3, dtype=float)])

    m = len(W_raw)  # n_contacts * n_cone_edges
    # Decision variables x = [lambda (m), alpha (1)], minimize -alpha.
    c = np.zeros(m + 1, dtype=float)
    c[-1] = -1.0

    # Equality: W_raw^T @ lambda - alpha * w_req = 0
    A_eq = np.zeros((6, m + 1), dtype=float)
    A_eq[:, :m] = W_raw.T
    A_eq[:, -1] = -w_req
    b_eq = np.zeros(6, dtype=float)

    # Inequality: per-contact total normal force <= max_finger_force_n
    A_ub = np.zeros((n_contacts, m + 1), dtype=float)
    for i in range(n_contacts):
        A_ub[i, i * n_cone_edges : (i + 1) * n_cone_edges] = 1.0
    b_ub = np.full(n_contacts, max(float(max_finger_force_n), 0.1), dtype=float)

    bounds = [(0.0, max(float(max_finger_force_n), 0.1))] * m + [(0.0, 100.0)]
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return -weight_n, 0.0
    alpha = float(res.x[-1])
    margin_n = (alpha - 1.0) * weight_n
    return margin_n, alpha
