import numpy as np

"""Retarded time solvers for moving superluminal sphere geometry."""

def retarded_roots_quadratic(t_obs: float, nx: np.ndarray, v: float, a: float):
    """Solve (v^2 - 1) t^2 + (2 v a nx + 2 t_obs) t + (a^2 - t_obs^2) = 0.
    Returns two arrays (t1, t2) with np.nan where no real root.
    Uses a numerically stable quadratic formula variant.
    """
    A = (v * v - 1.0)
    B = 2.0 * v * a * nx + 2.0 * t_obs
    C = a * a - t_obs * t_obs
    disc = B * B - 4.0 * A * C
    mask = disc >= 0.0
    t1 = np.full_like(nx, np.nan, dtype=float)
    t2 = np.full_like(nx, np.nan, dtype=float)
    if np.any(mask):
        sqrt_disc = np.sqrt(disc[mask])
        # Stable branching: choose form based on sign(B)
        Bm = B[mask]
        A_inv = 0.5 / A
        # q = -0.5*(B + sign(B)*sqrt_disc)
        q = -0.5 * (Bm + np.sign(Bm) * sqrt_disc)
        r1 = q / A
        r2 = C[mask] / q
        t1[mask] = r1
        t2[mask] = r2
    return t1, t2


def physical_roots(t_obs: float, roots: tuple[np.ndarray, np.ndarray]):
    """Filter roots to those satisfying emission before observation: t <= t_obs."""
    t1, t2 = roots
    valid1 = np.isfinite(t1) & (t_obs - t1 >= 0.0)
    valid2 = np.isfinite(t2) & (t_obs - t2 >= 0.0)
    return t1, t2, valid1, valid2
