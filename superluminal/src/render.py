import numpy as np
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    NUMBA_AVAILABLE = False

"""Rendering brightness maps for a superluminal sphere.
Includes transparent (image-doubling) and opaque ray modes.
"""

# Natural units c=1

def _ensure_array(x):
    return np.asarray(x, dtype=float)


def brightness_map_transparent(t_obs: float,
                               nx: np.ndarray,
                               ny: np.ndarray,
                               nz: np.ndarray,
                               w_area: np.ndarray | None,
                               v: float = 2.0,
                               a: float = 1.0,
                               emissivity: float = 1.0,
                               img_n: int = 512,
                               extent: float = 0.6,
                               clamp_min: float = 1e-5):
    """Transparent (optically thin) brightness map with image doubling.
    Returns (img, y_edges, z_edges).
    """
    nx = _ensure_array(nx); ny = _ensure_array(ny); nz = _ensure_array(nz)
    if w_area is None:
        w_area = np.ones_like(nx)

    # Flatten arrays for uniform handling
    nx_f = nx.ravel(); ny_f = ny.ravel(); nz_f = nz.ravel(); w_f = np.ravel(w_area)

    # Quadratic roots
    A = (v * v - 1.0)
    B = 2.0 * v * a * nx_f + 2.0 * t_obs
    C = a * a - t_obs * t_obs
    disc = B * B - 4.0 * A * C
    mask_disc = disc >= 0.0
    t_list = []
    if np.any(mask_disc):
        sqrt_disc = np.zeros_like(disc)
        sqrt_disc[mask_disc] = np.sqrt(disc[mask_disc])
        # Two roots standard form (less critical for stability here)
        t1 = (-B + sqrt_disc) / (2.0 * A)
        t2 = (-B - sqrt_disc) / (2.0 * A)
        for t_root in (t1, t2):
            valid = np.isfinite(t_root) & (t_obs - t_root >= 0.0)
            if np.any(valid):
                t_list.append((t_root, valid))

    y_edges = np.linspace(-extent, extent, img_n + 1)
    z_edges = np.linspace(-extent, extent, img_n + 1)
    img = np.zeros((img_n, img_n), dtype=float)

    for t_root, valid in t_list:
        nx_v = nx_f[valid]; ny_v = ny_f[valid]; nz_v = nz_f[valid]; w_area_v = w_f[valid]
        t = t_root[valid]
        rx = v * t + a * nx_v
        ry = a * ny_v
        rz = a * nz_v
        # Only points in front (rx < 0)
        front = rx < 0.0
        if not np.any(front):
            continue
        rx = rx[front]; ry = ry[front]; rz = rz[front]
        nx_v = nx_v[front]; ny_v = ny_v[front]; nz_v = nz_v[front]; w_area_v = w_area_v[front]

        R2 = rx * rx + ry * ry + rz * rz
        R = np.sqrt(R2)
        denom = -rx
        good = np.abs(denom) > 1e-9
        if not np.any(good):
            continue
        rx = rx[good]; ry = ry[good]; rz = rz[good]
        nx_v = nx_v[good]; ny_v = ny_v[good]; nz_v = nz_v[good]; w_area_v = w_area_v[good]
        R2 = R2[good]; R = R[good]; denom = denom[good]

        y_img = ry / denom
        z_img = rz / denom

        Rx_hat = rx / R
        Ry_hat = ry / R
        Rz_hat = rz / R
        cos_psi = -(nx_v * Rx_hat + ny_v * Ry_hat + nz_v * Rz_hat)
        visible = cos_psi > 0.0
        if not np.any(visible):
            continue
        y_img = y_img[visible]; z_img = z_img[visible]
        cos_psi = cos_psi[visible]; R2 = R2[visible]; Rx_hat = Rx_hat[visible]; w_area_v = w_area_v[visible]

        v_rad = v * Rx_hat
        dtobs_dt = 1.0 + v_rad
        dtobs_dt_abs = np.abs(dtobs_dt)
        dtobs_dt_abs = np.maximum(dtobs_dt_abs, clamp_min)

        w = emissivity * cos_psi * w_area_v / (R2 * dtobs_dt_abs)

        yi = np.searchsorted(y_edges, y_img) - 1
        zi = np.searchsorted(z_edges, z_img) - 1
        inside = (yi >= 0) & (yi < img_n) & (zi >= 0) & (zi < img_n)
        np.add.at(img, (zi[inside], yi[inside]), w[inside])

    return img, y_edges, z_edges


def brightness_map_transparent_adaptive(t_obs: float,
                                        nx: np.ndarray,
                                        ny: np.ndarray,
                                        nz: np.ndarray,
                                        w_area: np.ndarray | None,
                                        v: float = 2.0,
                                        a: float = 1.0,
                                        emissivity: float = 1.0,
                                        img_n: int = 512,
                                        clamp_min: float = 1e-5,
                                        pad: float = 0.05):
    """Adaptive extent version: computes min/max of projected coordinates."""
    # First compute with a provisional large extent then shrink.
    img_tmp, y_edges_tmp, z_edges_tmp = brightness_map_transparent(
        t_obs, nx, ny, nz, w_area, v=v, a=a, emissivity=emissivity,
        img_n=img_n, extent=1.0, clamp_min=clamp_min)

    # To get projected coords we need to re-project; simpler approach: brute recompute coords
    nx_f = nx.ravel(); ny_f = ny.ravel(); nz_f = nz.ravel()
    if w_area is None:
        w_f = np.ones_like(nx_f)
    else:
        w_f = w_area.ravel()

    A = (v * v - 1.0)
    B = 2.0 * v * a * nx_f + 2.0 * t_obs
    C = a * a - t_obs * t_obs
    disc = B * B - 4.0 * A * C
    y_all = []
    z_all = []
    if np.any(disc >= 0.0):
        sqrt_disc = np.sqrt(np.clip(disc, 0.0, None))
        for t_root in ((-B + sqrt_disc) / (2.0 * A), (-B - sqrt_disc) / (2.0 * A)):
            valid = np.isfinite(t_root) & (t_obs - t_root >= 0.0)
            if not np.any(valid):
                continue
            t = t_root[valid]; nx_v = nx_f[valid]; ny_v = ny_f[valid]; nz_v = nz_f[valid]
            rx = v * t + a * nx_v
            ry = a * ny_v
            rz = a * nz_v
            front = rx < 0.0
            if not np.any(front):
                continue
            rx = rx[front]; ry = ry[front]; rz = rz[front]
            denom = -rx
            good = np.abs(denom) > 1e-9
            if not np.any(good):
                continue
            y_img = ry[good] / denom[good]
            z_img = rz[good] / denom[good]
            y_all.append(y_img); z_all.append(z_img)
    if y_all:
        y_cat = np.concatenate(y_all)
        z_cat = np.concatenate(z_all)
        y_min, y_max = np.min(y_cat), np.max(y_cat)
        z_min, z_max = np.min(z_cat), np.max(z_cat)
        # Symmetric square extent for simplicity
        span = max(y_max - y_min, z_max - z_min)
        center_y = 0.5 * (y_max + y_min)
        center_z = 0.5 * (z_max + z_min)
        half = 0.5 * span * (1.0 + pad)
        extent = max(abs(center_y) + half, abs(center_z) + half, 1e-3)
    else:
        extent = 0.6
    img, y_edges, z_edges = brightness_map_transparent(
        t_obs, nx, ny, nz, w_area, v=v, a=a, emissivity=emissivity,
        img_n=img_n, extent=extent, clamp_min=clamp_min)
    return img, y_edges, z_edges


def brightness_map_opaque(t_obs: float,
                          v: float,
                          a: float,
                          emissivity: float = 1.0,
                          img_n: int = 512,
                          extent: float = 0.6,
                          clamp_min: float = 1e-5):
    """Opaque sphere: per-pixel ray approach selects nearest physical emission only.
    Returns (img, y_edges, z_edges). No image doubling: for each pixel, only the
    smallest positive solution s>0 is used. Weight formula matches transparent case
    but without summation over multiple roots.
    Ray direction d_hat = normalize(-1, y, z); parameter s>0; t_emit = t_obs - s.
    Quadratic in s: (2 v dx + v^2 + 1) s^2 - 2 v t_obs (dx + v) s + (v^2 t_obs^2 - a^2)=0.
    """
    y_edges = np.linspace(-extent, extent, img_n + 1)
    z_edges = np.linspace(-extent, extent, img_n + 1)
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    Y, Z = np.meshgrid(y_centers, z_centers, indexing='xy')

    # Ray direction components
    dx_raw = -1.0
    dy_raw = Y
    dz_raw = Z
    norm = np.sqrt(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw)
    dx = dx_raw / norm
    dy = dy_raw / norm
    dz = dz_raw / norm

    # Quadratic coefficients per pixel
    A = 2.0 * v * dx + v * v + 1.0
    B = -2.0 * v * t_obs * (dx + v)
    C = v * v * t_obs * t_obs - a * a
    disc = B * B - 4.0 * A * C

    # Initialize s with NaNs
    s_near = np.full_like(A, np.nan, dtype=float)
    valid_disc = disc >= 0.0
    if np.any(valid_disc):
        sqrt_disc = np.zeros_like(disc)
        sqrt_disc[valid_disc] = np.sqrt(disc[valid_disc])
        denom = 2.0 * A
        s1 = (-B + sqrt_disc) / denom
        s2 = (-B - sqrt_disc) / denom
        # Keep only positive roots
        s1_valid = (s1 > 0.0) & np.isfinite(s1)
        s2_valid = (s2 > 0.0) & np.isfinite(s2)
        # Choose nearest positive root
        both_valid = s1_valid & s2_valid
        s_near[both_valid] = np.minimum(s1[both_valid], s2[both_valid])
        only1 = s1_valid & ~s2_valid
        s_near[only1] = s1[only1]
        only2 = s2_valid & ~s1_valid
        s_near[only2] = s2[only2]

    # Compute brightness for pixels with a valid intersection
    has_hit = np.isfinite(s_near)
    img = np.zeros((img_n, img_n), dtype=float)
    if not np.any(has_hit):
        return img, y_edges, z_edges

    s = s_near[has_hit]
    dx_v = dx[has_hit]; dy_v = dy[has_hit]; dz_v = dz[has_hit]
    t_emit = t_obs - s
    # Intersection point and center at emission
    rx = s * dx_v
    ry = s * dy_v
    rz = s * dz_v
    cx = v * t_emit
    # Surface normal
    nx_v = (rx - cx) / a
    ny_v = ry / a
    nz_v = rz / a
    # Foreshortening (direction to observer is -d_hat)
    cos_psi = -(nx_v * dx_v + ny_v * dy_v + nz_v * dz_v)
    vis = cos_psi > 0.0
    if not np.any(vis):
        return img, y_edges, z_edges

    # Jacobian per pixel (depends only on dx)
    v_rad = v * dx_v[vis]
    dtobs_dt = 1.0 + v_rad
    dtobs_dt_abs = np.maximum(np.abs(dtobs_dt), clamp_min)
    w = emissivity * (cos_psi[vis]) / (s[vis] * s[vis] * dtobs_dt_abs)

    # Assign into image at corresponding pixel positions
    # Create flat indices from mask
    idx_flat = np.flatnonzero(has_hit)[vis]
    img.flat[idx_flat] = w
    return img, y_edges, z_edges
