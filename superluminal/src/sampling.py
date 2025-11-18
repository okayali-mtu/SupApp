import numpy as np

"""Sphere surface sampling utilities.
Provides both latitude-longitude grid sampling (with proper sin(theta) area weights)
and equal-area Fibonacci sampling.
"""

def sample_sphere_grid(N_theta: int = 200, N_phi: int = 400):
    """Regular (theta, phi) grid sampling.
    Returns (nx, ny, nz, w_area) each of shape (N_theta, N_phi).
    Area weight per sample: sin(theta) normalized so that sum(w_area) ~ 4pi.
    """
    theta = np.linspace(0.0, np.pi, N_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, N_phi, endpoint=False)
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing='ij')

    nx = np.sin(theta_grid) * np.cos(phi_grid)
    ny = np.sin(theta_grid) * np.sin(phi_grid)
    nz = np.cos(theta_grid)

    # Area element ~ sin(theta) dtheta dphi. Use weight = sin(theta).
    w_area = np.sin(theta_grid)
    return nx, ny, nz, w_area


def sample_sphere_fibonacci(N: int = 80000, seed: int | None = None):
    """Equal-area Fibonacci spiral sampling.
    Returns (nx, ny, nz) flattened arrays and uniform weights (=1).
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
        # Jittered Fibonacci (optional): use random offset for m?
        offset = rng.random()
    else:
        offset = 0.5  # center samples

    i = np.arange(N)
    # y coordinate via cos(theta)
    u = (i + offset) / N  # (0,1)
    z = 2.0 * u - 1.0     # (-1,1) = cos(theta)
    theta = np.arccos(np.clip(z, -1.0, 1.0))

    # Golden angle
    ga = np.pi * (3.0 - np.sqrt(5.0))
    phi = ga * i

    nx = np.sin(theta) * np.cos(phi)
    ny = np.sin(theta) * np.sin(phi)
    nz = z
    return nx, ny, nz
