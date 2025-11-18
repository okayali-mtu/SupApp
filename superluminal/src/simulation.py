import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

from sampling import sample_sphere_grid, sample_sphere_fibonacci
from render import (
    brightness_map_transparent,
    brightness_map_transparent_adaptive,
    brightness_map_opaque,
)

# Default physical parameters (c = 1)
DEFAULT_V = 2.0
DEFAULT_A = 1.0
DEFAULT_EMISSIVITY = 1.0


def run_sequence(mode: str,
                 t_obs_values_abs: list[float],
                 t_obs_values_rel: list[float],
                 v: float, a: float, emissivity: float,
                 out_dir: str, img_n: int, extent: float,
                 adaptive: bool, fibonacci: bool, N_fib: int,
                 grid_theta: int, grid_phi: int,
                 clamp_min: float):
    os.makedirs(out_dir, exist_ok=True)
    if mode in {"transparent", "transparent_adaptive"}:
        if fibonacci:
            nx, ny, nz = sample_sphere_fibonacci(N_fib)
            w_area = None  # Equal-area
        else:
            nx, ny, nz, w_area = sample_sphere_grid(grid_theta, grid_phi)
        for t_obs_abs, t_obs_rel in zip(t_obs_values_abs, t_obs_values_rel):
            if adaptive or mode == "transparent_adaptive":
                img, y_edges, z_edges = brightness_map_transparent_adaptive(
                    t_obs_abs, nx, ny, nz, w_area, v=v, a=a, emissivity=emissivity,
                    img_n=img_n, clamp_min=clamp_min)
            else:
                img, y_edges, z_edges = brightness_map_transparent(
                    t_obs_abs, nx, ny, nz, w_area, v=v, a=a, emissivity=emissivity,
                    img_n=img_n, extent=extent, clamp_min=clamp_min)
            save_frame(img, y_edges, z_edges, t_obs_rel, out_dir, mode)
    elif mode == "opaque":
        for t_obs_abs, t_obs_rel in zip(t_obs_values_abs, t_obs_values_rel):
            img, y_edges, z_edges = brightness_map_opaque(
                t_obs_abs, v=v, a=a, emissivity=emissivity,
                img_n=img_n, extent=extent, clamp_min=clamp_min)
            save_frame(img, y_edges, z_edges, t_obs_rel, out_dir, mode)
    else:
        raise ValueError(f"Unknown mode '{mode}'")


def save_frame(img, y_edges, z_edges, t_obs: float, out_dir: str, mode: str):
    img_clipped = np.clip(img, 1e-12, None)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(np.log10(img_clipped),
                   extent=[y_edges[0], y_edges[-1], z_edges[0], z_edges[-1]],
                   origin='lower', aspect='equal', cmap='viridis')
    ax.set_title(f"t_obs={t_obs:.3f} ({mode})")
    ax.set_xlabel('y_img')
    ax.set_ylabel('z_img')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='log10 I')
    fig.tight_layout()
    fname = os.path.join(out_dir, f"frame_{mode}_t{t_obs:.3f}.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Superluminal sphere caustic simulation")
    p.add_argument('--mode', choices=['transparent', 'transparent_adaptive', 'opaque'], default='transparent')
    p.add_argument('--tobs', nargs='*', type=float, default=[-0.25, 0.0, 0.5, 1.0, 1.5])
    p.add_argument('--v', type=float, default=DEFAULT_V)
    p.add_argument('--a', type=float, default=DEFAULT_A)
    p.add_argument('--emissivity', type=float, default=DEFAULT_EMISSIVITY)
    p.add_argument('--img-n', type=int, default=512)
    p.add_argument('--extent', type=float, default=0.6)
    p.add_argument('--adaptive', action='store_true', help='Enable adaptive extent (transparent modes)')
    p.add_argument('--fibonacci', action='store_true', help='Use equal-area Fibonacci sampling')
    p.add_argument('--N-fib', type=int, default=80000, help='Number of Fibonacci samples when enabled')
    p.add_argument('--grid-theta', type=int, default=200, help='Theta divisions for grid sampling (ignored if --fibonacci)')
    p.add_argument('--grid-phi', type=int, default=400, help='Phi divisions for grid sampling (ignored if --fibonacci)')
    p.add_argument('--time-origin', choices=['center', 'tip'], default='center', help='Define zero of observation time: center crossing (t=0) or front tip touching observer (t=-a/v).')
    p.add_argument('--clamp-time-0-3', action='store_true', help='Clamp provided --tobs relative times to [0,3] after origin shift.')
    p.add_argument('--out-dir', type=str, default='output')
    p.add_argument('--clamp-min', type=float, default=1e-5, help='Minimum |dtobs/dt| to avoid divergence')
    return p.parse_args()


def main():
    args = parse_args()
    # Compute shift so that user-provided times are relative to chosen origin.
    if args.time_origin == 'center':
        origin_shift = 0.0  # existing convention
    else:  # tip
        # Tip touches observer when center at x = -a, i.e. v*t + a = 0 -> t = -a/v
        origin_shift = -args.a / args.v
    # Convert relative times to absolute t_obs used in solver.
    rel_t_obs = args.tobs
    if args.clamp_time_0_3:
        rel_t_obs = [t for t in rel_t_obs if 0.0 <= t <= 3.0]
        if len(rel_t_obs) == 0:
            rel_t_obs = [0.0, 3.0]
    abs_t_obs = [t + origin_shift for t in rel_t_obs]
    run_sequence(args.mode, abs_t_obs, rel_t_obs, args.v, args.a, args.emissivity,
                 args.out_dir, args.img_n, args.extent, args.adaptive,
                 args.fibonacci, args.N_fib, args.grid_theta, args.grid_phi,
                 args.clamp_min)
    print(f"Frames written to {args.out_dir} (time-origin={args.time_origin}, shift={origin_shift:.3f})")


if __name__ == '__main__':
    main()
