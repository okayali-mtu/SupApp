import argparse
import os
import numpy as np
import imageio
import matplotlib.pyplot as plt

from sampling import sample_sphere_grid, sample_sphere_fibonacci
from render import (
    brightness_map_transparent,
    brightness_map_transparent_adaptive,
    brightness_map_opaque,
)

# NOTE: c=1 units assumed globally.

def parse_args():
    p = argparse.ArgumentParser(description="Generate animation of superluminal sphere apparent brightness")
    p.add_argument('--mode', choices=['transparent', 'transparent_adaptive', 'opaque'], default='transparent_adaptive')
    p.add_argument('--t-start', type=float, default=-1.0)
    p.add_argument('--t-end', type=float, default=3.0)
    p.add_argument('--t-step', type=float, default=0.05)
    p.add_argument('--v', type=float, default=2.0)
    p.add_argument('--a', type=float, default=1.0)
    p.add_argument('--emissivity', type=float, default=1.0)
    p.add_argument('--img-n', type=int, default=512)
    p.add_argument('--extent', type=float, default=0.6, help='Manual extent (non-adaptive modes)')
    p.add_argument('--adaptive', action='store_true', help='Force adaptive extent if using transparent modes')
    p.add_argument('--fibonacci', action='store_true', help='Use equal-area Fibonacci sampling')
    p.add_argument('--N-fib', type=int, default=80000)
    p.add_argument('--grid-theta', type=int, default=200, help='Theta divisions for grid sampling (ignored if --fibonacci)')
    p.add_argument('--grid-phi', type=int, default=400, help='Phi divisions for grid sampling (ignored if --fibonacci)')
    p.add_argument('--clamp-min', type=float, default=1e-5)
    p.add_argument('--out-dir', type=str, default='output_anim')
    p.add_argument('--gif', type=str, default='caustic.gif')
    p.add_argument('--mp4', type=str, default='caustic.mp4')
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--no-gif', action='store_true', help='Skip GIF creation')
    p.add_argument('--no-mp4', action='store_true', help='Skip MP4 creation')
    p.add_argument('--force-fixed-scale', action='store_true', help='Force plotting extent to [-1,1] regardless of adaptive logic')
    p.add_argument('--time-origin', choices=['center', 'tip'], default='center', help='Zero time reference: center crossing (0) or front tip contact (-a/v).')
    # Global color scale options (log10 intensities)
    p.add_argument('--log-vmin', type=float, default=None, help='Fixed lower bound for log10 intensity colormap.')
    p.add_argument('--log-vmax', type=float, default=None, help='Fixed upper bound for log10 intensity colormap.')
    p.add_argument('--log-pctl-low', type=float, default=0.5, help='Lower percentile for automatic scale if vmin/vmax not given.')
    p.add_argument('--log-pctl-high', type=float, default=99.5, help='Upper percentile for automatic scale if vmin/vmax not given.')
    p.add_argument('--clamp-time-0-3', action='store_true', help='Clamp relative times to [0,3] regardless of provided start/end.')
    return p.parse_args()


def generate_frames(args):
    os.makedirs(args.out_dir, exist_ok=True)
    if args.fibonacci:
        nx, ny, nz = sample_sphere_fibonacci(args.N_fib)
        w_area = None
    else:
        nx, ny, nz, w_area = sample_sphere_grid(args.grid_theta, args.grid_phi)

    # Determine origin shift.
    origin_shift = 0.0 if args.time_origin == 'center' else -args.a / args.v

    # Relative times (user-specified) and absolute times for physics.
    t_values_rel = np.arange(args.t_start, args.t_end + 0.5 * args.t_step, args.t_step)
    if args.clamp_time_0_3:
        t_values_rel = t_values_rel[(t_values_rel >= 0.0) & (t_values_rel <= 3.0)]
        # If user gave all outside range, ensure at least endpoints 0 and 3 if inside requested span
        if t_values_rel.size == 0:
            t_values_rel = np.arange(0.0, 3.0 + 0.5 * args.t_step, args.t_step)
    t_values_abs = t_values_rel + origin_shift
    # First pass: compute all frame data (without saving) so we can derive global color scale
    frame_logs = []  # list of (log_img, y_edges, z_edges, t_rel)
    for t_obs_abs, t_obs_rel in zip(t_values_abs, t_values_rel):
        if args.mode == 'opaque':
            # Opaque mode always respects provided extent (overridden if force-fixed-scale)
            eff_extent = 1.0 if args.force_fixed_scale else args.extent
            img, y_edges, z_edges = brightness_map_opaque(
                t_obs_abs, v=args.v, a=args.a, emissivity=args.emissivity,
                img_n=args.img_n, extent=eff_extent, clamp_min=args.clamp_min)
        else:
            use_adapt = (args.mode == 'transparent_adaptive') or args.adaptive
            if args.force_fixed_scale:
                # Override any adaptive behavior; use fixed extent = 1.0
                img, y_edges, z_edges = brightness_map_transparent(
                    t_obs_abs, nx, ny, nz, w_area, v=args.v, a=args.a,
                    emissivity=args.emissivity, img_n=args.img_n,
                    extent=1.0, clamp_min=args.clamp_min)
            else:
                if use_adapt:
                    img, y_edges, z_edges = brightness_map_transparent_adaptive(
                        t_obs_abs, nx, ny, nz, w_area, v=args.v, a=args.a,
                        emissivity=args.emissivity, img_n=args.img_n,
                        clamp_min=args.clamp_min)
                else:
                    img, y_edges, z_edges = brightness_map_transparent(
                        t_obs_abs, nx, ny, nz, w_area, v=args.v, a=args.a,
                        emissivity=args.emissivity, img_n=args.img_n,
                        extent=args.extent, clamp_min=args.clamp_min)
        img_clipped = np.clip(img, 1e-12, None)
        log_img = np.log10(img_clipped)
        frame_logs.append((log_img, y_edges, z_edges, t_obs_rel))

    # Determine global color scale
    if args.log_vmin is not None and args.log_vmax is not None:
        vmin = args.log_vmin
        vmax = args.log_vmax
    else:
        # Use percentiles over concatenated logs
        all_vals = np.concatenate([fl[0].ravel() for fl in frame_logs])
        low = np.percentile(all_vals, args.log_pctl_low)
        high = np.percentile(all_vals, args.log_pctl_high)
        vmin, vmax = low, high

    frame_paths = []
    for i, (log_img, y_edges, z_edges, t_obs_rel) in enumerate(frame_logs):
        fig, ax = plt.subplots(figsize=(4, 4))
        if args.force_fixed_scale:
            im = ax.imshow(log_img,
                           extent=[-1.0, 1.0, -1.0, 1.0],
                           origin='lower', aspect='equal', cmap='viridis',
                           vmin=vmin, vmax=vmax)
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-1.0, 1.0)
        else:
            im = ax.imshow(log_img,
                           extent=[y_edges[0], y_edges[-1], z_edges[0], z_edges[-1]],
                           origin='lower', aspect='equal', cmap='viridis',
                           vmin=vmin, vmax=vmax)
        ax.set_title(f"t_rel={t_obs_rel:.3f} (shift={origin_shift:.3f})")
        ax.set_xlabel('y_img'); ax.set_ylabel('z_img')
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('log10 I (global)')
        fig.tight_layout()
        frame_name = f"frame_{i:04d}.png"
        frame_path = os.path.join(args.out_dir, frame_name)
        fig.savefig(frame_path, dpi=120)
        plt.close(fig)
        frame_paths.append(frame_path)
    return frame_paths, origin_shift


def build_gif(frame_paths, gif_path, fps):
    images = [imageio.imread(p) for p in frame_paths]
    imageio.mimsave(gif_path, images, format='GIF', fps=fps)


def build_mp4(frame_paths, mp4_path, fps):
    # imageio v3 automatically chooses writer based on extension
    with imageio.get_writer(mp4_path, fps=fps) as writer:
        for p in frame_paths:
            writer.append_data(imageio.imread(p))


def main():
    args = parse_args()
    frame_paths, origin_shift = generate_frames(args)
    print(f"Generated {len(frame_paths)} frames in {args.out_dir} (time-origin={args.time_origin}, shift={origin_shift:.3f})")
    gif_path = os.path.join(args.out_dir, args.gif)
    mp4_path = os.path.join(args.out_dir, args.mp4)
    if not args.no_gif:
        build_gif(frame_paths, gif_path, args.fps)
        print(f"GIF written: {gif_path}")
    if not args.no_mp4:
        try:
            build_mp4(frame_paths, mp4_path, args.fps)
            print(f"MP4 written: {mp4_path}")
        except Exception as e:
            print(f"MP4 creation failed (likely missing codec): {e}")


if __name__ == '__main__':
    main()