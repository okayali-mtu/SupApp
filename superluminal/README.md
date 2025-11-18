# Superluminal Sphere Retarded-Time Caustic Simulation

This project simulates how a uniformly emitting sphere moving superluminally along the +x axis (speed v = 2c, with natural units c = 1) appears to an observer at the origin looking along the -x direction. Retarded-time effects produce image doubling and bright caustic rings.

## Physical Setup
- Sphere radius: a
- Sphere center worldline: r_c(t) = (v t, 0, 0)
- Surface point: r(t) = (v t, 0, 0) + a n, with normal n = (n_x, n_y, n_z)
- Retarded-time condition: t_obs = t_emit + |r(t_emit)| (c = 1)

Inserting r(t) and expanding gives a quadratic in emission time t:

(v^2 - 1) t^2 + (2 v a n_x + 2 t_obs) t + (a^2 - t_obs^2) = 0.

Roots (0,1, or 2 real) yield potentially two distinct retarded emission events mapping to one observation time (image doubling).

## Brightness Weighting
For each valid emission solution:
1. Position: r = (v t + a n_x, a n_y, a n_z)
2. Vector to observer: R = r, distance R = |R|
3. Projection (pinhole, looking along -x): y_img = y / (-x), z_img = z / (-x)
4. Foreshortening: cos(psi) = n · (-R_hat); discard if cos(psi) <= 0.
5. Radial velocity: v_rad = v * R_hat_x.
6. Jacobian: dt_obs/dt = 1 + v_rad; caustic when this vanishes.
7. Brightness contribution: I ∝ emissivity * cos(psi) / (R^2 |dt_obs/dt|).

Area weighting: Latitude-longitude sampling over-weights poles; we apply sin(theta) or use equal-area Fibonacci sampling.

## Rendering Modes
- transparent: Optically thin surface; both roots (if physical) contribute (image doubling, caustics).
- transparent_adaptive: Same as above with adaptive field of view.
- opaque: Per-pixel ray intersection; only nearest valid emission contributes, suppressing doubling.

## Usage
Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run simulation (transparent mode):

```bash
python src/simulation.py --mode transparent --tobs -0.25 0 0.5 1.0 1.5 --img-n 512
```

Adaptive extent & Fibonacci sampling:

```bash
python src/simulation.py --mode transparent_adaptive --adaptive --fibonacci --N-fib 100000 --img-n 600
```

Opaque mode:

```bash
python src/simulation.py --mode opaque --tobs -0.25 0 0.5 1.0 1.5 --img-n 512
```

Output frames saved in `output/` by default.

### Animation
Use `animate.py` to sweep a time window and build GIF / MP4.

Example (adaptive transparent mode, 0.05 step from -1 to 3):

```bash
python src/animate.py --mode transparent_adaptive --t-start -1.0 --t-end 3.0 --t-step 0.05 \
	--img-n 512 --fibonacci --N-fib 80000 --gif caustic.gif --mp4 caustic.mp4 --out-dir output_anim
```

Quicker test (lower resolution & fewer samples):

```bash
python src/animate.py --mode transparent_adaptive --t-start -0.5 --t-end 1.0 --t-step 0.05 \
	--img-n 256 --fibonacci --N-fib 30000 --out-dir output_anim --gif test.gif --mp4 test.mp4
```

If MP4 creation fails (missing codec), a GIF is still produced. Increase `--fps` to control playback speed.

### Time Origin
By default time zero corresponds to the sphere center crossing the observer (center at x=0). You can instead choose the moment the front tip of the sphere first touches the observer using `--time-origin tip`. The tip contact occurs at absolute time

```
t_tip = -a / v
```

All user-specified times (`--tobs` in `simulation.py`, or `--t-start`, `--t-end` in `animate.py`) are interpreted as relative to the chosen origin. Internally the solver shifts by `origin_shift = 0` (center) or `origin_shift = -a/v` (tip).

Example using tip origin:

```bash
python src/animate.py --mode transparent --time-origin tip --t-start -0.5 --t-end 1.0 --t-step 0.05 \
	--img-n 512 --grid-theta 400 --grid-phi 800 --force-fixed-scale --out-dir output_anim_tip --gif tip.gif
```

### Time Clamping
Use `--clamp-time-0-3` to force relative times into the interval [0,3] regardless of input ranges. Frames outside are discarded; if none remain, a default span 0→3 is substituted.

Examples:
```bash
python src/animate.py --mode transparent --time-origin tip --t-start -1 --t-end 5 --t-step 0.05 \
	--clamp-time-0-3 --img-n 512 --grid-theta 400 --grid-phi 800 --out-dir output_anim_tip_clamped --gif clamped.gif

python src/simulation.py --mode transparent --time-origin tip --tobs -0.5 0.0 1.0 2.0 4.0 \
	--clamp-time-0-3 --img-n 512 --grid-theta 400 --grid-phi 800 --out-dir output_clamped
```

## Configuration Flags
- `--clamp-min`: Minimum |dt_obs/dt| to regularize caustic divergence.
- `--extent`: Manual extent when adaptive not used.
- `--fibonacci`: Enable equal-area Fibonacci sampling (supersedes grid weights).
- `--grid-theta`, `--grid-phi`: Control latitude-longitude grid resolution when not using Fibonacci.
- `--N-fib`: Number of Fibonacci samples for equal-area sampling.
- `--force-fixed-scale`: Keep plotted axes at [-1,1] in animation for consistent framing.

## Performance
Optional numba acceleration can be added for inner loops (not yet critical). Increase sample counts or resolution for sharper caustic rings.

For animations with large frame counts, prefer Fibonacci sampling (uniform) and moderate `img_n` (<=768) unless running on a machine with ample resources. Typical 80-frame sequence at 512x512 with 80k samples completes in a few minutes on a modern CPU.

## Future Improvements
- GPU acceleration (CuPy / PyTorch).
- Time-interpolated animation script.
- More rigorous radiometric treatment / relativistic corrections (for subluminal validation).

## License
No license specified; default all-rights-reserved. Add one if distribution is intended.
