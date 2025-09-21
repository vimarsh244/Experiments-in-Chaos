# lorenz_gpu_fractal.py
"""
GPU-accelerated Lorenz FTLE / fractal-grid visualizer with animations.

Author: ChatGPT (Vimarsh's helper)
Date: 2025-09-21

Features:
- Numba CUDA kernel to integrate many Lorenz initial conditions in parallel.
- Benettin-style FTLE (two nearby trajectories, renormalize periodically).
- CPU fallback using numba.njit if CUDA not available.
- Plotting: FTLE heatmap, histogram, optionally animate a few trajectories (3D and 2D).
- Configurable parameters, grid size, integration time.

Notes:
- Tune dt, renorm_interval, T_total for accuracy vs speed.
- Use smaller grid (e.g., 200x200) for experimentation; larger grids are slow but good for final renders.
"""

import numpy as np
import matplotlib.pyplot as plt
import math
import time
import sys
from functools import partial

# optional progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **kw: x

# try to import numba.cuda
USE_CUDA = False
try:
    import numba
    from numba import cuda, float64, int32
    # Quick check if a GPU device is available and usable:
    try:
        cuda.current_context()
        USE_CUDA = True
    except Exception:
        USE_CUDA = False
except Exception:
    USE_CUDA = False

# ---------------------------------------------
# RK4 step for Lorenz - scalar python used inside kernels
# ---------------------------------------------
# We'll implement RK4 in both CUDA kernel (explicit) and CPU function.
# Lorenz right-hand side:
# dx = sigma*(y-x)
# dy = x*(rho - z) - y
# dz = x*y - beta*z

# ---------------------------------------------
# CUDA kernel: parallel FTLE estimation using two nearby trajectories
# Each thread computes FTLE for one initial condition.
# ---------------------------------------------
if USE_CUDA:
    @cuda.jit(device=True)
    def rk4_step_lorenz_device(x, y, z, dt, sigma, rho, beta):
        # single RK4 step returning updated x,y,z
        # compute k1
        k1x = sigma * (y - x)
        k1y = x * (rho - z) - y
        k1z = x * y - beta * z

        x2 = x + 0.5 * dt * k1x
        y2 = y + 0.5 * dt * k1y
        z2 = z + 0.5 * dt * k1z

        k2x = sigma * (y2 - x2)
        k2y = x2 * (rho - z2) - y2
        k2z = x2 * y2 - beta * z2

        x3 = x + 0.5 * dt * k2x
        y3 = y + 0.5 * dt * k2y
        z3 = z + 0.5 * dt * k2z

        k3x = sigma * (y3 - x3)
        k3y = x3 * (rho - z3) - y3
        k3z = x3 * y3 - beta * z3

        x4 = x + dt * k3x
        y4 = y + dt * k3y
        z4 = z + dt * k3z

        k4x = sigma * (y4 - x4)
        k4y = x4 * (rho - z4) - y4
        k4z = x4 * y4 - beta * z4

        x_new = x + dt * (k1x + 2.0*k2x + 2.0*k3x + k4x) / 6.0
        y_new = y + dt * (k1y + 2.0*k2y + 2.0*k3y + k4y) / 6.0
        z_new = z + dt * (k1z + 2.0*k2z + 2.0*k3z + k4z) / 6.0

        return x_new, y_new, z_new

    @cuda.jit
    def ftle_kernel_lorenz(x0_arr, y0_arr, z0_arr,
                            sigma, rho, beta,
                            dt, steps_per_renorm, renorm_cycles,
                            eps0, result_out):
        """
        CUDA kernel: one thread per initial condition.
        x0_arr, y0_arr, z0_arr: 1-D arrays of initial conditions (length N)
        dt: time step for RK4
        steps_per_renorm: number of RK4 steps between renormalizations
        renorm_cycles: number of renormalization cycles (so total time = dt*steps_per_renorm*renorm_cycles)
        eps0: initial perturbation magnitude
        result_out: length N output array for FTLE
        """
        tid = cuda.grid(1)
        N = x0_arr.shape[0]
        if tid >= N:
            return

        # initialize central and perturbed trajectories
        x1 = x0_arr[tid]
        y1 = y0_arr[tid]
        z1 = z0_arr[tid]

        # small random-ish deterministic perturbation using tid to avoid per-thread RNG
        # create a simple 3-component perturbation from tid bits
        # ensures reproducible behavior across runs
        p1 = float((tid * 123457) & 0xFFFF) / 65536.0 - 0.5
        p2 = float((tid * 234569) & 0xFFFF) / 65536.0 - 0.5
        p3 = float((tid * 345679) & 0xFFFF) / 65536.0 - 0.5
        norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        if norm == 0.0:
            p1, p2, p3 = 1e-6, 2e-6, -1e-6
            norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        p1 = p1 / norm * eps0
        p2 = p2 / norm * eps0
        p3 = p3 / norm * eps0

        x2 = x1 + p1
        y2 = y1 + p2
        z2 = z1 + p3

        sum_log = 0.0
        total_t = dt * steps_per_renorm * renorm_cycles

        for cycle in range(renorm_cycles):
            # integrate both trajectories for steps_per_renorm steps
            for s in range(steps_per_renorm):
                x1, y1, z1 = rk4_step_lorenz_device(x1, y1, z1, dt, sigma, rho, beta)
                x2, y2, z2 = rk4_step_lorenz_device(x2, y2, z2, dt, sigma, rho, beta)
            # compute separation
            dx = x2 - x1
            dy = y2 - y1
            dz = z2 - z1
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist <= 1e-16:
                # degenerate case, reset with small random vector
                dist = eps0
                dx = eps0
                dy = 0.0
                dz = 0.0
            sum_log += math.log(dist / eps0)
            # renormalize to eps0
            inv = eps0 / dist
            x2 = x1 + dx * inv
            y2 = y1 + dy * inv
            z2 = z1 + dz * inv

        # FTLE estimate = (sum_log) / total_time
        if total_t <= 0.0:
            result_out[tid] = 0.0
        else:
            result_out[tid] = sum_log / total_t

# ---------------------------------------------
# CPU fallback: numba-jitted function that does the same computation in parallel via vectorized loop
# ---------------------------------------------
from numba import njit, prange

@njit
def rk4_step_lorenz_cpu(x, y, z, dt, sigma, rho, beta):
    k1x = sigma * (y - x)
    k1y = x * (rho - z) - y
    k1z = x * y - beta * z

    x2 = x + 0.5 * dt * k1x
    y2 = y + 0.5 * dt * k1y
    z2 = z + 0.5 * dt * k1z

    k2x = sigma * (y2 - x2)
    k2y = x2 * (rho - z2) - y2
    k2z = x2 * y2 - beta * z2

    x3 = x + 0.5 * dt * k2x
    y3 = y + 0.5 * dt * k2y
    z3 = z + 0.5 * dt * k2z

    k3x = sigma * (y3 - x3)
    k3y = x3 * (rho - z3) - y3
    k3z = x3 * y3 - beta * z3

    x4 = x + dt * k3x
    y4 = y + dt * k3y
    z4 = z + dt * k3z

    k4x = sigma * (y4 - x4)
    k4y = x4 * (rho - z4) - y4
    k4z = x4 * y4 - beta * z4

    x_new = x + dt * (k1x + 2.0*k2x + 2.0*k3x + k4x) / 6.0
    y_new = y + dt * (k1y + 2.0*k2y + 2.0*k3y + k4y) / 6.0
    z_new = z + dt * (k1z + 2.0*k2z + 2.0*k3z + k4z) / 6.0
    return x_new, y_new, z_new

@njit(parallel=True)
def ftle_cpu(x0_arr, y0_arr, z0_arr,
             sigma, rho, beta,
             dt, steps_per_renorm, renorm_cycles,
             eps0, out_arr):
    N = x0_arr.shape[0]
    for tid in prange(N):
        x1 = x0_arr[tid]
        y1 = y0_arr[tid]
        z1 = z0_arr[tid]
        # deterministic perturbation from tid
        p1 = float((tid * 123457) & 0xFFFF) / 65536.0 - 0.5
        p2 = float((tid * 234569) & 0xFFFF) / 65536.0 - 0.5
        p3 = float((tid * 345679) & 0xFFFF) / 65536.0 - 0.5
        norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        if norm == 0.0:
            p1, p2, p3 = 1e-6, 2e-6, -1e-6
            norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        p1 = p1 / norm * eps0
        p2 = p2 / norm * eps0
        p3 = p3 / norm * eps0
        x2 = x1 + p1
        y2 = y1 + p2
        z2 = z1 + p3

        sum_log = 0.0
        for cycle in range(renorm_cycles):
            for s in range(steps_per_renorm):
                x1, y1, z1 = rk4_step_lorenz_cpu(x1, y1, z1, dt, sigma, rho, beta)
                x2, y2, z2 = rk4_step_lorenz_cpu(x2, y2, z2, dt, sigma, rho, beta)
            dx = x2 - x1
            dy = y2 - y1
            dz = z2 - z1
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist <= 1e-16:
                dist = eps0
                dx = eps0
                dy = 0.0
                dz = 0.0
            sum_log += math.log(dist / eps0)
            inv = eps0 / dist
            x2 = x1 + dx * inv
            y2 = y1 + dy * inv
            z2 = z1 + dz * inv
        total_t = dt * steps_per_renorm * renorm_cycles
        if total_t <= 0.0:
            out_arr[tid] = 0.0
        else:
            out_arr[tid] = sum_log / total_t

# ---------------------------------------------
# Driver functions to build grid, run GPU/CPU, and plot
# ---------------------------------------------
def compute_ftle_grid(xmin=-20.0, xmax=20.0, ymin=-20.0, ymax=20.0, z0=25.0,
                      nx=300, ny=300, sigma=10.0, rho=28.0, beta=8.0/3.0,
                      dt=0.005, steps_per_renorm=20, renorm_cycles=300,
                      eps0=1e-8, use_cuda=USE_CUDA):
    """
    Compute FTLE over an (nx x ny) grid of initial conditions (x0,y0) with fixed z0.
    returns: xs, ys, grid (ny x nx) of FTLE values
    Time ~ proportional to nx*ny*steps_per_renorm*renorm_cycles
    """
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    N = nx * ny
    x0_arr = np.empty(N, dtype=np.float64)
    y0_arr = np.empty(N, dtype=np.float64)
    z0_arr = np.empty(N, dtype=np.float64)
    idx = 0
    for i in range(ny):
        for j in range(nx):
            x0_arr[idx] = xs[j]
            y0_arr[idx] = ys[i]
            z0_arr[idx] = z0
            idx += 1
    result = np.empty(N, dtype=np.float64)

    t0 = time.time()
    if use_cuda and USE_CUDA:
        # Launch CUDA kernel
        print("Running on CUDA GPU...")
        d_x0 = cuda.to_device(x0_arr)
        d_y0 = cuda.to_device(y0_arr)
        d_z0 = cuda.to_device(z0_arr)
        d_out = cuda.device_array(N, dtype=np.float64)

        threads_per_block = 128
        blocks = (N + threads_per_block - 1) // threads_per_block

        ftle_kernel_lorenz[blocks, threads_per_block](d_x0, d_y0, d_z0,
                                                      sigma, rho, beta,
                                                      dt, steps_per_renorm, renorm_cycles,
                                                      eps0, d_out)
        d_out.copy_to_host(result)
    else:
        print("CUDA not available or not requested: running CPU (numba) version...")
        ftle_cpu(x0_arr, y0_arr, z0_arr,
                 sigma, rho, beta,
                 dt, steps_per_renorm, renorm_cycles,
                 eps0, result)

    t1 = time.time()
    print(f"FTLE grid computed in {t1 - t0:.1f} s for {N} points")

    grid = result.reshape((ny, nx))
    return xs, ys, grid

# ---------------------------------------------
# Plot helpers and animations
# ---------------------------------------------
def plot_ftle_map(xs, ys, grid, clim=None, cmap='inferno', title='FTLE / chaos map'):
    plt.figure(figsize=(8,6))
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    im = plt.imshow(grid, origin='lower', extent=extent, aspect='auto', cmap=cmap)
    plt.colorbar(im, label='FTLE (approx)')
    if clim is not None:
        im.set_clim(clim)
    plt.title(title)
    plt.xlabel('x0'); plt.ylabel('y0')
    plt.tight_layout()
    return im

def save_ftle_image(xs, ys, grid, fname='ftle_map.png', clim=None, cmap='inferno'):
    im = plot_ftle_map(xs, ys, grid, clim=clim, cmap=cmap)
    plt.savefig(fname, dpi=300)
    print("Saved", fname)

# Animation: compute trajectories for a small number of ICs and animate them
def compute_trajectories(ic_list, T=50.0, dt=0.01, sigma=10.0, rho=28.0, beta=8.0/3.0):
    """
    Compute trajectories (on CPU) for the given list of initial conditions ic_list = [(x,y,z),...]
    Returns times, list of arrays (nt x 3) for each trajectory.
    """
    nt = int(np.ceil(T / dt))
    times = np.linspace(0, T, nt)
    trajs = []
    for ic in ic_list:
        x = np.empty(nt, dtype=np.float64)
        y = np.empty(nt, dtype=np.float64)
        z = np.empty(nt, dtype=np.float64)
        x[0], y[0], z[0] = ic
        for i in range(1, nt):
            x[i], y[i], z[i] = rk4_step_lorenz_cpu(x[i-1], y[i-1], z[i-1], dt, sigma, rho, beta)
        arr = np.vstack((x, y, z)).T
        trajs.append(arr)
    return times, trajs

def animate_3d(trajs, times, savefile=None, elev=30, azim=20, interval=30):
    """
    Create a 3D matplotlib animation for a list of trajectories.
    Note: matplotlib animations can be slow for long frames; use small nt or sample frames.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib import animation

    nt = len(times)
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.viridis(np.linspace(0,1,len(trajs)))
    lines = []
    points = []
    for k, tr in enumerate(trajs):
        line, = ax.plot([], [], [], lw=1.5, color=colors[k])
        pt, = ax.plot([], [], [], 'o', color=colors[k], markersize=4)
        lines.append(line)
        points.append(pt)
    # set limits
    all_data = np.vstack(trajs)
    ax.set_xlim(np.min(all_data[:,0]), np.max(all_data[:,0]))
    ax.set_ylim(np.min(all_data[:,1]), np.max(all_data[:,1]))
    ax.set_zlim(np.min(all_data[:,2]), np.max(all_data[:,2]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    def update(frame):
        for k, tr in enumerate(trajs):
            # draw trajectory up to frame
            idx = frame
            lines[k].set_data(tr[:idx,0], tr[:idx,1])
            lines[k].set_3d_properties(tr[:idx,2])
            points[k].set_data(tr[idx-1:idx,0], tr[idx-1:idx,1])
            points[k].set_3d_properties(tr[idx-1:idx,2])
        return lines + points

    anim = animation.FuncAnimation(fig, update, frames=nt, interval=interval, blit=False)
    if savefile is not None:
        anim.save(savefile, dpi=200, writer='ffmpeg')
        print("Saved animation to", savefile)
    return anim

# ---------------------------------------------
# Example "main" usage
# ---------------------------------------------
if __name__ == "__main__":
    # ---- user parameters ----
    xmin, xmax = -20.0, 20.0
    ymin, ymax = -20.0, 20.0
    z0 = 25.0
    nx, ny = 2000, 2000   # reduce for quick runs; up to e.g. 600x600 for final renders if GPU memory/time allows
    # nx, ny = 120, 80
    sigma = 10.0
    rho = 28.0
    beta = 8.0/3.0

    # FTLE integration params
    dt = 0.005
    steps_per_renorm = 20   # integration steps between renormalizations
    renorm_cycles = 500 #300     # number of renormalization cycles -> total time = dt * steps_per_renorm * renorm_cycles
    eps0 = 1e-8


    # compute FTLE grid (GPU if available)
    xs, ys, grid = compute_ftle_grid(xmin, xmax, ymin, ymax, z0,
                                     nx, ny, sigma, rho, beta,
                                     dt, steps_per_renorm, renorm_cycles, eps0,
                                     use_cuda=True)

    # quick stats
    print("grid FTLE min/max:", np.nanmin(grid), np.nanmax(grid), "mean:", np.nanmean(grid))

    # plot
    plt.figure()
    im = plot_ftle_map(xs, ys, grid, clim=(-0.3, 0.8), cmap='magma',
                       title=f"Lorenz FTLE map (rho={rho})")
    plt.show()
    # save high-res
    save_ftle_image(xs, ys, grid, fname='ftle_map.png', clim=(-0.3, 0.8), cmap='magma')

    # animate a few trajectories chosen from interesting points (e.g., near boundary)
    # pick 4 initial conditions: one in chaotic region, one in stable region, one borderline:
    sample_ics = [(-5.0, -5.0, z0), (0.0, 1.0, z0), (10.0, -2.0, z0), (15.0, 15.0, z0)]
    T_anim = 50.0
    times, trajs = compute_trajectories(sample_ics, T=T_anim, dt=0.01, sigma=sigma, rho=rho, beta=beta)
    anim = animate_3d(trajs, times, savefile=None, elev=30, azim=20, interval=30)
    plt.show()
