# chua_gpu_fractal.py
"""
GPU-accelerated Chua circuit FTLE / fractal visualizer + animations.

Uses the Chua circuit equations in Luo et al., Phys. Rev. E 109, 024210 (2024).
Piecewise-linear nonlinear resistor: g(v) = m0*v + 0.5*(m1-m0)*(|v+B_p| - |v-B_p|)

Author: ChatGPT
Date: 2025-09-21
"""

import numpy as np
import math, time
import matplotlib.pyplot as plt

# optional progress bar
# optional progress bar
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kw):
        _ = kw
# try CUDA
USE_CUDA = False
try:
    from numba import cuda, njit, prange
    try:
        cuda.current_context()
        USE_CUDA = True
    except Exception:
        USE_CUDA = False
except Exception:
    USE_CUDA = False
    USE_CUDA = False

# -----------------------
# Chua parameters (physical)
# from the paper (use their typical experimental values as starting point)
# You can change these to explore parameter-plane fractals.
# -----------------------
default_params = {
    "C1": 10e-9,   # F
    "C2": 100e-9,  # F
    "L": 20e-3,    # H
    "R": 1.74e3,   # Ohm (bifurcation param - we'll scan around ~1.73k-1.77k)
    "R1": 10.0,    # Ohm (small resistor in inductor branch)
    # nonlinear resistor parameters (mS => S/1000)
    "m0": -0.41e-3,  # S
    "m1": -0.76e-3,  # S
    "Bp": 1.7        # V (breakpoint)
}

# -----------------------
# piecewise-linear g(v) (exact formula)
# -----------------------
def g_piecewise(v, m0, m1, Bp):
    return m0 * v + 0.5 * (m1 - m0) * (np.abs(v + Bp) - np.abs(v - Bp))

# For numba: scalar version
from numba import float64
@njit(float64(float64, float64, float64, float64))
def g_piecewise_scalar(v, m0, m1, Bp):
    return m0 * v + 0.5 * (m1 - m0) * (abs(v + Bp) - abs(v - Bp))

# -----------------------
# Chua RHS (physical units)
# C1 dv1/dt = (1/R) (v2 - v1) - g(v1)
# C2 dv2/dt = (1/R) (v1 - v2) + iL
# L diL/dt = -v2 - R1 * iL
# State vector: [v1, v2, iL]
# -----------------------
def chua_rhs(_t, state, params):
    v1, v2, iL = state
    C1 = params["C1"]; C2 = params["C2"]; L = params["L"]; R = params["R"]; R1 = params["R1"]
    m0 = params["m0"]; m1 = params["m1"]; Bp = params["Bp"]
    gv1 = g_piecewise(v1, m0, m1, Bp)
    dv1 = (1.0 / R) * (v2 - v1) - gv1
    dv1 = dv1 / C1
    dv2 = (1.0 / R) * (v1 - v2) + iL
    dv2 = dv2 / C2
    diL = -v2 - R1 * iL
    diL = diL / L
    return np.array([dv1, dv2, diL], dtype=float)

# -----------------------
# RK4 step for scalars (CPU, numba-jitted)
# -----------------------
@njit
def rk4_chua_step_cpu(v1, v2, iL, dt, C1, C2, L, R, R1, m0, m1, Bp):
    # k1
    gv1 = g_piecewise_scalar(v1, m0, m1, Bp)
    k1v1 = ((1.0/R) * (v2 - v1) - gv1) / C1
    k1v2 = ((1.0/R) * (v1 - v2) + iL) / C2
    k1i = (-v2 - R1 * iL) / L

    v1_2 = v1 + 0.5 * dt * k1v1
    v2_2 = v2 + 0.5 * dt * k1v2
    i2_2 = iL + 0.5 * dt * k1i

    gv1 = g_piecewise_scalar(v1_2, m0, m1, Bp)
    k2v1 = ((1.0/R) * (v2_2 - v1_2) - gv1) / C1
    k2v2 = ((1.0/R) * (v1_2 - v2_2) + i2_2) / C2
    k2i = (-v2_2 - R1 * i2_2) / L

    v1_3 = v1 + 0.5 * dt * k2v1
    v2_3 = v2 + 0.5 * dt * k2v2
    i2_3 = iL + 0.5 * dt * k2i

    gv1 = g_piecewise_scalar(v1_3, m0, m1, Bp)
    k3v1 = ((1.0/R) * (v2_3 - v1_3) - gv1) / C1
    k3v2 = ((1.0/R) * (v1_3 - v2_3) + i2_3) / C2
    k3i = (-v2_3 - R1 * i2_3) / L

    v1_4 = v1 + dt * k3v1
    v2_4 = v2 + dt * k3v2
    i2_4 = iL + dt * k3i

    gv1 = g_piecewise_scalar(v1_4, m0, m1, Bp)
    k4v1 = ((1.0/R) * (v2_4 - v1_4) - gv1) / C1
    k4v2 = ((1.0/R) * (v1_4 - v2_4) + i2_4) / C2
    k4i = (-v2_4 - R1 * i2_4) / L

    v1n = v1 + dt * (k1v1 + 2*k2v1 + 2*k3v1 + k4v1) / 6.0
    v2n = v2 + dt * (k1v2 + 2*k2v2 + 2*k3v2 + k4v2) / 6.0
    in_ = iL + dt * (k1i + 2*k2i + 2*k3i + k4i) / 6.0
    return v1n, v2n, in_

# -----------------------
# CUDA device RK4 & g (if GPU available)
# -----------------------
if USE_CUDA:
    import numba.cuda as cuda
    @cuda.jit(device=True)
    def g_piecewise_device(v, m0, m1, Bp):
        # piecewise-linear scalar
        return m0 * v + 0.5 * (m1 - m0) * (abs(v + Bp) - abs(v - Bp))

    @cuda.jit(device=True)
    def rk4_chua_step_device(v1, v2, iL, dt, C1, C2, L, R, R1, m0, m1, Bp):
        gv1 = g_piecewise_device(v1, m0, m1, Bp)
        k1v1 = ((1.0/R) * (v2 - v1) - gv1) / C1
        k1v2 = ((1.0/R) * (v1 - v2) + iL) / C2
        k1i  = (-v2 - R1 * iL) / L

        v1_2 = v1 + 0.5 * dt * k1v1
        v2_2 = v2 + 0.5 * dt * k1v2
        i2_2 = iL + 0.5 * dt * k1i

        gv1 = g_piecewise_device(v1_2, m0, m1, Bp)
        k2v1 = ((1.0/R) * (v2_2 - v1_2) - gv1) / C1
        k2v2 = ((1.0/R) * (v1_2 - v2_2) + i2_2) / C2
        k2i  = (-v2_2 - R1 * i2_2) / L

        v1_3 = v1 + 0.5 * dt * k2v1
        v2_3 = v2 + 0.5 * dt * k2v2
        i2_3 = iL + 0.5 * dt * k2i

        gv1 = g_piecewise_device(v1_3, m0, m1, Bp)
        k3v1 = ((1.0/R) * (v2_3 - v1_3) - gv1) / C1
        k3v2 = ((1.0/R) * (v1_3 - v2_3) + i2_3) / C2
        k3i  = (-v2_3 - R1 * i2_3) / L

        v1_4 = v1 + dt * k3v1
        v2_4 = v2 + dt * k3v2
        i2_4 = iL + dt * k3i

        gv1 = g_piecewise_device(v1_4, m0, m1, Bp)
        k4v1 = ((1.0/R) * (v2_4 - v1_4) - gv1) / C1
        k4v2 = ((1.0/R) * (v1_4 - v2_4) + i2_4) / C2
        k4i  = (-v2_4 - R1 * i2_4) / L

        v1n = v1 + dt * (k1v1 + 2*k2v1 + 2*k3v1 + k4v1) / 6.0
        v2n = v2 + dt * (k1v2 + 2*k2v2 + 2*k3v2 + k4v2) / 6.0
        in_ = iL  + dt * (k1i  + 2*k2i  + 2*k3i  + k4i ) / 6.0
        return v1n, v2n, in_

    # CUDA kernel: one thread per grid point -> compute FTLE estimate
    @cuda.jit
    def ftle_kernel_chua(v1_arr, v2_arr, iL_arr,
                         C1, C2, L, R_val, R1,
                         m0, m1, Bp,
                         dt, steps_per_renorm, renorm_cycles,
                         eps0, out_arr):
        tid = cuda.grid(1)
        N = v1_arr.shape[0]
        if tid >= N:
            return

        # central
        v1 = v1_arr[tid]; v2 = v2_arr[tid]; iL = iL_arr[tid]

        # deterministic perturbation from tid
        p1 = float((tid * 123457) & 0xFFFF) / 65536.0 - 0.5
        p2 = float((tid * 234569) & 0xFFFF) / 65536.0 - 0.5
        p3 = float((tid * 345679) & 0xFFFF) / 65536.0 - 0.5
        norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        if norm == 0.0:
            p1, p2, p3 = 1e-9, 2e-9, -1e-9
            norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        p1 = p1 / norm * eps0
        p2 = p2 / norm * eps0
        p3 = p3 / norm * eps0

        v1p = v1 + p1; v2p = v2 + p2; iLp = iL + p3

        sum_log = 0.0
        total_t = dt * steps_per_renorm * renorm_cycles

        for _cyc in range(renorm_cycles):
            for _s in range(steps_per_renorm):
                v1, v2, iL = rk4_chua_step_device(v1, v2, iL, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
                v1p, v2p, iLp = rk4_chua_step_device(v1p, v2p, iLp, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
            dx = v1p - v1; dy = v2p - v2; dz = iLp - iL
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist <= 1e-20:
                dist = eps0
                dx = eps0; dy = 0.0; dz = 0.0
            sum_log += math.log(dist / eps0)
            inv = eps0 / dist
            v1p = v1 + dx * inv
            v2p = v2 + dy * inv
            iLp = iL + dz * inv

        if total_t <= 0.0:
            out_arr[tid] = 0.0
        else:
            out_arr[tid] = sum_log / total_t

# -----------------------
# CPU FTLE implementation (numba-parallel)
# -----------------------
@njit(parallel=True)
def ftle_cpu_chua(v1_arr, v2_arr, iL_arr,
                  C1, C2, L, R_val, R1,
                  m0, m1, Bp,
                  dt, steps_per_renorm, renorm_cycles,
                  eps0, out_arr):
    N = v1_arr.shape[0]
    for tid in prange(N):
        v1 = v1_arr[tid]; v2 = v2_arr[tid]; iL = iL_arr[tid]
        p1 = float((tid * 123457) & 0xFFFF) / 65536.0 - 0.5
        p2 = float((tid * 234569) & 0xFFFF) / 65536.0 - 0.5
        p3 = float((tid * 345679) & 0xFFFF) / 65536.0 - 0.5
        norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        if norm == 0.0:
            p1, p2, p3 = 1e-9, 2e-9, -1e-9
            norm = math.sqrt(p1*p1 + p2*p2 + p3*p3)
        p1 = p1 / norm * eps0
        p2 = p2 / norm * eps0
        p3 = p3 / norm * eps0

        v1p = v1 + p1; v2p = v2 + p2; iLp = iL + p3

        sum_log = 0.0
        for _cyc in range(renorm_cycles):
            for _s in range(steps_per_renorm):
                v1, v2, iL = rk4_chua_step_cpu(v1, v2, iL, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
                v1p, v2p, iLp = rk4_chua_step_cpu(v1p, v2p, iLp, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
            dx = v1p - v1; dy = v2p - v2; dz = iLp - iL
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist <= 1e-20:
                dist = eps0
                dx = eps0; dy = 0.0; dz = 0.0
            sum_log += math.log(dist / eps0)
            inv = eps0 / dist
            v1p = v1 + dx * inv
            v2p = v2 + dy * inv
            iLp = iL + dz * inv

        total_t = dt * steps_per_renorm * renorm_cycles
        if total_t <= 0.0:
            out_arr[tid] = 0.0
        else:
            out_arr[tid] = sum_log / total_t

# -----------------------
# Driver: build grid and run FTLE on GPU/CPU
# Two common options:
#  - scan initial-condition plane v1_0 vs v2_0 (fix iL0)
#  - scan parameter plane R vs v1_0 (or R vs something)
# This driver supports both modes by letting the caller fill arrays
# -----------------------
def compute_ftle_grid(v1_grid, v2_grid, iL_grid,
                      params,
                      dt=1e-6, steps_per_renorm=10, renorm_cycles=800,
                      eps0=1e-9, use_cuda=USE_CUDA):
    """
    v1_grid, v2_grid, iL_grid: 1D arrays (flattened grid) of same length N
    params: dictionary with keys C1,C2,L,R,R1,m0,m1,Bp
    dt, steps_per_renorm, renorm_cycles: integration control
    returns: ftle array (N), reshape back to (ny,nx) in caller
    """
    N = v1_grid.size
    out = np.empty(N, dtype=np.float64)
    C1 = params["C1"]; C2 = params["C2"]; L = params["L"]; R_val = params["R"]; R1 = params["R1"]
    m0 = params["m0"]; m1 = params["m1"]; Bp = params["Bp"]

    t0 = time.time()
    if use_cuda and USE_CUDA:
        print("Using CUDA GPU FTLE kernel...")
        d_v1 = cuda.to_device(v1_grid)
        d_v2 = cuda.to_device(v2_grid)
        d_i = cuda.to_device(iL_grid)
        d_out = cuda.device_array(N, dtype=np.float64)

        threads = 256
        blocks = (N + threads - 1) // threads
        ftle_kernel_chua[blocks, threads](d_v1, d_v2, d_i,
                                          C1, C2, L, R_val, R1,
                                          m0, m1, Bp,
                                          dt, steps_per_renorm, renorm_cycles,
                                          eps0, d_out)
        d_out.copy_to_host(out)
    else:
        print("Using CPU FTLE (numba njit parallel) ...")
        ftle_cpu_chua(v1_grid, v2_grid, iL_grid,
                      C1, C2, L, R_val, R1,
                      m0, m1, Bp,
                      dt, steps_per_renorm, renorm_cycles,
                      eps0, out)
    t1 = time.time()
    print(f"FTLE grid computed in {t1 - t0:.1f} s for {N} points (dt={dt})")
    return out

# -----------------------
# Utilities: make flattened grids for scanning
# -----------------------
def make_flat_grid_ic(xmin, xmax, ymin, ymax, nx, ny, iL0):
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    v1 = np.empty(nx*ny, dtype=np.float64)
    v2 = np.empty(nx*ny, dtype=np.float64)
    iL = np.empty(nx*ny, dtype=np.float64)
    k = 0
    for j in range(ny):
        for i in range(nx):
            v1[k] = xs[i]
            v2[k] = ys[j]
            iL[k] = iL0
            k += 1
    return xs, ys, v1, v2, iL

def make_flat_grid_param_R(Rmin, Rmax, nx, ny, v1_range, v2_fixed, iL0, _params_template):
    # build grid: R varies along x, initial v1 varies along y -> interesting parameter plane
    Rs = np.linspace(Rmin, Rmax, nx)
    v1s = np.linspace(v1_range[0], v1_range[1], ny)
    v1 = np.empty(nx*ny, dtype=np.float64)
    v2 = np.empty(nx*ny, dtype=np.float64)
    iL = np.empty(nx*ny, dtype=np.float64)
    k = 0
    for j in range(ny):
        for _i in range(nx):
            v1[k] = v1s[j]
            v2[k] = v2_fixed
            iL[k] = iL0
            k += 1
    # We'll pass a single R via params; for per-thread R you'd need a kernel adaptation
    # Instead: call compute_ftle_grid multiple times with different R slices or vectorize kernel - keep it simple
    return Rs, v1s, v1, v2, iL

# -----------------------
# Plotting helpers
# -----------------------
def plot_ftle(xs, ys, grid2d, fname='chua_ftle.png', cmap='turbo', clim=None, dpi=300, title='Chua FTLE map'):
    plt.figure(figsize=(10,8), dpi=100)
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    im = plt.imshow(grid2d, origin='lower', extent=extent, aspect='auto', cmap=cmap)
    if clim is not None:
        im.set_clim(clim)
    plt.colorbar(im, label='FTLE (approx)')
    plt.title(title)
    plt.xlabel('v1_0 or param')
    plt.ylabel('v2_0 or param')
    plt.savefig(fname, dpi=dpi, bbox_inches='tight')
    print("Saved image:", fname)
    plt.close()

# -----------------------
# Trajectory animation utility (compute on CPU, animate with matplotlib -> save via FFmpeg)
# -----------------------
def compute_traj_cpu(ic, params, T, dt):
    nt = int(np.ceil(T / dt))
    arr = np.empty((nt,3), dtype=np.float64)
    v1, v2, iL = ic
    arr[0,:] = np.array([v1, v2, iL])
    for k in range(1, nt):
        v1, v2, iL = rk4_chua_step_cpu(v1, v2, iL, dt,
                                       params["C1"], params["C2"], params["L"],
                                       params["R"], params["R1"],
                                       params["m0"], params["m1"], params["Bp"])
        arr[k,0] = v1; arr[k,1] = v2; arr[k,2] = iL
    return arr

def animate_trajs(traj_list, times, savefile='chua_traj.mp4', elev=30, azim=45, interval=30):
    import mpl_toolkits.mplot3d  # noqa
    from matplotlib import animation
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.hsv(np.linspace(0,1,len(traj_list)))
    lines = []
    pts = []
    for k in range(len(traj_list)):
        line, = ax.plot([], [], [], lw=1.2, color=colors[k])
        pt, = ax.plot([], [], [], 'o', color=colors[k], markersize=4)
        lines.append(line); pts.append(pt)
    all_data = np.vstack(traj_list)
    ax.set_xlim(np.min(all_data[:,0]), np.max(all_data[:,0]))
    ax.set_ylim(np.min(all_data[:,1]), np.max(all_data[:,1]))
    ax.set_zlim(np.min(all_data[:,2]), np.max(all_data[:,2]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('v1'); ax.set_ylabel('v2'); ax.set_zlabel('iL')

    nt = len(times)
    def update(frame):
        for k, tr in enumerate(traj_list):
            idx = frame
            lines[k].set_data(tr[:idx,0], tr[:idx,1])
            lines[k].set_3d_properties(tr[:idx,2])
            pts[k].set_data(tr[idx-1:idx,0], tr[idx-1:idx,1])
            pts[k].set_3d_properties(tr[idx-1:idx,2])
        return lines + pts

    anim = animation.FuncAnimation(fig, update, frames=nt, interval=interval, blit=False)
    anim.save(savefile, writer='ffmpeg', dpi=200)
    print("Saved animation:", savefile)
    plt.close()

# -----------------------
# Example main usage
# -----------------------
if __name__ == "__main__":
    # ---------- user-configurable ----------
    # Grid (initial-condition plane)
    xmin, xmax = -4.0, 4.0   # volts
    ymin, ymax = -4.0, 4.0   # volts
    nx, ny = 1200, 800       # high-res: try 1200x800 (big). Start smaller for testing.
    iL0 = 0.0

    # FTLE integration settings - tune for accuracy / runtime
    # NOTE: dt must be small (Chua circuit is fast). Provided dt ~ 1e-6 is reasonable for physical units.
    dt = 1e-6
    steps_per_renorm = 20
    renorm_cycles = 350      # total_time = dt * steps_per_renorm * renorm_cycles
    eps0 = 1e-9

    params = default_params.copy()
    # optionally change R here or later for parameter scan
    params["R"] = 1.74e3

    use_cuda = True  # try GPU; set False to force CPU (numba parallel)

    # For testing: smaller grid
    test_mode = False
    if test_mode:
        nx, ny = 220, 150
        renorm_cycles = 120
        dt = 2e-6

    # ---------- build grid ----------
    print("Building grid", nx, "x", ny)
    xs, ys, v1_flat, v2_flat, iL_flat = make_flat_grid_ic(xmin, xmax, ymin, ymax, nx, ny, iL0)

    # ---------- compute FTLE ----------
    ftle_flat = compute_ftle_grid(v1_flat, v2_flat, iL_flat, params,
                                  dt=dt, steps_per_renorm=steps_per_renorm,
                                  renorm_cycles=renorm_cycles, eps0=eps0,
                                  use_cuda=use_cuda)

    # ---------- reshape and postprocess ----------
    grid = ftle_flat.reshape((ny, nx))
    # Optional smoothing or normalization for pretty pictures:
    # clip to a reasonable range for coloring
    clim = (-0.5, 1.0)
    grid_vis = np.copy(grid)
    grid_vis = np.clip(grid_vis, clim[0], clim[1])

    # ---------- plotting ----------
    out_name = f"chua_ftle_R{int(params['R'])}_nx{nx}_ny{ny}.png"
    plot_ftle(xs, ys, grid_vis, fname=out_name, cmap='turbo', clim=clim, dpi=300,
              title=f"Chua FTLE map R={params['R']:.0f} Ohm")
    print("Min/Max FTLE:", np.nanmin(grid), np.nanmax(grid))

    # ---------- save a zoomed-in crop for fractal feel ----------
    # pick a zoom region near an interesting place (user can change)
    zx0, zx1 = -1.5, -0.5
    zy0, zy1 = -0.5, 0.5
    ix0 = int((zx0 - xmin) / (xmax - xmin) * (nx-1))
    ix1 = int((zx1 - xmin) / (xmax - xmin) * (nx-1))
    iy0 = int((zy0 - ymin) / (ymax - ymin) * (ny-1))
    iy1 = int((zy1 - ymin) / (ymax - ymin) * (ny-1))
    crop = grid_vis[iy0:iy1, ix0:ix1]
    plt.figure(figsize=(8,6))
    plt.imshow(crop, origin='lower', extent=(zx0,zx1,zy0,zy1), aspect='auto', cmap='turbo')
    plt.colorbar(label='FTLE')
    plt.title('Zoom crop')
    plt.savefig('chua_ftle_zoom.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved zoom image chua_ftle_zoom.png")

    # ---------- animations for a handful of ICs (choose some points that map shows interesting) ----------
    sample_ics = [
        (-1.0, 0.0, 0.0),
        (-0.8, 0.2, 0.0),
        (0.5, -0.9, 0.0)
    ]
    T = 0.05   # seconds (short trajectory; increase for longer)
    dt_traj = 1e-6
    trajs = []
    times = np.linspace(0, T, int(np.ceil(T/dt_traj)))
    for ic in sample_ics:
        arr = compute_traj_cpu(ic, params, T, dt_traj)
        trajs.append(arr)
    animate_trajs(trajs, times, savefile='chua_trajs.mp4', elev=25, azim=60, interval=20)
