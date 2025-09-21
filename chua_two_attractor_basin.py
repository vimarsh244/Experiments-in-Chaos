"""
chua_two_attractor_basins.py

Produces basin-of-attraction fractals for Chua's circuit (two attractors).
GPU-accelerated integration via numba.cuda if available; CPU numba-parallel fallback otherwise.

Requirements:
  pip install numpy matplotlib numba tqdm

If you want to save MP4 animations, have ffmpeg on PATH (you said you have it).
"""
import numpy as np
import math, time, os
import matplotlib.pyplot as plt

# optional progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **kw: x

# try to import numba.cuda
USE_CUDA = False
try:
    import numba
    from numba import njit, prange
    from numba import cuda
    try:
        cuda.current_context()
        USE_CUDA = True
    except Exception:
        USE_CUDA = False
except Exception:
    USE_CUDA = False

# -------------------------
# Chua params (default)
# -------------------------
params = {
    "C1": 10e-9,
    "C2": 100e-9,
    "L": 20e-3,
    "R": 1.74e3,
    "R1": 10.0,
    "m0": -0.41e-3,
    "m1": -0.76e-3,
    "Bp": 1.7
}

# -------------------------
# RK4 for Chua: CPU (numba) and device (CUDA) versions
# -------------------------
@njit
def g_piecewise_scalar(v, m0, m1, Bp):
    return m0 * v + 0.5 * (m1 - m0) * (abs(v + Bp) - abs(v - Bp))

@njit
def rk4_chua_step_cpu(v1, v2, iL, dt, C1, C2, L, R, R1, m0, m1, Bp):
    gv1 = g_piecewise_scalar(v1, m0, m1, Bp)
    k1v1 = ((1.0/R) * (v2 - v1) - gv1) / C1
    k1v2 = ((1.0/R) * (v1 - v2) + iL) / C2
    k1i  = (-v2 - R1 * iL) / L

    v1_2 = v1 + 0.5 * dt * k1v1
    v2_2 = v2 + 0.5 * dt * k1v2
    i2_2 = iL + 0.5 * dt * k1i

    gv1 = g_piecewise_scalar(v1_2, m0, m1, Bp)
    k2v1 = ((1.0/R) * (v2_2 - v1_2) - gv1) / C1
    k2v2 = ((1.0/R) * (v1_2 - v2_2) + i2_2) / C2
    k2i  = (-v2_2 - R1 * i2_2) / L

    v1_3 = v1 + 0.5 * dt * k2v1
    v2_3 = v2 + 0.5 * dt * k2v2
    i2_3 = iL + 0.5 * dt * k2i

    gv1 = g_piecewise_scalar(v1_3, m0, m1, Bp)
    k3v1 = ((1.0/R) * (v2_3 - v1_3) - gv1) / C1
    k3v2 = ((1.0/R) * (v1_3 - v2_3) + i2_3) / C2
    k3i  = (-v2_3 - R1 * i2_3) / L

    v1_4 = v1 + dt * k3v1
    v2_4 = v2 + dt * k3v2
    i2_4 = iL + dt * k3i

    gv1 = g_piecewise_scalar(v1_4, m0, m1, Bp)
    k4v1 = ((1.0/R) * (v2_4 - v1_4) - gv1) / C1
    k4v2 = ((1.0/R) * (v1_4 - v2_4) + i2_4) / C2
    k4i  = (-v2_4 - R1 * i2_4) / L

    v1n = v1 + dt * (k1v1 + 2*k2v1 + 2*k3v1 + k4v1) / 6.0
    v2n = v2 + dt * (k1v2 + 2*k2v2 + 2*k3v2 + k4v2) / 6.0
    in_ = iL + dt * (k1i + 2*k2i + 2*k3i + k4i) / 6.0
    return v1n, v2n, in_

if USE_CUDA:
    @cuda.jit(device=True)
    def g_piecewise_device(v, m0, m1, Bp):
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
        in_ = iL + dt * (k1i + 2*k2i + 2*k3i + k4i) / 6.0
        return v1n, v2n, in_

# -------------------------
# CUDA kernel: integrate each IC and output final state
# -------------------------
if USE_CUDA:
    @cuda.jit
    def final_state_kernel_chua(v1_arr, v2_arr, iL_arr,
                                C1, C2, L, R_val, R1,
                                m0, m1, Bp,
                                dt, steps_total,
                                out_v1, out_v2, out_i):
        tid = cuda.grid(1)
        N = v1_arr.shape[0]
        if tid >= N:
            return
        v1 = v1_arr[tid]; v2 = v2_arr[tid]; iL = iL_arr[tid]
        # RNG-like deterministic perturb: ensure reproducible tiny differences if wanted
        # integrate steps_total RK4 steps
        for s in range(steps_total):
            v1, v2, iL = rk4_chua_step_device(v1, v2, iL, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
        out_v1[tid] = v1
        out_v2[tid] = v2
        out_i[tid] = iL

# -------------------------
# CPU batch integrator returning final states (numba-parallel)
# -------------------------
@njit(parallel=True)
def final_state_cpu_chua(v1_arr, v2_arr, iL_arr,
                         C1, C2, L, R_val, R1,
                         m0, m1, Bp,
                         dt, steps_total,
                         out_v1, out_v2, out_i):
    N = v1_arr.shape[0]
    for tid in prange(N):
        v1 = v1_arr[tid]; v2 = v2_arr[tid]; iL = iL_arr[tid]
        for s in range(steps_total):
            v1, v2, iL = rk4_chua_step_cpu(v1, v2, iL, dt, C1, C2, L, R_val, R1, m0, m1, Bp)
        out_v1[tid] = v1
        out_v2[tid] = v2
        out_i[tid] = iL

# -------------------------
# helper: build flat grid on (v1_0, v2_0)
# -------------------------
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

# -------------------------
# simple deterministic k-means (k=2) in numpy (repeatable)
# -------------------------
def kmeans2(points, maxiter=200, tol=1e-9):
    # points: (N, d)
    N, d = points.shape
    # deterministic init: pick two distant points: min and max along first principal axis
    # compute simple PCA direction via covariance
    mean = points.mean(axis=0)
    Xc = points - mean
    cov = np.dot(Xc.T, Xc) / (N - 1 + 1e-12)
    # safe eigen via numpy
    w, v = np.linalg.eigh(cov)
    pc = v[:, np.argmax(w)]
    proj = Xc.dot(pc)
    i_min = np.argmin(proj)
    i_max = np.argmax(proj)
    c1 = points[i_min].copy()
    c2 = points[i_max].copy()
    labels = np.zeros(N, dtype=np.int32)
    for it in range(maxiter):
        # assign
        d1 = np.sum((points - c1)**2, axis=1)
        d2 = np.sum((points - c2)**2, axis=1)
        new_labels = (d2 < d1).astype(np.int32)  # 0->c1, 1->c2
        # recompute centers
        if new_labels.sum() == 0 or new_labels.sum() == N:
            break
        c1_new = points[new_labels==0].mean(axis=0)
        c2_new = points[new_labels==1].mean(axis=0)
        shift = np.linalg.norm(c1_new - c1) + np.linalg.norm(c2_new - c2)
        c1, c2 = c1_new, c2_new
        labels = new_labels
        if shift < tol:
            break
    # return labels (0/1) and centers
    return labels, np.vstack((c1,c2))

# -------------------------
# main driver to compute basin map
# -------------------------
def compute_basin_map(params,
                      xmin=-4.0, xmax=4.0, ymin=-4.0, ymax=4.0, nx=1200, ny=800,
                      iL0=0.0,
                      dt=1e-6, total_time=0.02,
                      use_cuda=USE_CUDA):
    """
    returns xs, ys, labels_2d, centers
    """
    steps_total = int(np.ceil(total_time / dt))
    N = nx * ny
    print(f"Grid {nx}x{ny} => {N} points. Steps per traj = {steps_total}")
    xs, ys, v1_flat, v2_flat, iL_flat = make_flat_grid_ic(xmin,xmax,ymin,ymax,nx,ny,iL0)
    out_v1 = np.empty(N, dtype=np.float64)
    out_v2 = np.empty(N, dtype=np.float64)
    out_i  = np.empty(N, dtype=np.float64)

    t0 = time.time()
    if use_cuda and USE_CUDA:
        print("Running GPU integration...")
        d_v1 = cuda.to_device(v1_flat)
        d_v2 = cuda.to_device(v2_flat)
        d_i  = cuda.to_device(iL_flat)
        d_out_v1 = cuda.device_array(N, dtype=np.float64)
        d_out_v2 = cuda.device_array(N, dtype=np.float64)
        d_out_i  = cuda.device_array(N, dtype=np.float64)
        threads = 256
        blocks = (N + threads - 1) // threads
        final_state_kernel_chua[blocks, threads](d_v1, d_v2, d_i,
                                                 params["C1"], params["C2"], params["L"],
                                                 params["R"], params["R1"],
                                                 params["m0"], params["m1"], params["Bp"],
                                                 dt, steps_total,
                                                 d_out_v1, d_out_v2, d_out_i)
        d_out_v1.copy_to_host(out_v1)
        d_out_v2.copy_to_host(out_v2)
        d_out_i.copy_to_host(out_i)
    else:
        print("Running CPU integration (numba parallel)...")
        final_state_cpu_chua(v1_flat, v2_flat, iL_flat,
                             params["C1"], params["C2"], params["L"],
                             params["R"], params["R1"],
                             params["m0"], params["m1"], params["Bp"],
                             dt, steps_total,
                             out_v1, out_v2, out_i)
    t1 = time.time()
    print(f"Integration done in {t1-t0:.1f}s")

    # cluster final states into 2 attractors
    pts = np.vstack((out_v1, out_v2, out_i)).T
    labels, centers = kmeans2(pts)
    labels2d = labels.reshape((ny, nx))

    return xs, ys, labels2d, centers, pts

# -------------------------
# nice plotting: color basins with shading by distance-to-center and optional smoothing
# -------------------------
from scipy.ndimage import gaussian_filter  # scipy used for smoothing (install scipy if absent)

def plot_basin(xs, ys, labels2d, centers, fname='chua_basin.png', cmap='hsv', smoothing=0.0, shade=True):
    arr = labels2d.astype(np.float64)
    if smoothing and smoothing > 0.0:
        arr = gaussian_filter(arr, sigma=smoothing)  # softening boundary
    ny, nx = arr.shape
    extent = (xs[0], xs[-1], ys[0], ys[-1])

    # create RGB image: base color by label, but add subtle shading by distance to center to get texture
    img = np.zeros((ny, nx, 3), dtype=np.float32)
    # palette: two pleasing colors
    pal = np.array([[0.12,0.2,0.8], [0.9,0.3,0.1]])  # blue / orange
    img[..., :] = pal[0] * (1.0 - arr[..., None]) + pal[1] * (arr[..., None])

    # shading: compute distance map to nearest center per grid cell (approx) for texture
    # We'll compute centers in v1,v2 projection and evaluate distance for each pixel
    v1_coords = np.linspace(xs[0], xs[-1], nx)
    v2_coords = np.linspace(ys[0], ys[-1], ny)
    X,Y = np.meshgrid(v1_coords, v2_coords)
    c0 = centers[0,:2]; c1 = centers[1,:2]
    d0 = np.sqrt((X-c0[0])**2 + (Y-c0[1])**2)
    d1 = np.sqrt((X-c1[0])**2 + (Y-c1[1])**2)
    # normalized shading factor (0..1)
    shade_map = (d0 - d0.min()) / (d0.max() - d0.min() + 1e-12)
    shade_map = 0.5 + 0.5 * (1 - np.exp(-shade_map*3.0))  # contrast curve

    if shade:
        for k in range(3):
            img[...,k] = img[...,k] * (0.6 + 0.4*shade_map)

    # optionally increase contrast
    img = np.clip(img, 0.0, 1.0)

    plt.figure(figsize=(10,7), dpi=200)
    plt.imshow(img, origin='lower', extent=extent, aspect='auto')
    plt.title('Chua basin of attraction (two attractors)')
    plt.xlabel('v1_0'); plt.ylabel('v2_0')
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved", fname)

# -------------------------
# Example main block
# -------------------------
if __name__ == "__main__":
    # USER TUNABLE
    xmin, xmax = -3.0, 3.0
    ymin, ymax = -3.0, 3.0
    nx, ny = 1200, 800           # large high-res image
    iL0 = 0.0
    dt = 1e-6
    total_time = 0.03           # seconds; increase to ensure convergence to attractor
    use_cuda = True             # set False to force CPU path
    smoothing = 0.8             # gaussian smoothing sigma; 0 for crisp boundaries
    shade = True

    # optionally tune params before running
    myparams = params.copy()
    myparams["R"] = 1.74e3

    # run
    xs, ys, labels2d, centers, pts = compute_basin_map(myparams,
                                                       xmin,xmax,ymin,ymax,
                                                       nx,ny,iL0,
                                                       dt,total_time,
                                                       use_cuda=use_cuda)

    print("Cluster centers (v1,v2,iL):\n", centers)
    plot_basin(xs, ys, labels2d, centers, fname='chua_basin.png', smoothing=smoothing, shade=shade)

    # save zoom crop for fractal detail (user can edit region)
    zx0,zx1 = -1.2, -0.6
    zy0,zy1 = -0.2, 0.4
    ix0 = int((zx0 - xmin) / (xmax - xmin) * (nx-1))
    ix1 = int((zx1 - xmin) / (xmax - xmin) * (nx-1))
    iy0 = int((zy0 - ymin) / (ymax - ymin) * (ny-1))
    iy1 = int((zy1 - ymin) / (ymax - ymin) * (ny-1))
    img = plt.imread('chua_basin.png')
    crop = img[iy0:iy1, ix0:ix1, :]
    plt.imsave('chua_basin_zoom.png', crop)
    print("Saved chua_basin_zoom.png")

    # optional: pick a couple of points near the boundary and save small trajectory animations (CPU compute)
    # (left as exercise — can add if you want)
    pts_to_sim = [(-0.95, 0.15), (-0.9, 0.15)]
    import matplotlib.animation as animation
    from mpl_toolkits.mplot3d import Axes3D
    def chua_rhs(state, params):
        v1, v2, iL = state
        C1, C2, L, R_val, R1, m0, m1, Bp = (params["C1"], params["C2"], params["L"],
                                           params["R"], params["R1"],
                                           params["m0"], params["m1"], params["Bp"])
        gv1 = g_piecewise_scalar(v1, m0, m1, Bp)
        dv1dt = ((1.0/R_val) * (v2 - v1) - gv1) / C1
        dv2dt = ((1.0/R_val) * (v1 - v2) + iL) / C2
        diLdt  = (-v2 - R1 * iL) / L
        return np.array([dv1dt, dv2dt, diLdt])
    def compute_trajectory(ic, T=0.1, dt=1e-5, params=params):
        steps = int(np.ceil(T/dt))
        traj = np.empty((steps, 3), dtype=np.float64)
        traj[0,:] = np.array(ic)
        for s in range(1, steps):
            traj[s,:] = rk4_chua_step_cpu(traj[s-1,0], traj[s-1,1], traj[s-1,2],
                                          dt,
                                          params["C1"], params["C2"], params["L"],
                                          params["R"], params["R1"],
                                          params["m0"], params["m1"], params["Bp"])
        times = np.linspace(0, T, steps)
        return times, traj
    def animate_3d(traj, times, savefile=None, elev=30,
                     azim=30, interval=30):
          fig = plt.figure(figsize=(8,6))
          ax = fig.add_subplot(111, projection='3d')
          ax.set_xlabel('v1'); ax.set_ylabel('v2'); ax.set_zlabel('iL')
          ax.set_title('Chua trajectory')
          line, = ax.plot([], [], [], lw=1)
          point, = ax.plot([], [], [], 'o', color='red')
    
          def init():
                line.set_data([], [])
                line.set_3d_properties([])
                point.set_data([], [])
                point.set_3d_properties([])
                return line, point
    
          def update(num):
                line.set_data(traj[:num,0], traj[:num,1])
                line.set_3d_properties(traj[:num,2])
                point.set_data(traj[num-1:num,0], traj[num-1:num,1])
                point.set_3d_properties(traj[num-1:num,2])
                ax.view_init(elev=elev, azim=azim + 0.5*num)
                return line, point
    
          ani = animation.FuncAnimation(fig, update, frames=len(times),
                                          init_func=init, blit=True,
                                          interval=interval)
          if savefile:
                ani.save(savefile, writer='ffmpeg', fps=30)
                print("Saved animation", savefile)
          else:
                plt.show()
          plt.close()
          return ani
    for idx, (v1_0, v2_0) in enumerate(pts_to_sim):
        ic = (v1_0, v2_0, iL0)
        print(f"Computing trajectory for IC {ic}")
        times, traj = compute_trajectory(ic, T=0.1, dt=1e-5, params=myparams)
        fname = f'chua_traj_{idx}.mp4'
        animate_3d(traj, times, savefile=fname, elev=30, azim=30, interval=30)
        # also save 2D projection
        plt.figure(figsize=(8,6))
        plt.plot(traj[:,0], traj[:,1], lw=1)
        plt.xlabel('v1'); plt.ylabel('v2')
        plt.title(f'Chua trajectory projection (IC={ic})')
        plt.grid()
        plt.axis('equal')
        plt.savefig(f'chua_traj_{idx}_v1v2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved", f'chua_traj_{idx}_v1v2.png')
    print("All done.")

