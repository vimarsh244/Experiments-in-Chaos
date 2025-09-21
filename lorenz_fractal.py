# lorenz_fractal.py
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ----------------------
# Lorenz system (single) and coupled pair
# ----------------------
def lorenz(t, state, sigma, rho, beta):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]

def coupled_lorenz(t, state, sigma, rho1, rho2, beta, k):
    # state = [x1,y1,z1, x2,y2,z2]
    x1,y1,z1, x2,y2,z2 = state
    dx1 = sigma*(y1-x1) + k*(x2-x1)
    dy1 = x1*(rho1 - z1) - y1
    dz1 = x1*y1 - beta*z1
    dx2 = sigma*(y2-x2) + k*(x1-x2)
    dy2 = x2*(rho2 - z2) - y2
    dz2 = x2*y2 - beta*z2
    return [dx1,dy1,dz1, dx2,dy2,dz2]

# ----------------------
# LLE estimate (Benettin-style) for a given initial cond.
# We'll integrate two nearby trajectories, renormalize separation periodically,
# accumulate log growth rates, return mean growth => approx LLE.
# ----------------------
def estimate_lyap(ode_fun, state0, params, dt=0.01, T=50.0, eps0=1e-8, renorm_interval=0.1):
    t0 = 0.0
    tmax = T
    # central and perturbed initial states
    x0 = np.array(state0, dtype=float)
    # small random perturbation
    d0 = np.random.randn(x0.size)
    d0 = d0 / np.linalg.norm(d0) * eps0
    x1 = x0.copy()
    x2 = x0 + d0
    total_steps = int(np.ceil(tmax / renorm_interval))
    sum_log = 0.0
    t = t0
    for i in range(total_steps):
        t_span = (t, min(t+renorm_interval, tmax))
        sol1 = solve_ivp(lambda t,y: ode_fun(t,y,*params), t_span, x1, rtol=1e-8, atol=1e-10)
        sol2 = solve_ivp(lambda t,y: ode_fun(t,y,*params), t_span, x2, rtol=1e-8, atol=1e-10)
        x1 = sol1.y[:, -1]
        x2 = sol2.y[:, -1]
        d = x2 - x1
        dist = np.linalg.norm(d)
        if dist == 0:
            # no separation -> add very negative
            sum_log += -50.0
            d = np.random.randn(x0.size) * eps0
            dist = np.linalg.norm(d)
        # renormalize to eps0
        sum_log += np.log(dist / eps0)
        d = (d / dist) * eps0
        x2 = x1 + d
        t = t_span[1]
    lyap = sum_log / (tmax / renorm_interval * renorm_interval)  # divide by total time
    return lyap

# ----------------------
# Build a grid over initial conditions (x0,y0) for single Lorenz
# ----------------------
def make_grid_single(nx=300, ny=300, xlim=(-20,20), ylim=(-20,20), z0=25.0,
                     sigma=10.0, rho=28.0, beta=8/3, T=40.0):
    xs = np.linspace(xlim[0], xlim[1], nx)
    ys = np.linspace(ylim[0], ylim[1], ny)
    grid = np.zeros((ny, nx))
    params = (sigma, rho, beta)
    # loop (slow if high res)
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            state0 = [x0, y0, z0]
            # discard transient by integrating a bit first
            _ = solve_ivp(lambda t,y: lorenz(t,y,sigma,rho,beta), (0,5.0), state0, rtol=1e-8, atol=1e-10)
            st = _ .y[:,-1]
            lyap = estimate_lyap(lorenz, st, params, T=T)
            grid[i,j] = lyap
        print(f"row {i+1}/{ny} done")
    return xs, ys, grid

# ----------------------
# Plot helper
# ----------------------
def plot_lyap_map(xs, ys, grid, cmap='plasma', clim=None, title="Lyapunov map"):
    plt.figure(figsize=(6,5))
    im = plt.imshow(grid, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]), aspect='auto')
    plt.colorbar(im, label='Approx LLE')
    plt.title(title)
    plt.xlabel('x0'); plt.ylabel('y0')
    if clim is not None:
        im.set_clim(clim)
    plt.tight_layout()
    plt.show()

# ----------------------
# Example usage (single Lorenz)
# ----------------------
if __name__ == "__main__":
    # small resolution example for quick test
    xs, ys, grid = make_grid_single(nx=120, ny=80, xlim=(-20,20), ylim=(-20,20),
                                    z0=25.0, sigma=10.0, rho=28.0, beta=8/3, T=30.0)
    plot_lyap_map(xs, ys, grid, title="Lorenz LLE (approx) over initial conditions")
