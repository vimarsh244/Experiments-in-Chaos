"""
Escape-time (transient chaos) plot for canonical Chua.
Color by time to escape a bounding box around the double-scroll.
"""
import numpy as np
import matplotlib.pyplot as plt
from canonical_chua import ChuaParams, rk4_step


def escape_time_for_ic(ic, p: ChuaParams, dt: float, Tmax: float,
                       box = (-4, 4, -2, 2, -5, 5)):
    x, y, z = ic
    nmax = int(Tmax / dt)
    for k in range(nmax):
        if not (box[0] <= x <= box[1] and box[2] <= y <= box[3] and box[4] <= z <= box[5]):
            return k * dt
        state = np.array([x, y, z])
        state = rk4_step(state, dt, p)
        x, y, z = state
    return Tmax


def main():
    p = ChuaParams()
    nx, ny = 600, 400
    x_range = (-3.0, 3.0)
    y_range = (-1.2, 1.2)
    z0 = 0.0
    dt = 0.01
    Tmax = 200.0

    xs = np.linspace(*x_range, nx)
    ys = np.linspace(*y_range, ny)
    grid = np.empty((ny, nx), dtype=float)

    for j, y0 in enumerate(ys):
        for i, x0 in enumerate(xs):
            grid[j, i] = escape_time_for_ic((x0, y0, z0), p, dt, Tmax)

    # log scale for contrast
    G = np.log10(np.maximum(grid, 1e-6))
    plt.figure(figsize=(10, 6))
    im = plt.imshow(G, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                    aspect='auto', cmap='turbo')
    plt.colorbar(im, label='log10(escape time)')
    plt.xlabel('x0'); plt.ylabel('y0 (z0=0)')
    plt.title('Chua escape-time plot')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_escape_time.png', dpi=220)
    plt.close()


if __name__ == '__main__':
    main()
