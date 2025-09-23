"""
Basin-of-attraction plot for a multistable Chua setup.
Here we create two coexisting attractors by tweaking parameters slightly
and classify by final location proximity.
"""
import numpy as np
import matplotlib.pyplot as plt
from canonical_chua import ChuaParams, integrate


def classify_final(state: np.ndarray, attractors: list[np.ndarray]) -> int:
    d = [np.linalg.norm(state - a) for a in attractors]
    return int(np.argmin(d))


def main():
    # Parameters known to yield multistability can be system-dependent.
    # These are illustrative; adjust as needed to find two attractors.
    p = ChuaParams(alpha=9.0, beta=14.286, m0=-1.143, m1=-0.714)

    nx, ny = 500, 400
    x_range = (-2.5, 2.5)
    y_range = (-1.5, 1.5)
    z0 = 0.0
    dt = 0.01
    Tfinal = 1500.0

    xs = np.linspace(*x_range, nx)
    ys = np.linspace(*y_range, ny)

    # Roughly estimate two attractor representatives by long runs from seeds
    seeds = [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])]
    reps = []
    for s in seeds:
        _, states = integrate(s, Tfinal, dt, p)
        reps.append(np.mean(states[int(0.8 * len(states)) :], axis=0))

    grid = np.empty((ny, nx), dtype=int)
    for j, y0 in enumerate(ys):
        for i, x0 in enumerate(xs):
            _, states = integrate(np.array([x0, y0, z0]), Tfinal, dt, p)
            final = np.mean(states[int(0.8 * len(states)) :], axis=0)
            grid[j, i] = classify_final(final, reps)

    plt.figure(figsize=(10, 6))
    cmap = plt.get_cmap('tab10', len(seeds))
    im = plt.imshow(grid, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                    aspect='auto', cmap=cmap)
    cbar = plt.colorbar(im, ticks=range(len(seeds)))
    cbar.set_label('Attractor ID')
    plt.xlabel('x0'); plt.ylabel('y0 (z0=0)')
    plt.title('Chua basin of attraction (illustrative)')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_basin.png', dpi=220)
    plt.close()


if __name__ == '__main__':
    main()
