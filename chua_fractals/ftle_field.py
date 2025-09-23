"""
FTLE field for canonical Chua using finite-difference Jacobian of flow map.
This is CPU reference (parallelization left to user with numba/prange if desired).
"""
import numpy as np
import matplotlib.pyplot as plt
from canonical_chua import ChuaParams, jacobian_fd, ftle_from_jacobian


def ftle_field_on_grid(x_range, y_range, nx, ny, z0, T, dt, p: ChuaParams):
    xs = np.linspace(*x_range, nx)
    ys = np.linspace(*y_range, ny)
    grid = np.empty((ny, nx), dtype=float)
    for j, y0 in enumerate(ys):
        for i, x0 in enumerate(xs):
            J = jacobian_fd(np.array([x0, y0, z0]), T, dt, p, eps=1e-6)
            grid[j, i] = ftle_from_jacobian(J, T)
    return xs, ys, grid


def main():
    p = ChuaParams()
    nx, ny = 180, 120  # finite-diff Jacobian is expensive
    x_range = (-3.0, 3.0)
    y_range = (-1.5, 1.5)
    z0 = 0.0
    T = 5.0   # finite-time horizon
    dt = 0.01

    xs, ys, grid = ftle_field_on_grid(x_range, y_range, nx, ny, z0, T, dt, p)

    plt.figure(figsize=(10, 6))
    im = plt.imshow(grid, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                    aspect='auto', cmap='turbo')
    plt.colorbar(im, label='FTLE')
    plt.xlabel('x0'); plt.ylabel('y0 (z0=0)')
    plt.title(f'Chua FTLE field (T={T})')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_ftle.png', dpi=220)
    plt.close()


if __name__ == '__main__':
    main()
