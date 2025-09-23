"""
Poincaré section for canonical Chua.
Section plane y = 0, crossing with dy/dt < 0.
"""
import numpy as np
import matplotlib.pyplot as plt
from canonical_chua import ChuaParams, integrate, chua_rhs


def compute_poincare(points: np.ndarray, dt: float, p: ChuaParams):
    # Detect sign change in y around 0 with negative slope
    xs = []
    zs = []
    for k in range(1, len(points)):
        y_prev = points[k-1, 1]
        y_curr = points[k, 1]
        if y_prev > 0.0 and y_curr <= 0.0:
            # linear interpolate crossing
            a = y_prev / (y_prev - y_curr + 1e-15)
            cross = points[k-1] + a * (points[k] - points[k-1])
            # check dy/dt < 0
            dydt = chua_rhs(0.0, cross, p)[1]
            if dydt < 0:
                xs.append(cross[0])
                zs.append(cross[2])
    return np.array(xs), np.array(zs)


def main():
    p = ChuaParams()
    x0 = np.array([0.1, 0.0, 0.0])
    T = 2000.0
    dt = 0.01
    _, traj = integrate(x0, T, dt, p)
    burn = int(0.2 * len(traj))
    traj = traj[burn:]
    X, Z = compute_poincare(traj, dt, p)

    plt.figure(figsize=(6, 6))
    plt.scatter(X, Z, s=2, alpha=0.7)
    plt.xlabel('x (at y=0-)')
    plt.ylabel('z (at y=0-)')
    plt.title('Poincaré section (y=0, dy/dt<0)')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_poincare_y0.png', dpi=220)
    plt.close()


if __name__ == '__main__':
    main()
