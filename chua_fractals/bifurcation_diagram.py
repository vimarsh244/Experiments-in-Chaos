"""
Bifurcation diagram for the canonical Chua circuit.

Approach: For each parameter value, integrate and collect Poincaré-section
intersections (y=0 with dy/dt<0). Plot parameter vs. x at intersections.
This reveals period-doubling, chaos windows, etc.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

from canonical_chua import ChuaParams, rk4_step, chua_rhs


def poincare_crossings(x0: np.ndarray, p: ChuaParams, dt: float,
                        T_total: float, burn_frac: float = 0.3,
                        max_keep: int | None = 80) -> np.ndarray:
    """Stream integration and collect Poincaré points (y=0, dy/dt<0).
    Returns array of x-values at crossings (after burn-in), possibly truncated to last max_keep.
    """
    n_total = int(T_total / dt)
    n_burn = int(burn_frac * n_total)

    s_prev = np.array(x0, dtype=float)
    # run burn-in
    for _ in range(n_burn):
        s_prev = rk4_step(s_prev, dt, p)

    xs = []
    s = s_prev.copy()
    for _ in range(n_total - n_burn):
        s_next = rk4_step(s, dt, p)
        y_prev, y_curr = s[1], s_next[1]
        if y_prev > 0.0 and y_curr <= 0.0:
            # linear interpolation to plane
            denom = (y_prev - y_curr) if (y_prev - y_curr) != 0 else 1e-15
            a = y_prev / denom
            cross = s + a * (s_next - s)
            dydt = chua_rhs(0.0, cross, p)[1]
            if dydt < 0:  # ensure consistent direction
                xs.append(float(cross[0]))
        s = s_next

    if len(xs) == 0:
        return np.array([])
    if max_keep is not None and len(xs) > max_keep:
        xs = xs[-max_keep:]
    return np.array(xs)


def sweep_and_plot(param_name: str = 'alpha', p_base: ChuaParams | None = None,
                   p_min: float = 8.0, p_max: float = 18.0, n_params: int = 320,
                   x0: np.ndarray | None = None, dt: float = 0.01, T_total: float = 1500.0,
                   burn_frac: float = 0.3, max_keep: int = 80, out_path: str | None = None):
    if p_base is None:
        p_base = ChuaParams()
    if x0 is None:
        x0 = np.array([0.1, 0.0, 0.0])

    params = np.linspace(p_min, p_max, n_params)
    P = []
    X = []

    for val in tqdm(params, desc=f'Sweeping {param_name}'):
        p = ChuaParams(**{**p_base.__dict__, param_name: float(val)})
        xs = poincare_crossings(x0, p, dt, T_total, burn_frac=burn_frac, max_keep=max_keep)
        if xs.size:
            P.append(np.full(xs.shape, val))
            X.append(xs)
        else:
            # ensure parameter appears even if no crossings
            continue

    if len(P) == 0:
        print('No Poincaré crossings found. Consider increasing T_total or changing ranges.')
        return

    P = np.concatenate(P)
    X = np.concatenate(X)

    plt.figure(figsize=(10, 6))
    plt.scatter(P, X, s=1, c='black')
    plt.xlabel(param_name)
    plt.ylabel('x at Poincaré (y=0, dy/dt<0)')
    plt.title(f'Chua bifurcation diagram ({param_name}-sweep)')
    plt.tight_layout()

    if out_path is None:
        out_path = f'chua_fractals/outputs/chua_bifurcation_{param_name}.png'
    plt.savefig(out_path, dpi=220)
    plt.close()
    print('Saved:', out_path)


def main():
    # Configure sweep here
    # Examples:
    # 1) alpha sweep (default canonical chaos near ~15.6)
    sweep_and_plot(param_name='alpha', p_min=8.0, p_max=18.0, n_params=320,
                   dt=0.01, T_total=1200.0, burn_frac=0.4, max_keep=80)

    # 2) uncomment to sweep m0 (can also expose via argparse if desired)
    # sweep_and_plot(param_name='m0', p_min=-1.3, p_max=-0.6, n_params=320,
    #                dt=0.01, T_total=1200.0, burn_frac=0.4, max_keep=80)


if __name__ == '__main__':
    main()
