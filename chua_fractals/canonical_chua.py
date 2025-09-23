"""
Canonical (dimensionless) Chua's circuit model and utilities.

x' = alpha * (y - x - f(x))
y' = x - y + z
z' = -beta * y

f(x) = m1*x + 0.5*(m0 - m1)*(|x+1| - |x-1|)

Default params give double-scroll.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class ChuaParams:
    alpha: float = 15.6
    beta: float = 28.0
    m0: float = -1.143
    m1: float = -0.714


def f_nonlinear(x: float | np.ndarray, m0: float, m1: float) -> float | np.ndarray:
    return m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1.0) - np.abs(x - 1.0))


def chua_rhs(t: float, state: np.ndarray, p: ChuaParams) -> np.ndarray:
    x, y, z = state
    fx = f_nonlinear(x, p.m0, p.m1)
    dx = p.alpha * (y - x - fx)
    dy = x - y + z
    dz = -p.beta * y
    return np.array([dx, dy, dz], dtype=float)


def rk4_step(state: np.ndarray, dt: float, p: ChuaParams) -> np.ndarray:
    k1 = chua_rhs(0.0, state, p)
    k2 = chua_rhs(0.0, state + 0.5 * dt * k1, p)
    k3 = chua_rhs(0.0, state + 0.5 * dt * k2, p)
    k4 = chua_rhs(0.0, state + dt * k3, p)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(state0: np.ndarray, T: float, dt: float, p: ChuaParams) -> tuple[np.ndarray, np.ndarray]:
    n = int(np.ceil(T / dt))
    states = np.empty((n, 3), dtype=float)
    t = np.linspace(0.0, (n - 1) * dt, n)
    s = np.array(state0, dtype=float)
    states[0] = s
    for k in range(1, n):
        s = rk4_step(s, dt, p)
        states[k] = s
    return t, states


def jacobian_fd(state0: np.ndarray, T: float, dt: float, p: ChuaParams, eps: float = 1e-6) -> np.ndarray:
    """Finite-difference approximation of flow map Jacobian Dphi at state0 over horizon T."""
    _, base = integrate(state0, T, dt, p)
    xT = base[-1]
    J = np.zeros((3, 3), dtype=float)
    for i in range(3):
        e = np.zeros(3)
        e[i] = eps
        _, pert = integrate(state0 + e, T, dt, p)
        J[:, i] = (pert[-1] - xT) / eps
    return J


def ftle_from_jacobian(J: np.ndarray, T: float) -> float:
    C = J.T @ J
    w = np.linalg.eigvalsh(C)
    lam_max = float(np.maximum(w[-1], 1e-300))
    return (1.0 / abs(T)) * np.log(lam_max)
