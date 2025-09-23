"""
Phase space (attractor) plot for canonical Chua.
Saves 3D trajectory plot and 2D projections.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from canonical_chua import ChuaParams, integrate


def main():
    p = ChuaParams()
    x0 = np.array([0.1, 0.0, 0.0])
    T = 200.0
    dt = 0.01

    t, states = integrate(x0, T, dt, p)
    # discard transient
    burn = int(0.2 * len(t))
    states = states[burn:]

    # 3D
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(states[:, 0], states[:, 1], states[:, 2], lw=0.6)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title("Chua attractor (canonical)")
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_attractor_3d.png', dpi=200)
    plt.close(fig)

    # 2D projections
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    axs[0].plot(states[:, 0], states[:, 1], lw=0.4)
    axs[0].set_xlabel('x'); axs[0].set_ylabel('y')
    axs[1].plot(states[:, 0], states[:, 2], lw=0.4)
    axs[1].set_xlabel('x'); axs[1].set_ylabel('z')
    axs[2].plot(states[:, 1], states[:, 2], lw=0.4)
    axs[2].set_xlabel('y'); axs[2].set_ylabel('z')
    fig.suptitle('Chua attractor projections')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_attractor_projections.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
