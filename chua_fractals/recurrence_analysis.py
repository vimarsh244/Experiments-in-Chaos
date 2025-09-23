"""
Recurrence Plot (RP) and simple RQA from simulated or CSV time series.
If a CSV path is given, expects a single column of samples.
Otherwise simulates canonical Chua and uses x(t).
"""
import numpy as np
import matplotlib.pyplot as plt
from canonical_chua import ChuaParams, integrate


def average_mutual_information(x: np.ndarray, max_tau: int, nbins: int = 64):
    # simple histogram-based AMI
    x = (x - np.mean(x)) / (np.std(x) + 1e-12)
    bins = np.linspace(np.min(x), np.max(x), nbins + 1)
    p = np.histogram(x, bins=bins, density=True)[0] + 1e-12
    p /= np.sum(p)
    I = []
    for tau in range(1, max_tau + 1):
        x1 = x[:-tau]
        x2 = x[tau:]
        p12, _, _ = np.histogram2d(x1, x2, bins=(bins, bins), density=True)
        p12 = p12 + 1e-12
        p12 /= np.sum(p12)
        I_tau = np.sum(p12 * np.log(p12 / (p[:, None] * p[None, :])))
        I.append(I_tau)
    return np.array(I)


def recurrence_plot(X: np.ndarray, eps: float) -> np.ndarray:
    # X is (N, m)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    return (D <= eps).astype(float)


def rqa_measures(R: np.ndarray):
    N = R.shape[0]
    RR = np.sum(R) / (N * N)
    # determinism: fraction of points in diagonals length >= 2
    det_pts = 0
    for k in range(-N + 1, N):
        diag = np.diag(R, k=k)
        cnt = 0
        for v in diag:
            if v:
                cnt += 1
            else:
                if cnt >= 2:
                    det_pts += cnt
                cnt = 0
        if cnt >= 2:
            det_pts += cnt
    DET = det_pts / max(np.sum(R), 1e-12)
    return RR, DET


def main(csv_path: str | None = None):
    if csv_path is None:
        # simulate
        p = ChuaParams()
        t, states = integrate(np.array([0.1, 0.0, 0.0]), 400.0, 0.01, p)
        x = states[int(0.2 * len(t)) :, 0]
        s = x
    else:
        s = np.loadtxt(csv_path, delimiter=',')
        s = s - np.mean(s)

    # choose tau via AMI first minimum
    I = average_mutual_information(s, max_tau=200)
    tau = int(np.argmin(I[:100])) + 1
    m = 3
    # embed
    N = len(s) - (m - 1) * tau
    X = np.stack([s[k : k + N] for k in range(0, m * tau, tau)], axis=1)

    # threshold as a small percentile of distances
    D_samples = np.linalg.norm(X[1:] - X[:-1], axis=1)
    eps = np.percentile(D_samples, 10.0)

    R = recurrence_plot(X, eps)
    RR, DET = rqa_measures(R)

    plt.figure(figsize=(6, 6))
    plt.imshow(R, origin='lower', cmap='binary')
    plt.title(f'Recurrence Plot (tau={tau}, m={m})\nRR={RR:.3f}, DET={DET:.3f}')
    plt.xlabel('i'); plt.ylabel('j')
    plt.tight_layout()
    plt.savefig('chua_fractals/outputs/chua_recurrence_plot.png', dpi=220)
    plt.close()


if __name__ == '__main__':
    main()
