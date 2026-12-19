import numpy as np
import pandas as pd


def entropia_shannon_probabilistica(señal, n_bins=64):
    eps = 1e-12
    counts, _ = np.histogram(señal, bins=n_bins)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p + eps)))


def entropia_shannon_envolvente_prob(señal, fs, n_bins=64):
    N = len(señal)
    X = np.fft.fft(señal)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = 1.0; h[N // 2] = 1.0; h[1:N // 2] = 2.0
    else:
        h[0] = 1.0; h[1:(N+1)//2] = 2.0
    z = np.abs(np.fft.ifft(X * h))
    return entropia_shannon_probabilistica(z - np.mean(z), n_bins=n_bins)


def seleccionar_banda_shannon(x, fs, J, n_bins=64):
    if not (2 <= J <= 6):
        raise ValueError("J debe cumplir 2 <= J <= 6")

    n_bandas = 2 ** J
    nyquist  = fs / 2.0
    x_res    = x.copy()
    sub_bandas, cortes, entropias_prob = [], [], []

    for j in range(1, n_bandas + 1):
        fc_j = j * (nyquist / n_bandas)
        cortes.append(fc_j)
        Xr   = np.fft.fft(x_res)
        f    = np.fft.fftfreq(len(x_res), d=1.0 / fs)
        W    = (np.abs(f) <= fc_j).astype(float)
        x_j  = np.real(np.fft.ifft(Xr * W))
        x_res = x_res - x_j
        sub_bandas.append(x_j)
        H = entropia_shannon_envolvente_prob(x_j, fs, n_bins=n_bins)
        entropias_prob.append(H)

    idx_optimo = int(np.argmin(entropias_prob))
    return {
        'idx_optimo'    : idx_optimo,
        'señal_optima'  : sub_bandas[idx_optimo],
        'entropias_prob': entropias_prob,
        'cortes'        : cortes,
        'sub_bandas'    : sub_bandas,
        'n_bandas'      : n_bandas,
    }
