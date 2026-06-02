#!/usr/bin/env python3
"""Generate a simulated EEG artifact demonstration figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


def main() -> None:
    fs = 256
    duration_sec = 12
    n = fs * duration_sec
    t = np.arange(n) / fs
    rng = np.random.default_rng(42)

    # Simulated clean EEG: alpha + theta + small noise.
    clean = 22 * np.sin(2 * np.pi * 10 * t) + 10 * np.sin(2 * np.pi * 6 * t) + 3 * rng.standard_normal(n)

    # Eye blink artifact as low-frequency transients.
    blink = np.zeros_like(t)
    for center in [2.2, 6.0, 9.5]:
        blink += 120 * np.exp(-0.5 * ((t - center) / 0.15) ** 2)

    # EMG artifact as high-frequency random bursts.
    emg = np.zeros_like(t)
    for start, stop in [(3.5, 4.1), (7.2, 7.9), (10.2, 10.8)]:
        idx = (t >= start) & (t <= stop)
        emg[idx] = 18 * rng.standard_normal(idx.sum())

    # Power-line artifact.
    line = 12 * np.sin(2 * np.pi * 50 * t)

    observed = clean + blink + emg + line

    # Basic cleaning: notch + bandpass.
    b_notch, a_notch = signal.iirnotch(50, Q=30, fs=fs)
    after_notch = signal.filtfilt(b_notch, a_notch, observed)

    b_bp, a_bp = signal.butter(4, [0.5 / (fs / 2), 40 / (fs / 2)], btype="bandpass")
    cleaned = signal.filtfilt(b_bp, a_bp, after_notch)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)

    axes[0].plot(t, observed, color="#8B1E3F", linewidth=1)
    axes[0].set_title("Observed EEG (Clean EEG + Blink + EMG + 50 Hz)")
    axes[0].set_ylabel("uV")

    axes[1].plot(t, blink, color="#D97706", linewidth=1)
    axes[1].plot(t, emg, color="#0EA5E9", linewidth=1, alpha=0.8)
    axes[1].set_title("Simulated Artifacts: Blink (orange) and EMG (blue)")
    axes[1].set_ylabel("uV")

    axes[2].plot(t, clean, color="#166534", linewidth=1)
    axes[2].plot(t, cleaned, color="#1D4ED8", linewidth=1, alpha=0.85)
    axes[2].set_title("Reference Clean EEG (green) vs Filtered EEG (blue)")
    axes[2].set_ylabel("uV")

    f_obs, p_obs = signal.welch(observed, fs=fs, nperseg=1024)
    f_cleaned, p_cleaned = signal.welch(cleaned, fs=fs, nperseg=1024)
    axes[3].semilogy(f_obs, p_obs, color="#8B1E3F", label="Observed PSD")
    axes[3].semilogy(f_cleaned, p_cleaned, color="#1D4ED8", label="Filtered PSD")
    axes[3].set_xlim(0, 80)
    axes[3].set_title("PSD Comparison (50 Hz reduction and out-of-band suppression)")
    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_ylabel("Power/Hz")
    axes[3].legend()

    for ax in axes:
        ax.grid(alpha=0.25)

    output_path = Path("src/app/results/figures/eeg_artifacts_demo.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
