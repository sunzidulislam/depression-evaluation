#!/usr/bin/env python3
"""Signal analysis pipeline for single-channel data.

Tasks covered:
1) Plot signal in time and frequency domains.
2) Denoise signal.
3) Split into 5-second segments and plot the mean segment waveform.
4) Test odd vs even segment differences in Hjorth parameters.
5) Test significance among Hjorth parameters across all segments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import butter, filtfilt, iirnotch, periodogram
from scipy.stats import friedmanchisquare, mannwhitneyu, shapiro, ttest_ind, wilcoxon
from statsmodels.stats.multitest import multipletests


FS = 128
SEGMENT_SECONDS = 5
SEGMENT_SAMPLES = FS * SEGMENT_SECONDS
TOTAL_SECONDS_EXPECTED = 190
EXPECTED_SAMPLES = FS * TOTAL_SECONDS_EXPECTED


def ensure_dirs(base_dir: Path) -> Dict[str, Path]:
    figures = base_dir / "figures"
    tables = base_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return {"figures": figures, "tables": tables}


def load_signal(excel_path: Path) -> np.ndarray:
    # Read without header so the first sample is not treated as a column name.
    series = pd.read_excel(excel_path, header=None).iloc[:, 0]
    signal = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    return signal


def denoise_signal(signal: np.ndarray, fs: int = FS) -> np.ndarray:
    # EEG-like denoising: remove line noise with notch + keep physiological band with bandpass.
    b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=fs)
    after_notch = filtfilt(b_notch, a_notch, signal)

    low = 0.5 / (fs / 2)
    high = 40.0 / (fs / 2)
    b_band, a_band = butter(4, [low, high], btype="bandpass")
    denoised = filtfilt(b_band, a_band, after_notch)
    return denoised


def hjorth_parameters(x: np.ndarray) -> Tuple[float, float, float]:
    dx = np.diff(x)
    ddx = np.diff(dx)

    activity = float(np.var(x, ddof=1))
    var_dx = float(np.var(dx, ddof=1)) if len(dx) > 1 else 0.0
    var_ddx = float(np.var(ddx, ddof=1)) if len(ddx) > 1 else 0.0

    if activity <= 0.0 or var_dx <= 0.0:
        return activity, 0.0, 0.0

    mobility = float(np.sqrt(var_dx / activity))
    complexity = float(np.sqrt(var_ddx / var_dx) / mobility) if mobility > 0 else 0.0
    return activity, mobility, complexity


def split_segments(signal: np.ndarray, segment_samples: int = SEGMENT_SAMPLES) -> np.ndarray:
    n_segments = len(signal) // segment_samples
    trimmed = signal[: n_segments * segment_samples]
    return trimmed.reshape(n_segments, segment_samples)


def pick_test_for_two_groups(a: np.ndarray, b: np.ndarray) -> Dict[str, float | str]:
    # Use Welch's t-test if both groups look normal; else use Mann-Whitney U.
    p_norm_a = shapiro(a).pvalue if len(a) >= 3 else 0.0
    p_norm_b = shapiro(b).pvalue if len(b) >= 3 else 0.0

    if p_norm_a > 0.05 and p_norm_b > 0.05:
        stat, p = ttest_ind(a, b, equal_var=False)
        return {
            "test": "Welch_t_test",
            "statistic": float(stat),
            "p_value": float(p),
            "normality_p_group_a": float(p_norm_a),
            "normality_p_group_b": float(p_norm_b),
        }

    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "test": "Mann_Whitney_U",
        "statistic": float(stat),
        "p_value": float(p),
        "normality_p_group_a": float(p_norm_a),
        "normality_p_group_b": float(p_norm_b),
    }


def save_part_a_time_frequency_plot(raw: np.ndarray, fs: int, out_path: Path) -> None:
    t = np.arange(len(raw)) / fs
    f_raw, p_raw = periodogram(raw, fs=fs)

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True)

    axes[0].plot(t, raw, linewidth=1.0, alpha=0.9, label="Raw signal", color="#7A1F1F")
    axes[0].set_title("Part (a): Time Domain (Raw Signal)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(frameon=True)

    axes[1].semilogy(f_raw, p_raw, linewidth=1.0, alpha=0.9, label="Raw PSD", color="#7A1F1F")
    axes[1].set_xlim(0, fs / 2)
    axes[1].set_title("Part (a): Frequency Domain (Periodogram)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power/Frequency")
    axes[1].legend(frameon=True)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_part_b_denoising_plot(
    raw: np.ndarray,
    denoised: np.ndarray,
    fs: int,
    out_path: Path,
) -> None:
    t = np.arange(len(raw)) / fs
    f_raw, p_raw = periodogram(raw, fs=fs)
    f_den, p_den = periodogram(denoised, fs=fs)

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True)

    axes[0].plot(t, raw, linewidth=0.9, alpha=0.55, label="Raw signal", color="#7A1F1F")
    axes[0].plot(t, denoised, linewidth=1.1, alpha=0.9, label="Denoised signal", color="#0F5C5E")
    axes[0].set_title("Part (b): Denoising in Time Domain")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(frameon=True)

    axes[1].semilogy(f_raw, p_raw, linewidth=1.0, alpha=0.55, label="Raw PSD", color="#7A1F1F")
    axes[1].semilogy(f_den, p_den, linewidth=1.2, alpha=0.95, label="Denoised PSD", color="#0F5C5E")
    axes[1].set_xlim(0, fs / 2)
    axes[1].set_title("Part (b): Denoising in Frequency Domain")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power/Frequency")
    axes[1].legend(frameon=True)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_segment_average_plot(segments: np.ndarray, fs: int, out_path: Path) -> None:
    mean_wave = segments.mean(axis=0)
    std_wave = segments.std(axis=0, ddof=1)
    t = np.arange(segments.shape[1]) / fs

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)

    ax.plot(t, mean_wave, color="#124E78", linewidth=2.0, label="Mean of all 5s segments")
    ax.fill_between(
        t,
        mean_wave - std_wave,
        mean_wave + std_wave,
        color="#F0A202",
        alpha=0.25,
        label="±1 SD",
    )
    ax.set_title("Average 5-Second Segment (Across All Segments)")
    ax.set_xlabel("Time within segment (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(frameon=True)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_hjorth_boxplot(df_hjorth: pd.DataFrame, out_path: Path) -> None:
    long_df = df_hjorth.melt(
        id_vars=["segment_index", "segment_type"],
        value_vars=["activity", "mobility", "complexity"],
        var_name="parameter",
        value_name="value",
    )

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    params = ["activity", "mobility", "complexity"]

    palette = {"odd": "#D95D39", "even": "#3B8EA5"}

    for i, p in enumerate(params):
        sub = long_df[long_df["parameter"] == p]
        sns.boxplot(
            data=sub,
            x="segment_type",
            y="value",
            hue="segment_type",
            ax=axes[i],
            palette=palette,
            legend=False,
        )
        sns.stripplot(
            data=sub,
            x="segment_type",
            y="value",
            hue="segment_type",
            ax=axes[i],
            palette=palette,
            alpha=0.55,
            size=4,
            jitter=0.12,
            dodge=False,
            legend=False,
        )
        axes[i].set_title(p.capitalize())
        axes[i].set_xlabel("Segment group")
        axes[i].set_ylabel("Value")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    input_excel = project_root / "src" / "dataset" / "Data.xlsx"
    output_root = project_root / "src" / "app" / "results"
    out_dirs = ensure_dirs(output_root)

    raw = load_signal(input_excel)
    denoised = denoise_signal(raw, fs=FS)

    if len(raw) != EXPECTED_SAMPLES:
        print(
            f"Warning: expected {EXPECTED_SAMPLES} samples ({TOTAL_SECONDS_EXPECTED}s @ {FS}Hz), "
            f"but found {len(raw)} samples."
        )

    segments = split_segments(denoised, segment_samples=SEGMENT_SAMPLES)
    n_segments = segments.shape[0]

    # Compute Hjorth parameters for each segment.
    rows = []
    for idx in range(n_segments):
        act, mob, comp = hjorth_parameters(segments[idx])
        rows.append(
            {
                "segment_index": idx + 1,
                "segment_type": "odd" if (idx + 1) % 2 == 1 else "even",
                "activity": act,
                "mobility": mob,
                "complexity": comp,
            }
        )

    df_hjorth = pd.DataFrame(rows)
    df_hjorth.to_csv(out_dirs["tables"] / "hjorth_per_segment.csv", index=False)

    # d) Odd vs even significance for each Hjorth parameter.
    odd = df_hjorth[df_hjorth["segment_type"] == "odd"]
    even = df_hjorth[df_hjorth["segment_type"] == "even"]

    odd_even_results = {}
    for param in ["activity", "mobility", "complexity"]:
        result = pick_test_for_two_groups(odd[param].to_numpy(), even[param].to_numpy())
        result["odd_mean"] = float(odd[param].mean())
        result["even_mean"] = float(even[param].mean())
        result["odd_std"] = float(odd[param].std(ddof=1))
        result["even_std"] = float(even[param].std(ddof=1))
        odd_even_results[param] = result

    # e) Significance among Activity, Mobility, Complexity across all segments.
    # Standardize each parameter first to make distributions comparable in scale.
    z_activity = (df_hjorth["activity"] - df_hjorth["activity"].mean()) / df_hjorth["activity"].std(ddof=1)
    z_mobility = (df_hjorth["mobility"] - df_hjorth["mobility"].mean()) / df_hjorth["mobility"].std(ddof=1)
    z_complexity = (df_hjorth["complexity"] - df_hjorth["complexity"].mean()) / df_hjorth["complexity"].std(ddof=1)

    friedman_stat, friedman_p = friedmanchisquare(z_activity, z_mobility, z_complexity)

    pair_labels = [
        ("activity", "mobility", z_activity, z_mobility),
        ("activity", "complexity", z_activity, z_complexity),
        ("mobility", "complexity", z_mobility, z_complexity),
    ]
    pairwise_pvals = []
    pairwise_records = []
    for left_name, right_name, left_vals, right_vals in pair_labels:
        stat, p = wilcoxon(left_vals, right_vals, zero_method="wilcox", alternative="two-sided")
        pairwise_pvals.append(p)
        pairwise_records.append(
            {
                "pair": f"{left_name}_vs_{right_name}",
                "statistic": float(stat),
                "raw_p_value": float(p),
            }
        )

    _, p_corr, _, _ = multipletests(pairwise_pvals, method="holm")
    for rec, p_adj in zip(pairwise_records, p_corr):
        rec["holm_corrected_p_value"] = float(p_adj)

    summary = {
        "metadata": {
            "sampling_rate_hz": FS,
            "segment_seconds": SEGMENT_SECONDS,
            "segment_samples": SEGMENT_SAMPLES,
            "total_samples": int(len(raw)),
            "total_segments": int(n_segments),
        },
        "odd_vs_even_hjorth": odd_even_results,
        "among_hjorth_parameters_all_segments": {
            "global_test": {
                "test": "Friedman_on_zscored_parameters",
                "statistic": float(friedman_stat),
                "p_value": float(friedman_p),
            },
            "posthoc_pairwise_wilcoxon_holm": pairwise_records,
        },
    }

    with open(out_dirs["tables"] / "statistical_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_part_a_time_frequency_plot(raw, FS, out_dirs["figures"] / "part_a_time_frequency_raw.png")
    save_part_b_denoising_plot(raw, denoised, FS, out_dirs["figures"] / "part_b_denoising_comparison.png")
    save_segment_average_plot(segments, FS, out_dirs["figures"] / "average_segment_waveform.png")
    save_hjorth_boxplot(df_hjorth, out_dirs["figures"] / "hjorth_odd_even_boxplots.png")

    # Also save denoised signal for reproducibility.
    pd.DataFrame({"denoised_signal": denoised}).to_csv(out_dirs["tables"] / "denoised_signal.csv", index=False)

    print("Analysis completed.")
    print(f"Input samples: {len(raw)}")
    print(f"Segments created: {n_segments}")
    print(f"Figures saved in: {out_dirs['figures']}")
    print(f"Tables saved in: {out_dirs['tables']}")


if __name__ == "__main__":
    main()
