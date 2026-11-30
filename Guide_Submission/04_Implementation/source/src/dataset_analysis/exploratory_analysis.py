#!/usr/bin/env python3
"""
exploratory_analysis.py
Generates exploratory visualizations for the Hell Bridge Test Arena dataset:
1. Class & condition distributions (Damage States, Excitation Modes, Positions, Train Confounders).
2. Time-domain signal profiles (Healthy UDS vs minor DS1 vs severe DS8).
3. Amplitude distributions (PDF / KDE / histograms).
4. Frequency spectra (Welch PSD comparing healthy and damaged states).
5. Operational confounder analysis (Train passing vs No train passing).
6. Multi-state spectral comparison across all damage conditions (UDS, DS1-DS8).

Outputs saved to ML_Experiments/outputs/figures/
"""

import os
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# Setup matplotlib style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

GUIDE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)
FIGURES_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "figures")
METRICS_DIR = os.path.join(GUIDE_ROOT, "05_Experimental_Results", "Evaluation_Metrics")
H5_PATH = os.environ.get("HBTA_DATA_PATH", os.path.join(GUIDE_ROOT, "data", "data_100Hz.h5"))
FS = 100.0  # Sampling frequency in Hz

os.makedirs(FIGURES_DIR, exist_ok=True)

def plot_class_distributions():
    print("Generating Figure 1: Class and condition distributions...")
    df = pd.read_csv(os.path.join(METRICS_DIR, "dataset_records_metadata.csv"))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Damage state counts
    ds_counts = df['damage_state'].value_counts()[['UDS', 'DS1', 'DS2', 'DS3', 'DS4', 'DS5', 'DS6', 'DS7', 'DS8']]
    colors = ['#2ca02c'] + ['#1f77b4']*2 + ['#ff7f0e']*2 + ['#9467bd']*3 + ['#d62728']
    ds_counts.plot(kind='bar', ax=axes[0, 0], color=colors, edgecolor='black', alpha=0.85)
    axes[0, 0].set_title("A. Distribution of Structural Conditions (50 Tests Total)", fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel("Number of Tests", fontsize=11)
    axes[0, 0].set_xlabel("Structural Condition (UDS=Healthy, DS1-DS8=Damaged)", fontsize=11)
    for p in axes[0, 0].patches:
        axes[0, 0].annotate(str(int(p.get_height())), (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='bottom', fontsize=10, xytext=(0, 2), textcoords='offset points')

    # 2. Damage states by MVS excitation mode & position
    mode_pos = pd.crosstab(df['damage_state'], [df['mvs_mode'], df['mvs_position']])
    mode_pos.loc[['UDS', 'DS1', 'DS2', 'DS3', 'DS4', 'DS5', 'DS6', 'DS7', 'DS8']].plot(
        kind='bar', stacked=True, ax=axes[0, 1], colormap='viridis', edgecolor='black', alpha=0.85
    )
    axes[0, 1].set_title("B. Excitation Mode & Shaker Position per Damage State", fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel("Number of Tests", fontsize=11)
    axes[0, 1].legend(title="Excitation Config", fontsize=9, title_fontsize=10)

    # 3. Excitation direction breakdown
    dir_counts = pd.crosstab(df['damage_state'], df['mvs_direction'])
    dir_counts.loc[['UDS', 'DS1', 'DS2', 'DS3', 'DS4', 'DS5', 'DS6', 'DS7', 'DS8']].plot(
        kind='bar', stacked=True, ax=axes[1, 0], color=['#17becf', '#bcbd22'], edgecolor='black', alpha=0.85
    )
    axes[1, 0].set_title("C. Excitation Direction per Condition (Lateral Y vs Vertical Z)", fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel("Number of Tests", fontsize=11)
    axes[1, 0].legend(title="Direction", fontsize=9)

    # 4. Operational confounder: Train Passing
    train_counts = pd.crosstab(df['damage_state'], df['train_passing'])
    train_counts.loc[['UDS', 'DS1', 'DS2', 'DS3', 'DS4', 'DS5', 'DS6', 'DS7', 'DS8']].plot(
        kind='bar', stacked=True, ax=axes[1, 1], color=['#7f7f7f', '#d62728'], edgecolor='black', alpha=0.85
    )
    axes[1, 1].set_title("D. Operational Confounder: Railway Train Passing Events", fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel("Number of Tests", fontsize=11)
    axes[1, 1].legend(title="Train Passing", fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig1_dataset_distributions.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_vibration_waveforms_and_spectra():
    print("Generating Figure 2: Vibration signals & spectral comparison...")
    # Select comparable tests: Sweep mode, Position P1, Vertical excitation (Z-direction)
    # Healthy: MVS_P1_UDS_SM_Z_01 (No train passing, Temp 15°C)
    # Damaged Minor (DS1): MVS_P1_DS1_SM_Z_01 (Temp 12°C)
    # Damaged Medium (DS4): MVS_P1_DS4_SM_Z_01 (Temp 10°C)
    # Damaged Severe (DS8): MVS_P1_DS8_SM_Z_01 (No train passing, Temp 15°C)

    test_cases = [
        ("MVS_P1_UDS_SM_Z_01", "Healthy (UDS)", "#2ca02c"),
        ("MVS_P1_DS1_SM_Z_01", "Minor Damage (DS1 - Single Connection)", "#1f77b4"),
        ("MVS_P1_DS4_SM_Z_01", "Moderate Damage (DS4 - Cross Beams)", "#ff7f0e"),
        ("MVS_P1_DS8_SM_Z_01", "Severe Damage (DS8 - Main Floor Beam)", "#d62728")
    ]

    sensor_id = "AG05"  # Midspan sensor, north wall deck level: [0.0, 2.25, 0.6]
    axis = "z"

    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharex='col')

    with h5py.File(H5_PATH, 'r') as f:
        for idx, (tkey, label, col) in enumerate(test_cases):
            sig = f[tkey]["acceleration"][sensor_id][axis][:]
            time_vec = np.arange(len(sig)) / FS
            
            # Subsample or window for time plot: show first 30 seconds
            t_slice = slice(int(100 * FS), int(130 * FS))  # 30-sec slice during active sweep
            axes[idx, 0].plot(time_vec[t_slice] - 100, sig[t_slice], color=col, lw=0.8, alpha=0.9)
            axes[idx, 0].set_ylabel(f"{label}\nAcc [m/s²]", fontsize=9, fontweight='bold')
            axes[idx, 0].grid(True, alpha=0.3)
            if idx == 0:
                axes[idx, 0].set_title(f"Time-Domain Acceleration (Midspan {sensor_id}-{axis}, Active Sweep)", fontsize=11, fontweight='bold')
            if idx == 3:
                axes[idx, 0].set_xlabel("Time [seconds] (Slice: 100s to 130s)", fontsize=10)

            # Welch Power Spectral Density
            freqs, psd = signal.welch(sig, fs=FS, nperseg=2048, noverlap=1024)
            axes[idx, 1].semilogy(freqs, psd, color=col, lw=1.0)
            axes[idx, 1].set_xlim(0, 45)  # Focus on modal frequency band 0-45 Hz
            axes[idx, 1].set_ylabel("PSD [m²/s⁴/Hz]", fontsize=9)
            axes[idx, 1].grid(True, which="both", alpha=0.3)
            if idx == 0:
                axes[idx, 1].set_title("Power Spectral Density (Welch 0–45 Hz)", fontsize=11, fontweight='bold')
            if idx == 3:
                axes[idx, 1].set_xlabel("Frequency [Hz]", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig2_time_and_spectral_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_amplitude_distributions():
    print("Generating Figure 3: Signal amplitude distributions...")
    # Compare signal amplitude histograms across all 8 damage states + healthy
    # under Position P1, Vertical Sweep Mode
    states = [
        ("MVS_P1_UDS_SM_Z_01", "UDS (Healthy)"),
        ("MVS_P1_DS1_SM_Z_01", "DS1"),
        ("MVS_P1_DS2_SM_Z_01", "DS2"),
        ("MVS_P1_DS3_SM_Z_01", "DS3"),
        ("MVS_P1_DS4_SM_Z_01", "DS4"),
        ("MVS_P1_DS5_SM_Z_01", "DS5"),
        ("MVS_P1_DS6_SM_Z_01", "DS6"),
        ("MVS_P1_DS7_SM_Z_01", "DS7"),
        ("MVS_P1_DS8_SM_Z_01", "DS8"),
    ]
    sensor_id = "AG05"
    axis = "z"

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    with h5py.File(H5_PATH, 'r') as f:
        for idx, (tkey, sname) in enumerate(states):
            sig = f[tkey]["acceleration"][sensor_id][axis][:]
            # Compute statistical summary
            mean_val = np.mean(sig)
            std_val = np.std(sig)
            rms_val = np.sqrt(np.mean(sig**2))
            peak_val = np.max(np.abs(sig))

            axes[idx].hist(sig, bins=100, density=True, color='#1f77b4' if sname != 'UDS (Healthy)' else '#2ca02c',
                           alpha=0.7, edgecolor='none')
            axes[idx].set_title(f"{sname} (Midspan {sensor_id}-z)", fontsize=10, fontweight='bold')
            axes[idx].set_xlim(-0.25, 0.25)
            # Annotate stats
            stats_text = f"RMS: {rms_val:.4f}\nStd: {std_val:.4f}\nPeak: {peak_val:.3f}"
            axes[idx].text(0.05, 0.92, stats_text, transform=axes[idx].transAxes, fontsize=8,
                           verticalalignment='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
            if idx >= 6:
                axes[idx].set_xlabel("Acceleration [m/s²]", fontsize=9)
            if idx % 3 == 0:
                axes[idx].set_ylabel("Probability Density", fontsize=9)

    plt.suptitle("Figure 3: Acceleration Amplitude Distributions Across Structural States (P1, SM-Z)",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig3_amplitude_distributions.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_operational_confounders():
    print("Generating Figure 4: Operational Confounder - Train Passing vs Damage...")
    # Compare:
    # 1. Healthy WITHOUT train: MVS_P1_UDS_SM_Z_01
    # 2. Healthy WITH train: MVS_P1_UDS_SM_Z_02
    # 3. Severe Damage WITHOUT train: MVS_P1_DS8_SM_Z_01
    # 4. Severe Damage WITH train: MVS_P1_DS6_SM_Z_01 (has train)

    cases = [
        ("MVS_P1_UDS_SM_Z_01", "Healthy (UDS) — NO Train", "#2ca02c", False),
        ("MVS_P1_UDS_SM_Z_02", "Healthy (UDS) — WITH Train Passing", "#1b9e77", True),
        ("MVS_P1_DS8_SM_Z_01", "Severe Damage (DS8) — NO Train", "#d62728", False),
        ("MVS_P1_DS6_SM_Z_01", "Damage (DS6) — WITH Train Passing", "#e7298a", True),
    ]

    sensor_id = "AG05"
    axis = "z"

    fig, axes = plt.subplots(4, 2, figsize=(15, 11), sharex='col')

    with h5py.File(H5_PATH, 'r') as f:
        for idx, (tkey, label, col, has_train) in enumerate(cases):
            sig = f[tkey]["acceleration"][sensor_id][axis][:]
            time_vec = np.arange(len(sig)) / FS

            # Full duration time plot
            axes[idx, 0].plot(time_vec, sig, color=col, lw=0.4, alpha=0.8)
            axes[idx, 0].set_ylabel(f"Acc [m/s²]", fontsize=9)
            axes[idx, 0].set_title(f"{label} ({tkey})", fontsize=10, fontweight='bold')
            axes[idx, 0].grid(True, alpha=0.3)
            axes[idx, 0].set_ylim(-1.5, 1.5)
            if idx == 3:
                axes[idx, 0].set_xlabel("Time [seconds] (Full ~620s record)", fontsize=10)

            # Frequency PSD
            freqs, psd = signal.welch(sig, fs=FS, nperseg=2048, noverlap=1024)
            axes[idx, 1].semilogy(freqs, psd, color=col, lw=1.0)
            axes[idx, 1].set_xlim(0, 50)
            axes[idx, 1].set_ylabel("PSD [m²/s⁴/Hz]", fontsize=9)
            axes[idx, 1].set_title(f"PSD — {label}", fontsize=10, fontweight='bold')
            axes[idx, 1].grid(True, which="both", alpha=0.3)
            if idx == 3:
                axes[idx, 1].set_xlabel("Frequency [Hz]", fontsize=10)

    plt.suptitle("Figure 4: Impact of Operational Confounder (Train Crossing) on Vibration Response",
                 fontsize=13, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig4_train_confounder_impact.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_spatial_sensor_overview():
    print("Generating Figure 5: Spatial Sensor Layout on Hell Bridge...")
    df_meta = pd.read_csv(os.path.join(METRICS_DIR, "dataset_records_metadata.csv"))
    with open(os.path.join(METRICS_DIR, "dataset_summary.json")) as fp:
        summary = json.load(fp)

    acc_info = summary["accelerometer_channels_info"]
    strain_info = summary["strain_channels_info"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # Plot Accelerometers
    # Pos: [X (longitudinal -15m to +15m), Y (lateral -2.25 to +2.25), Z (vertical 0 to 5m)]
    acc_x, acc_y, acc_z, acc_names = [], [], [], []
    for k, v in acc_info.items():
        pos = v.get("pos", [])
        if pos and len(pos) > 0 and len(pos[0]) == 3:
            acc_x.append(pos[0][0])
            acc_y.append(pos[0][1])
            acc_z.append(pos[0][2])
            acc_names.append(k)

    # Top-down plan view (X vs Y)
    ax1.scatter(acc_x, acc_y, c='#1f77b4', s=60, edgecolors='black', label='Accelerometers (Dytran tri-axial/bi-axial)', zorder=3)
    
    # Strain sensors
    str_x, str_y, str_names = [], [], []
    for k, v in strain_info.items():
        pos = v.get("pos", [])
        if pos and len(pos) > 0 and len(pos[0]) == 3:
            str_x.append(pos[0][0])
            str_y.append(pos[0][1])
            str_names.append(k)
    ax1.scatter(str_x, str_y, c='#d62728', marker='s', s=50, edgecolors='black', label='Strain Gauges (HBM quarter-bridge)', zorder=4)

    # Bridge outline representation
    ax1.plot([-16, 16, 16, -16, -16], [-2.3, -2.3, 2.3, 2.3, -2.3], 'k--', lw=1.2, alpha=0.5, label='Bridge Boundary')
    ax1.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax1.axvline(0, color='red', linestyle='--', alpha=0.6, label='Midspan (X=0)')
    ax1.set_title("A. Plan View (X: Longitudinal vs Y: Lateral) - Hell Bridge Sensor Layout", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Lateral Position Y [m]", fontsize=10)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Side elevation view (X vs Z)
    ax2.scatter(acc_x, acc_z, c='#1f77b4', s=60, edgecolors='black', label='Accelerometers', zorder=3)
    ax2.plot([-16, 16], [0.6, 0.6], 'k-', lw=1.5, alpha=0.7, label='Deck Level (Z=0.6m)')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.6, label='Midspan (X=0)')
    ax2.set_title("B. Elevation View (X: Longitudinal vs Z: Vertical Elevation)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Bridge Longitudinal Coordinate X [m] (West to East)", fontsize=10)
    ax2.set_ylabel("Vertical Elevation Z [m]", fontsize=10)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig5_sensor_spatial_layout.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    plot_class_distributions()
    plot_vibration_waveforms_and_spectra()
    plot_amplitude_distributions()
    plot_operational_confounders()
    plot_spatial_sensor_overview()
    print("\nAll exploratory visualizations generated successfully!")
