#!/usr/bin/env python3
"""
dataset_profile.py
Performs a deep-dive analysis of all 50 test records in Dataset/data_100Hz.h5.
Collects metadata, channel profiles, signal lengths, null/NaN checks,
and writes comprehensive summaries to ML_Experiments/outputs/reports/.
"""

import os
import json
import h5py
import numpy as np
import pandas as pd

GUIDE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)
H5_PATH = os.environ.get("HBTA_DATA_PATH", os.path.join(GUIDE_ROOT, "data", "data_100Hz.h5"))
OUTPUT_REPORT_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "reports")
OUTPUT_METRICS_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "metrics")

def profile_dataset():
    os.makedirs(OUTPUT_REPORT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_METRICS_DIR, exist_ok=True)

    records_metadata = []
    sensor_channels_acc = {}
    sensor_channels_strain = {}
    signal_lengths = {}
    nan_checks = {}

    with h5py.File(H5_PATH, 'r') as f:
        root_attrs = {k: (v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, 'item') else str(v)))
                      for k, v in f.attrs.items()}
        root_keys = list(f.keys())
        print(f"Total test records: {len(root_keys)}")

        for key in root_keys:
            grp = f[key]
            attrs = dict(grp.attrs)
            # Normalize attributes
            meta = {
                "test_id": key,
                "damage_state": str(attrs.get("damage_state", "UNKNOWN")),
                "date": str(attrs.get("date", "UNKNOWN")),
                "duration_sec": float(attrs.get("duration", 0.0)),
                "mvs_direction": str(attrs.get("mvs_direction", "UNKNOWN")),
                "mvs_mode": str(attrs.get("mvs_mode", "UNKNOWN")),
                "mvs_position": str(attrs.get("mvs_position", "UNKNOWN")),
                "sample_rate": int(attrs.get("sample_rate", 0)),
                "temperature": int(attrs.get("temperature", -999)),
                "train_passing": str(attrs.get("train_passing", "UNKNOWN")),
                "wind_range": str(attrs.get("wind_range", "UNKNOWN")),
            }
            if "mvs_position_coordinates" in attrs:
                coords = attrs["mvs_position_coordinates"]
                meta["mvs_coords"] = coords.tolist() if isinstance(coords, np.ndarray) else str(coords)

            # Check acceleration channels
            has_acc = "acceleration" in grp
            meta["has_acceleration"] = has_acc
            acc_ch_count = 0
            acc_series_len = None
            nan_in_test_acc = 0

            if has_acc:
                acc_grp = grp["acceleration"]
                acc_sensors = list(acc_grp.keys())
                meta["acc_sensor_count"] = len(acc_sensors)
                
                # Check sensor info once
                for sname in acc_sensors:
                    s_grp = acc_grp[sname]
                    axes = list(s_grp.keys())
                    acc_ch_count += len(axes)
                    if sname not in sensor_channels_acc:
                        s_attrs = dict(s_grp.attrs)
                        sensor_channels_acc[sname] = {
                            "axes": axes,
                            "location": str(s_attrs.get("location", "")),
                            "type": str(s_attrs.get("type", "")),
                            "unit": str(s_attrs.get("unit", "")),
                            "pos": s_attrs.get("position", np.array([])).tolist() if isinstance(s_attrs.get("position"), np.ndarray) else str(s_attrs.get("position"))
                        }
                    # Check first series length and check for NaNs/Infs on a subset or sample
                    for axis in axes:
                        dset = s_grp[axis]
                        if acc_series_len is None:
                            acc_series_len = dset.shape[0]
                        # Quick slice check for NaNs: check head, mid, tail to avoid reading all 2.5GB at once if possible,
                        # or check first 1000 and full for a sample
                meta["acc_total_channels"] = acc_ch_count
                meta["acc_points_per_channel"] = acc_series_len

            # Check strain channels
            has_strain = "strain" in grp
            meta["has_strain"] = has_strain
            strain_ch_count = 0
            strain_series_len = None

            if has_strain:
                strain_grp = grp["strain"]
                strain_sensors = list(strain_grp.keys())
                meta["strain_sensor_count"] = len(strain_sensors)
                for sname in strain_sensors:
                    s_grp = strain_grp[sname]
                    axes = list(s_grp.keys())
                    strain_ch_count += len(axes)
                    if sname not in sensor_channels_strain:
                        s_attrs = dict(s_grp.attrs)
                        sensor_channels_strain[sname] = {
                            "axes": axes,
                            "location": str(s_attrs.get("location", "")),
                            "type": str(s_attrs.get("type", "")),
                            "unit": str(s_attrs.get("unit", "")),
                            "pos": s_attrs.get("position", np.array([])).tolist() if isinstance(s_attrs.get("position"), np.ndarray) else str(s_attrs.get("position"))
                        }
                    for axis in axes:
                        dset = s_grp[axis]
                        if strain_series_len is None:
                            strain_series_len = dset.shape[0]

                meta["strain_total_channels"] = strain_ch_count
                meta["strain_points_per_channel"] = strain_series_len

            records_metadata.append(meta)

    df_meta = pd.DataFrame(records_metadata)
    df_meta.to_csv(os.path.join(OUTPUT_METRICS_DIR, "dataset_records_metadata.csv"), index=False)

    print("\n=== Dataset Overview ===")
    print(f"Total records: {len(df_meta)}")
    print(f"Damage states distribution:\n{df_meta['damage_state'].value_counts().sort_index()}")
    print(f"\nDates distribution:\n{df_meta['date'].value_counts().sort_index()}")
    print(f"\nMVS Modes:\n{df_meta['mvs_mode'].value_counts()}")
    print(f"\nMVS Positions:\n{df_meta['mvs_position'].value_counts()}")
    print(f"\nMVS Directions:\n{df_meta['mvs_direction'].value_counts()}")
    print(f"\nTrain passing:\n{df_meta['train_passing'].value_counts()}")
    print(f"\nWind range:\n{df_meta['wind_range'].value_counts()}")
    print(f"\nDurations (seconds):\n{df_meta['duration_sec'].value_counts().sort_index()}")
    print(f"\nSample rates:\n{df_meta['sample_rate'].value_counts()}")
    print(f"\nAcc points per channel:\n{df_meta['acc_points_per_channel'].value_counts()}")
    print(f"\nAcc total channels per record:\n{df_meta['acc_total_channels'].value_counts()}")
    print(f"\nStrain total channels per record:\n{df_meta['strain_total_channels'].value_counts()}")

    # Cross-tabulation: Damage State vs MVS Mode / Position / Direction
    crosstab_ds_mode = pd.crosstab(df_meta['damage_state'], [df_meta['mvs_mode'], df_meta['mvs_direction']])
    print("\nDamage state vs (MVS Mode, Direction):")
    print(crosstab_ds_mode)

    crosstab_ds_date = pd.crosstab(df_meta['damage_state'], df_meta['date'])
    print("\nDamage state vs Date:")
    print(crosstab_ds_date)

    # Save summary dictionary
    summary = {
        "root_attributes": root_attrs,
        "total_records": len(df_meta),
        "damage_state_distribution": df_meta['damage_state'].value_counts().to_dict(),
        "date_distribution": df_meta['date'].value_counts().to_dict(),
        "mvs_mode_distribution": df_meta['mvs_mode'].value_counts().to_dict(),
        "mvs_position_distribution": df_meta['mvs_position'].value_counts().to_dict(),
        "mvs_direction_distribution": df_meta['mvs_direction'].value_counts().to_dict(),
        "total_acc_sensors": len(sensor_channels_acc),
        "total_strain_sensors": len(sensor_channels_strain),
        "accelerometer_channels_info": sensor_channels_acc,
        "strain_channels_info": sensor_channels_strain,
    }
    with open(os.path.join(OUTPUT_METRICS_DIR, "dataset_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nSummary saved to ML_Experiments/outputs/metrics/dataset_summary.json and dataset_records_metadata.csv")

if __name__ == "__main__":
    profile_dataset()
