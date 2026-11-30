# Dataset Description: Hell Bridge Test Arena (HBTA)

## 1. Dataset Overview & Access

* **Benchmark Name:** Hell Bridge Test Arena (HBTA) Experimental Vibration Dataset
* **Structure:** Decommissioned full-scale 35-meter steel railway truss bridge, Hell, Norway (Svendsen et al., 2022)
* **Original File:** `Dataset/data_100Hz.h5`
* **Format:** Hierarchical Data Format v5 (HDF5)
* **File Size:** ~2.34 GB (`2,576,980,480` bytes)
* **GitHub Exclusion Note:** Because `data_100Hz.h5` (**2.4 GB**) and the pre-extracted 288-feature caches exceed GitHub's **100 MB** individual file limit, they are **not** included in this GitHub submission repository:
  * `Dataset/data_100Hz.h5` (**2.4 GB**) — raw HDF5 archive.
  * `hbta_16ch_features_train_stride.npz` (**827 MB**, SHA-256: `63ba1c3589e55aa1e3e5e5992b2d442d99b50c5acee82bd33aa734c8af215d6a`).
  * `hbta_16ch_features_test_stride.npz` (**415 MB**, SHA-256: `f9c75b357c6b91047c76aeb7de39c823b6723fe6433bdd313ad20d525315778c`).
  *(Note: `results/features/` in the development repository contains symlinks to `ML_Experiments/outputs/processed/`, so only one physical copy exists.)*
* **Recommended Hosting Alternative:** For full raw-signal reproduction, host `data_100Hz.h5` (and optionally the `.npz` feature caches) on **institutional cloud storage (Google Drive / OneDrive)** or **Zenodo / Hugging Face Datasets**, and place `data_100Hz.h5` at `Dataset/data_100Hz.h5` locally.
* **Included Telemetry for Prototype:** The sliced held-out test telemetry (`protocol_b_test_telemetry.npz`, 1,370 windows, **83 MB** — under GitHub's 100 MB limit) is included in `06_Digital_Twin_Prototype/backend/` so the Digital Twin prototype runs out-of-the-box.
* **Origin / Access:** Published experimental benchmark associated with Svendsen et al. (2022). Raw HDF5 access is maintained locally in the researcher's development workspace (`Dataset/data_100Hz.h5`).

---

## 2. Instrumentation & Recording Specifications

| Attribute | Specification |
| :--- | :--- |
| **Total Physical Runs** | 50 full-scale experimental test runs |
| **Total Duration** | 38,187.6 seconds (~10.6 hours of multi-channel time series) |
| **Sampling Frequency ($f_s$)** | 100.0 Hz (Nyquist frequency = 50.0 Hz) |
| **Active Accelerometer Channels** | 16 channels: 12 vertical ($z$-axis) and 4 transverse ($y$-axis) |
| **Channel Ordering** | `AG01-y`, `AG01-z`, `AG03-z`, `AG04-z`, `AG05-y`, `AG05-z`, `AG06-z`, `AG07-y`, `AG07-z`, `AG11-z`, `AG12-z`, `AG13-z`, `AG14-y`, `AG14-z`, `AG15-z`, `AG17-z` |
| **Window Length** | 5.0 seconds (500 samples per window at 100 Hz) |

---

## 3. Structural Condition Labels (Binary Task)

* **Class 0 — Undamaged / Healthy (`UDS`, 10 runs):**
  * Includes quiet ambient/sine-sweep baseline runs (`SM`) and dynamic ambient + live train-crossing runs (`NM`).
* **Class 1 — Damaged (`DS1`–`DS8`, 40 runs):**
  * 8 progressively severe artificial damage states spanning minor deck/cross-beam alterations, clamped expansion bearing (`DS4`), fastener/stringer disconnections, and primary truss diagonal/chord severance (`DS5`–`DS8`).

---

## 4. Locked Evaluation Partition (Protocol B)

To eliminate temporal autocorrelation leakage between adjacent windows, all experiments use **Protocol B** (strict physical run-disjoint split):

* **Training Partition (40 runs):** 8 healthy runs + 32 damaged runs $\rightarrow$ **10,932 windows** (50% overlap stride: 2,104 Healthy, 8,828 Damaged).
* **Independent Held-Out Test Partition (10 runs):** 2 healthy runs + 8 damaged runs $\rightarrow$ **1,370 non-overlapping windows** (313 Healthy [22.85%], 1,057 Damaged [77.15%]).
* **Run Overlap:** $\text{Train Runs} \cap \text{Test Runs} = \emptyset$.

Full per-run metadata is recorded in `05_Experimental_Results/Evaluation_Metrics/dataset_records_metadata.csv` and `dataset_summary.json`.

