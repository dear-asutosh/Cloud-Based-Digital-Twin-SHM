#!/usr/bin/env python3
"""
inspect_hdf5.py
Inspect the HDF5 file hierarchy, keys, shapes, dtypes, attributes, and metadata.
"""

import os
import sys
import h5py
import numpy as np

H5_PATH = "Dataset/data_100Hz.h5"

def inspect():
    if not os.path.exists(H5_PATH):
        print(f"Error: {H5_PATH} does not exist.")
        sys.exit(1)

    print(f"=== Inspecting {H5_PATH} ===")
    file_size_gb = os.path.getsize(H5_PATH) / (1024**3)
    print(f"File size: {file_size_gb:.2f} GB\n")

    with h5py.File(H5_PATH, 'r') as f:
        print("--- Root Attributes ---")
        for k, v in f.attrs.items():
            print(f"  {k}: {v}")
        if not f.attrs:
            print("  (No root attributes)")

        print("\n--- Root Keys ---")
        root_keys = list(f.keys())
        print(f"Total root keys: {len(root_keys)}")
        print("Root keys:", root_keys[:30])
        if len(root_keys) > 30:
            print(f"  ... and {len(root_keys) - 30} more keys")

        print("\n--- Hierarchy Traversal (Depth 1 & 2) ---")
        for k in root_keys[:10]:
            item = f[k]
            if isinstance(item, h5py.Group):
                print(f"Group: /{k}")
                for subk in list(item.keys())[:10]:
                    subitem = item[subk]
                    if isinstance(subitem, h5py.Dataset):
                        print(f"  Dataset: /{k}/{subk} | shape: {subitem.shape} | dtype: {subitem.dtype}")
                        for ak, av in subitem.attrs.items():
                            print(f"    Attr: {ak} = {av}")
                    else:
                        print(f"  Subgroup: /{k}/{subk}")
            elif isinstance(item, h5py.Dataset):
                print(f"Dataset: /{k} | shape: {item.shape} | dtype: {item.dtype}")
                for ak, av in item.attrs.items():
                    print(f"  Attr: {ak} = {av}")

        # Check all root items types and shapes
        groups = []
        datasets = []
        for k in root_keys:
            if isinstance(f[k], h5py.Group):
                groups.append(k)
            elif isinstance(f[k], h5py.Dataset):
                datasets.append(k)
        print(f"\nSummary of root contents: {len(groups)} groups, {len(datasets)} datasets.")

        if groups:
            print(f"Groups sample: {groups[:10]}")
            # Examine first group structure
            g0 = f[groups[0]]
            print(f"Detailed structure of group '{groups[0]}':")
            print(f"  Attributes: {dict(g0.attrs)}")
            print(f"  Keys ({len(g0.keys())}): {list(g0.keys())}")
            for gk in list(g0.keys()):
                d = g0[gk]
                print(f"    Key '{gk}': type={type(d)}, shape={getattr(d, 'shape', None)}, dtype={getattr(d, 'dtype', None)}, attrs={dict(d.attrs)}")

        if datasets:
            print(f"Datasets sample: {datasets[:10]}")

if __name__ == "__main__":
    inspect()
