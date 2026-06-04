# =============================================================================
# FILE 2/14 — setup_dataset.py
# PURPOSE : Creates all project folders and generates a synthetic demo dataset
#           so you can test the app without downloading CICIDS2017 first.
#
# HOW TO RUN:
#   python setup_dataset.py --demo     ← instant demo data (no internet needed)
#   python setup_dataset.py            ← just shows download instructions
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os
import argparse
import numpy as np
import pandas as pd


# =============================================================================
# SECTION 1 — CREATE DIRECTORY STRUCTURE
# =============================================================================

def create_directories():
    """Create every folder the project needs."""
    dirs = [
        'data/raw',
        'data/processed',
        'models/saved',
        'models/results',
        'notebooks',
    ]
    print("[1] Creating project folders...")
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"    ✓ {d}/")
    print()


# =============================================================================
# SECTION 2 — DATASET DOWNLOAD INSTRUCTIONS
# =============================================================================

def print_download_instructions():
    """Print step-by-step Kaggle download instructions."""
    print("=" * 60)
    print("  DATASET — CICIDS2017  (free on Kaggle)")
    print("=" * 60)
    print()
    print("Option 1 (Recommended — already cleaned):")
    print("  https://www.kaggle.com/datasets/ericanacletoribeiro/"
          "cicids2017-cleaned-and-preprocessed")
    print()
    print("Option 2 (Official full dataset):")
    print("  https://www.kaggle.com/datasets/cicdataset/cicids2017")
    print()
    print("Steps:")
    print("  1. Open either link above")
    print("  2. Sign in / register free Kaggle account")
    print("  3. Click Download button")
    print("  4. Extract the .zip file")
    print("  5. Copy all .csv files into:  data/raw/")
    print()
    print("=" * 60)
    print()


# =============================================================================
# SECTION 3 — GENERATE SYNTHETIC DEMO DATASET
# Produces realistic-looking network traffic data so you can run and test
# the entire pipeline without the real CICIDS2017 dataset.
# FOR TESTING ONLY — use real data for FYP submission.
# =============================================================================

def generate_demo_dataset(n_samples=8000,
                          output_path='data/raw/DEMO_dataset.csv'):
    """
    Generate a synthetic network traffic dataset.

    Six classes are created with different statistical profiles that
    mimic real CICIDS2017 distributions:
        BENIGN, DoS Hulk, DDoS, PortScan, FTP-Patator, Web Attack

    Args:
        n_samples  : total rows to generate
        output_path: where to save the CSV
    """
    print("[2] Generating demo dataset ...")

    rng = np.random.RandomState(42)

    # ── Feature list (must match SELECTED_FEATURES in preprocessing.py) ──────
    FEATURES = [
        ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets',
        ' Total Length of Fwd Packets', ' Total Length of Bwd Packets',
        ' Fwd Packet Length Max', ' Fwd Packet Length Min',
        ' Fwd Packet Length Mean', ' Bwd Packet Length Max',
        ' Bwd Packet Length Mean', ' Flow Bytes/s', ' Flow Packets/s',
        ' Flow IAT Mean', ' Flow IAT Std', ' Fwd IAT Total', ' Fwd IAT Mean',
        ' Bwd IAT Total', ' Bwd IAT Mean', ' SYN Flag Count',
        ' RST Flag Count', ' PSH Flag Count', ' ACK Flag Count',
        ' URG Flag Count', ' Packet Length Mean', ' Packet Length Std',
        ' Average Packet Size', ' Avg Fwd Segment Size',
        ' Avg Bwd Segment Size', ' Init_Win_bytes_forward',
        ' Init_Win_bytes_backward',
    ]

    # ── Per-class statistical profiles ───────────────────────────────────────
    # (means and stds tuned to match published CICIDS2017 statistics)
    profiles = {
        'BENIGN': {
            'prop': 0.50,
            'means': [2e6,20,18,2000,2000,800,50,400,800,400,
                      5000,50,2e5,1e5,1.5e6,2e5,1.5e6,2e5,
                      1,0,5,20,0,400,200,400,400,400,32768,32768],
            'stds':  [1e6,10,10,800,800,300,20,150,300,150,
                      3000,30,1e5,5e4,8e5,1e5,8e5,1e5,
                      1,1,3,10,0,150,100,150,150,150,16384,16384],
        },
        'DoS Hulk': {
            'prop': 0.12,
            'means': [5e4,1000,2,5e4,20,80,40,60,50,30,
                      2e6,4e4,200,50,1e4,100,0,0,
                      200,5,2,10,0,60,10,60,60,20,2048,0],
            'stds':  [2e4,500,2,2e4,20,20,10,15,20,10,
                      5e5,1e4,100,20,5e3,50,0,0,
                      50,3,2,5,0,15,5,15,15,5,512,0],
        },
        'DDoS': {
            'prop': 0.12,
            'means': [2e4,3000,1,1e5,5,50,30,40,0,0,
                      5e6,2e5,50,10,5e2,20,0,0,
                      1000,2,0,5,0,40,5,40,40,0,512,0],
            'stds':  [1e4,1000,1,3e4,5,15,5,10,0,0,
                      2e6,5e4,20,5,2e2,10,0,0,
                      200,1,0,2,0,10,2,10,10,0,128,0],
        },
        'PortScan': {
            'prop': 0.10,
            'means': [5000,2,1,100,50,70,40,55,60,45,
                      2e4,2e3,2e3,1e3,3e3,2e3,1e3,8e2,
                      1,1,0,1,0,55,10,55,55,45,4096,2048],
            'stds':  [2000,1,1,50,30,20,10,10,20,15,
                      5e3,5e2,1e3,5e2,1e3,8e2,5e2,3e2,
                      1,1,0,1,0,10,5,10,10,10,1024,512],
        },
        'FTP-Patator': {
            'prop': 0.08,
            'means': [8e5,15,14,1500,1200,250,60,120,220,100,
                      3000,30,5e4,2e4,6e5,5e4,5e5,4e4,
                      1,0,10,15,0,120,50,120,120,100,16384,16384],
            'stds':  [3e5,5,5,500,400,80,20,40,80,35,
                      1000,10,2e4,1e4,2e5,2e4,2e5,1e4,
                      1,0,3,5,0,40,20,40,40,30,4096,4096],
        },
        'Web Attack': {
            'prop': 0.08,
            'means': [2e6,10,8,8000,5000,1200,150,600,1000,450,
                      8000,20,2e5,1e5,1.5e6,2e5,1e6,1.5e5,
                      1,0,20,20,0,550,200,600,600,450,32768,32768],
            'stds':  [8e5,4,3,3000,2000,400,60,200,350,160,
                      3000,10,1e5,5e4,6e5,1e5,4e5,6e4,
                      1,0,7,7,0,200,80,200,200,160,8192,8192],
        },
    }

    frames = []
    for label, p in profiles.items():
        n   = int(n_samples * p['prop'])
        arr = rng.normal(loc=p['means'], scale=p['stds'], size=(n, len(FEATURES)))
        arr = np.clip(arr, 0, None)          # no negative values in network data
        df  = pd.DataFrame(arr, columns=FEATURES)
        df[' Label'] = label
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
    df_all.to_csv(output_path, index=False)

    print(f"    ✓ Saved → {output_path}")
    print(f"    ✓ Shape : {df_all.shape[0]:,} rows × {df_all.shape[1]} columns")
    print(f"    ✓ Classes:")
    for lbl, cnt in df_all[' Label'].value_counts().items():
        print(f"        {lbl:<20} {cnt:>5} rows")
    print()


# =============================================================================
# SECTION 4 — MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true',
                        help='Generate synthetic demo dataset')
    args = parser.parse_args()

    print()
    print("=" * 60)
    print("  CyberGuard AI — Project Setup")
    print("  FYP | Muhammad Rafay Imtiaz | UAF Sub Campus TTS")
    print("=" * 60)
    print()

    create_directories()

    if args.demo:
        generate_demo_dataset()
        print("[3] Setup complete!")
        print()
        print("    Next steps:")
        print("    1.  python train_model.py --fast")
        print("    2.  streamlit run app.py")
    else:
        print_download_instructions()
        print("[3] Folders ready — add CICIDS2017 CSVs to data/raw/ then run:")
        print("    python train_model.py")
    print()


if __name__ == '__main__':
    main()
