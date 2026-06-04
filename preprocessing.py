# =============================================================================
# FILE 4/14 — utils/preprocessing.py
# PURPOSE : Load CICIDS2017 CSV files, clean them, encode labels, scale
#           features, split into train/test, and save everything to disk.
#
# PIPELINE ORDER:
#   load_raw_data()  →  clean_data()  →  process_labels()
#   →  prepare_features()  →  split_data()  →  save_preprocessed()
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

# import os
# import numpy as np
# import pandas as pd
# import joblib
# from sklearn.preprocessing  import LabelEncoder, StandardScaler
# from sklearn.model_selection import train_test_split


# # =============================================================================
# # SECTION 1 — CONSTANTS
# # =============================================================================

# # 30 most informative network-flow features from CICIDS2017
# SELECTED_FEATURES = [
#     ' Flow Duration',             ' Total Fwd Packets',
#     ' Total Backward Packets',    ' Total Length of Fwd Packets',
#     ' Total Length of Bwd Packets',' Fwd Packet Length Max',
#     ' Fwd Packet Length Min',     ' Fwd Packet Length Mean',
#     ' Bwd Packet Length Max',     ' Bwd Packet Length Mean',
#     ' Flow Bytes/s',              ' Flow Packets/s',
#     ' Flow IAT Mean',             ' Flow IAT Std',
#     ' Fwd IAT Total',             ' Fwd IAT Mean',
#     ' Bwd IAT Total',             ' Bwd IAT Mean',
#     ' SYN Flag Count',            ' RST Flag Count',
#     ' PSH Flag Count',            ' ACK Flag Count',
#     ' URG Flag Count',            ' Packet Length Mean',
#     ' Packet Length Std',         ' Average Packet Size',
#     ' Avg Fwd Segment Size',      ' Avg Bwd Segment Size',
#     ' Init_Win_bytes_forward',    ' Init_Win_bytes_backward',
# ]

# # Map verbose CICIDS2017 attack names → short readable names
# LABEL_MAP = {
#     'BENIGN'                            : 'Normal',
#     'DoS Hulk'                          : 'DoS Attack',
#     'DoS GoldenEye'                     : 'DoS Attack',
#     'DoS slowloris'                     : 'DoS Attack',
#     'DoS Slowhttptest'                  : 'DoS Attack',
#     'DDoS'                              : 'DDoS Attack',
#     'PortScan'                          : 'Port Scan',
#     'FTP-Patator'                       : 'Brute Force',
#     'SSH-Patator'                       : 'Brute Force',
#     'Web Attack \x96 Brute Force'       : 'Web Attack',
#     'Web Attack \x96 XSS'               : 'Web Attack',
#     'Web Attack \x96 Sql Injection'     : 'SQL Injection',
#     'Bot'                               : 'Botnet',
#     'Infiltration'                      : 'Infiltration',
#     'Heartbleed'                        : 'Heartbleed',
#     # demo dataset labels (already short)
#     'DoS Hulk'                          : 'DoS Attack',
#     'Web Attack'                        : 'Web Attack',
# }


# # =============================================================================
# # SECTION 2 — LOAD RAW DATA
# # Reads every CSV file inside data/raw/ and merges them
# # =============================================================================

# def load_raw_data(data_dir='data/raw'):
#     """
#     Load all CSV files from data_dir into one combined DataFrame.
#     CICIDS2017 is split across several daily CSV files — we merge them all.
#     """
#     csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

#     if not csv_files:
#         raise FileNotFoundError(
#             f"No CSV files found in '{data_dir}'.\n"
#             "Run:  python setup_dataset.py --demo\n"
#             "OR download CICIDS2017 from Kaggle and place CSVs in data/raw/")

#     print(f"[+] Found {len(csv_files)} CSV file(s) in {data_dir}/")
#     frames = []
#     for fname in csv_files:
#         path = os.path.join(data_dir, fname)
#         print(f"    Loading: {fname}")
#         frames.append(pd.read_csv(path, low_memory=False))

#     df = pd.concat(frames, ignore_index=True)
#     print(f"[+] Total rows loaded : {len(df):,}")
#     print(f"[+] Total columns     : {len(df.columns)}")
#     return df


# # =============================================================================
# # SECTION 3 — CLEAN DATA
# # Remove NaN, Infinite values and strip column-name whitespace
# # =============================================================================

# def clean_data(df):
#     """
#     Clean the raw DataFrame:
#     - Strip leading/trailing spaces from column names
#     - Replace Inf/-Inf with NaN (common in flow-rate columns)
#     - Drop rows that contain any NaN
#     """
#     print("\n[+] Cleaning data ...")
#     before = len(df)

#     df.columns = df.columns.str.strip()             # remove name spaces
#     df.replace([np.inf, -np.inf], np.nan, inplace=True)
#     df.dropna(inplace=True)

#     removed = before - len(df)
#     print(f"    Removed {removed:,} invalid rows  |  Remaining: {len(df):,}")
#     return df


# # =============================================================================
# # SECTION 4 — PROCESS LABELS
# # Map raw attack names → short names, then encode to integers
# # =============================================================================

# def process_labels(df):
#     print("\n[+] Processing labels ...")

#     # Strip ALL column name spaces first
#     df.columns = df.columns.str.strip()

#     # Find the label column — could be 'Label', ' Label', 'label' etc.
#     label_col = None
#     for col in df.columns:
#         if col.strip().lower() == 'label':
#             label_col = col
#             break

#     if label_col is None:
#         print("    Available columns:", list(df.columns))
#         raise KeyError("Could not find Label column in dataset!")

#     # Rename it to clean 'Label'
#     df.rename(columns={label_col: 'Label'}, inplace=True)

#     # Apply friendly label map
#     df['Label'] = df['Label'].map(lambda x: LABEL_MAP.get(x, x))

#     print("    Class distribution:")
#     for lbl, cnt in df['Label'].value_counts().items():
#         print(f"      {lbl:<20} {cnt:>8,}")

#     # Encode strings to numbers
#     le = LabelEncoder()
#     df['Label_Encoded'] = le.fit_transform(df['Label'])
#     print(f"\n    Encoded classes: {list(le.classes_)}")

#     return df, le, list(le.classes_)

# # =============================================================================
# # SECTION 5 — FEATURE SELECTION & SCALING
# # Pick the 30 informative columns and normalise them
# # =============================================================================

# def prepare_features(df):
#     """
#     Select the 30 SELECTED_FEATURES (fall back to all numeric if missing),
#     then apply StandardScaler so every feature has mean=0, std=1.
#     Scaling is essential for SVM and Neural Network performance.
#     """
#     print("\n[+] Preparing features ...")

#     df.columns = df.columns.str.strip()
#     available = [f.strip() for f in SELECTED_FEATURES if f.strip() in df.columns]

#     if not available:
#         # Fallback: use every numeric column except label columns
#         available = [c for c in df.select_dtypes(include=[np.number]).columns
#                      if 'Label' not in c]

#     print(f"    Using {len(available)} features")

#     X = df[available].values.astype(np.float32)
#     y = df['Label_Encoded'].values

#     scaler   = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     return X_scaled, y, scaler, available


# # =============================================================================
# # SECTION 6 — TRAIN / TEST SPLIT
# # 80 % training, 20 % testing (stratified to keep class ratios equal)
# # =============================================================================

# def split_data(X, y, test_size=0.2, random_state=42):
#     """
#     Split dataset into training and testing subsets.
#     stratify=y ensures each attack type is proportionally represented
#     in both the training and test sets.
#     """
#     print(f"\n[+] Splitting data: 80% train / 20% test  (stratified)")
#     X_tr, X_te, y_tr, y_te = train_test_split(
#         X, y, test_size=test_size,
#         random_state=random_state, stratify=y)
#     print(f"    Train: {len(X_tr):,} samples")
#     print(f"    Test : {len(X_te):,} samples")
#     return X_tr, X_te, y_tr, y_te


# # =============================================================================
# # SECTION 7 — SAVE & LOAD PREPROCESSED ARRAYS
# # =============================================================================

# def save_preprocessed(X_tr, X_te, y_tr, y_te,
#                        scaler, le, feature_names,
#                        save_dir='data/processed'):
#     """Save numpy arrays and sklearn objects to disk for later re-use."""
#     os.makedirs(save_dir, exist_ok=True)
#     np.save(os.path.join(save_dir, 'X_train.npy'), X_tr)
#     np.save(os.path.join(save_dir, 'X_test.npy'),  X_te)
#     np.save(os.path.join(save_dir, 'y_train.npy'), y_tr)
#     np.save(os.path.join(save_dir, 'y_test.npy'),  y_te)
#     joblib.dump(scaler,        os.path.join(save_dir, 'scaler.pkl'))
#     joblib.dump(le,            os.path.join(save_dir, 'label_encoder.pkl'))
#     joblib.dump(feature_names, os.path.join(save_dir, 'feature_names.pkl'))
#     print(f"\n[+] Preprocessed data saved → {save_dir}/")


# def load_preprocessed(save_dir='data/processed'):
#     """Load previously saved preprocessed arrays and objects."""
#     X_tr = np.load(os.path.join(save_dir, 'X_train.npy'))
#     X_te = np.load(os.path.join(save_dir, 'X_test.npy'))
#     y_tr = np.load(os.path.join(save_dir, 'y_train.npy'))
#     y_te = np.load(os.path.join(save_dir, 'y_test.npy'))
#     scaler       = joblib.load(os.path.join(save_dir, 'scaler.pkl'))
#     le           = joblib.load(os.path.join(save_dir, 'label_encoder.pkl'))
#     feature_names= joblib.load(os.path.join(save_dir, 'feature_names.pkl'))
#     return X_tr, X_te, y_tr, y_te, scaler, le, feature_names


# # =============================================================================
# # SECTION 8 — FULL PIPELINE (convenience wrapper)
# # =============================================================================

# def full_preprocessing_pipeline(data_dir='data/raw'):
#     """Run every step in order and return ready-to-train arrays."""
#     df                              = load_raw_data(data_dir)
#     df                              = clean_data(df)
#     df, le, label_names             = process_labels(df)
#     X, y, scaler, feature_names     = prepare_features(df)
#     X_tr, X_te, y_tr, y_te         = split_data(X, y)
#     save_preprocessed(X_tr, X_te, y_tr, y_te, scaler, le, feature_names)
#     return X_tr, X_te, y_tr, y_te, scaler, le, feature_names


# =============================================================================
# FILE 4/14 — utils/preprocessing.py  (FIXED VERSION)
# PURPOSE : Load CICIDS2017 CSV files, clean, encode labels, scale features,
#           split into train/test, and save everything to disk.
#
# FIX     : Auto-detects Label column regardless of name, spacing, or case.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# =============================================================================
# SECTION 1 — CONSTANTS
# =============================================================================

# 30 most informative network-flow features from CICIDS2017
SELECTED_FEATURES = [
    'Flow Duration',             'Total Fwd Packets',
    'Total Backward Packets',    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets','Fwd Packet Length Max',
    'Fwd Packet Length Min',     'Fwd Packet Length Mean',
    'Bwd Packet Length Max',     'Bwd Packet Length Mean',
    'Flow Bytes/s',              'Flow Packets/s',
    'Flow IAT Mean',             'Flow IAT Std',
    'Fwd IAT Total',             'Fwd IAT Mean',
    'Bwd IAT Total',             'Bwd IAT Mean',
    'SYN Flag Count',            'RST Flag Count',
    'PSH Flag Count',            'ACK Flag Count',
    'URG Flag Count',            'Packet Length Mean',
    'Packet Length Std',         'Average Packet Size',
    'Avg Fwd Segment Size',      'Avg Bwd Segment Size',
    'Init_Win_bytes_forward',    'Init_Win_bytes_backward',
]

# Map verbose CICIDS2017 attack names to short readable names
LABEL_MAP = {
    'BENIGN'                            : 'Normal',
    'DoS Hulk'                          : 'DoS Attack',
    'DoS GoldenEye'                     : 'DoS Attack',
    'DoS slowloris'                     : 'DoS Attack',
    'DoS Slowhttptest'                  : 'DoS Attack',
    'DDoS'                              : 'DDoS Attack',
    'PortScan'                          : 'Port Scan',
    'FTP-Patator'                       : 'Brute Force',
    'SSH-Patator'                       : 'Brute Force',
    'Web Attack \x96 Brute Force'       : 'Web Attack',
    'Web Attack \x96 XSS'               : 'Web Attack',
    'Web Attack \x96 Sql Injection'     : 'SQL Injection',
    'Web Attack Brute Force'            : 'Web Attack',
    'Web Attack XSS'                    : 'Web Attack',
    'Web Attack Sql Injection'          : 'SQL Injection',
    'Bot'                               : 'Botnet',
    'Infiltration'                      : 'Infiltration',
    'Heartbleed'                        : 'Heartbleed',
    'Normal'                            : 'Normal',
    'normal'                            : 'Normal',
    'attack'                            : 'DoS Attack',
}

# All possible label column names used across different CICIDS2017 uploads
LABEL_COLUMN_NAMES = [
    'label', 'Label', ' Label', 'LABEL',
    'class', 'Class', ' Class', 'CLASS',
    'attack_cat', 'Attack_cat', 'Attack Cat',
    'category', 'Category',
    'target', 'Target',
    'y', 'Y',
]


# =============================================================================
# SECTION 2 — FIND LABEL COLUMN
# Searches every possible label column name automatically
# =============================================================================

def find_label_column(df):
    """
    Automatically find the label/target column in the DataFrame.
    Checks all known column name variants used in CICIDS2017 uploads.

    Returns the actual column name found, or raises a clear error.
    """
    # Strip spaces from all column names first
    df.columns = df.columns.str.strip()

    # Check against known label column names
    for candidate in LABEL_COLUMN_NAMES:
        if candidate.strip() in df.columns:
            print(f"    Found label column: '{candidate.strip()}'")
            return candidate.strip()

    # Fuzzy match — check if any column contains 'label' or 'class'
    for col in df.columns:
        if col.strip().lower() in ['label','class','attack_cat',
                                    'category','target']:
            print(f"    Found label column: '{col.strip()}'")
            return col.strip()

    # Last resort — assume the LAST column is the label
    # (true for most CICIDS2017 variants)
    last_col = df.columns[-1].strip()
    print(f"    WARNING: Could not find standard label column.")
    print(f"    Using last column as label: '{last_col}'")
    print(f"    All columns: {list(df.columns)}")
    return last_col


# =============================================================================
# SECTION 3 — LOAD RAW DATA
# =============================================================================

def load_raw_data(data_dir='data/raw'):
    """
    Load all CSV files from data_dir into one combined DataFrame.
    """
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'.\n"
            "Run:  python setup_dataset.py --demo\n"
            "OR download CICIDS2017 from Kaggle and place CSVs in data/raw/")

    print(f"[+] Found {len(csv_files)} CSV file(s) in {data_dir}/")
    frames = []
    for fname in csv_files:
        path = os.path.join(data_dir, fname)
        print(f"    Loading: {fname}")
        frames.append(pd.read_csv(path, low_memory=False))

    df = pd.concat(frames, ignore_index=True)

    # Strip ALL column name spaces immediately after loading
    df.columns = df.columns.str.strip()

    print(f"[+] Total rows   : {len(df):,}")
    print(f"[+] Total columns: {len(df.columns)}")
    print(f"[+] Last 5 columns (label is usually last): {list(df.columns[-5:])}")
    return df


# =============================================================================
# SECTION 4 — CLEAN DATA
# =============================================================================

def clean_data(df):
    """
    Clean the raw DataFrame:
    - Strip column name spaces
    - Replace Inf/-Inf with NaN
    - Drop rows with NaN
    """
    print("\n[+] Cleaning data ...")
    before = len(df)

    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    removed = before - len(df)
    print(f"    Removed {removed:,} invalid rows | Remaining: {len(df):,}")
    return df


# =============================================================================
# SECTION 5 — PROCESS LABELS
# =============================================================================

def process_labels(df):
    """
    1. Auto-detect the label column (handles any column name variant).
    2. Apply LABEL_MAP to shorten verbose attack names.
    3. Use LabelEncoder to convert strings to integers for sklearn.
    """
    print("\n[+] Processing labels ...")

    # Strip spaces from column names
    df.columns = df.columns.str.strip()

    # Auto-detect label column
    label_col = find_label_column(df)

    # Rename to clean 'Label'
    df.rename(columns={label_col: 'Label'}, inplace=True)

    # Strip spaces from label values too
    df['Label'] = df['Label'].astype(str).str.strip()

    # Apply friendly label map (keep unknown labels as-is)
    df['Label'] = df['Label'].map(lambda x: LABEL_MAP.get(x, x))

    print("    Class distribution:")
    for lbl, cnt in df['Label'].value_counts().items():
        print(f"      {lbl:<20} {cnt:>8,}")

    # Encode strings to integers
    le = LabelEncoder()
    df['Label_Encoded'] = le.fit_transform(df['Label'])
    print(f"\n    Encoded classes: {list(le.classes_)}")

    return df, le, list(le.classes_)


# =============================================================================
# SECTION 6 — FEATURE SELECTION & SCALING
# =============================================================================

def prepare_features(df):
    """
    Select the 30 SELECTED_FEATURES (falls back to all numeric if missing),
    then apply StandardScaler.
    """
    print("\n[+] Preparing features ...")

    df.columns = df.columns.str.strip()

    # Match features stripping spaces from both sides
    available = []
    for f in SELECTED_FEATURES:
        f_clean = f.strip()
        if f_clean in df.columns:
            available.append(f_clean)

    if not available:
        # Fallback: all numeric columns except label
        available = [c for c in df.select_dtypes(include=[np.number]).columns
                     if 'label' not in c.lower() and 'encoded' not in c.lower()]

    print(f"    Using {len(available)} features")

    X = df[available].values.astype(np.float32)
    y = df['Label_Encoded'].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, available


# =============================================================================
# SECTION 7 — TRAIN / TEST SPLIT
# =============================================================================

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data 80% train / 20% test, stratified."""
    print(f"\n[+] Splitting: 80% train / 20% test")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size,
        random_state=random_state, stratify=y)
    print(f"    Train: {len(X_tr):,}")
    print(f"    Test : {len(X_te):,}")
    return X_tr, X_te, y_tr, y_te


# =============================================================================
# SECTION 8 — SAVE & LOAD
# =============================================================================

def save_preprocessed(X_tr, X_te, y_tr, y_te,
                       scaler, le, feature_names,
                       save_dir='data/processed'):
    """Save arrays and objects to disk."""
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, 'X_train.npy'), X_tr)
    np.save(os.path.join(save_dir, 'X_test.npy'),  X_te)
    np.save(os.path.join(save_dir, 'y_train.npy'), y_tr)
    np.save(os.path.join(save_dir, 'y_test.npy'),  y_te)
    joblib.dump(scaler,        os.path.join(save_dir, 'scaler.pkl'))
    joblib.dump(le,            os.path.join(save_dir, 'label_encoder.pkl'))
    joblib.dump(feature_names, os.path.join(save_dir, 'feature_names.pkl'))
    print(f"\n[+] Saved to {save_dir}/")


def load_preprocessed(save_dir='data/processed'):
    """Load previously saved arrays and objects."""
    X_tr = np.load(os.path.join(save_dir, 'X_train.npy'))
    X_te = np.load(os.path.join(save_dir, 'X_test.npy'))
    y_tr = np.load(os.path.join(save_dir, 'y_train.npy'))
    y_te = np.load(os.path.join(save_dir, 'y_test.npy'))
    scaler        = joblib.load(os.path.join(save_dir, 'scaler.pkl'))
    le            = joblib.load(os.path.join(save_dir, 'label_encoder.pkl'))
    feature_names = joblib.load(os.path.join(save_dir, 'feature_names.pkl'))
    return X_tr, X_te, y_tr, y_te, scaler, le, feature_names


# =============================================================================
# SECTION 9 — FULL PIPELINE
# =============================================================================

def full_preprocessing_pipeline(data_dir='data/raw'):
    """Run every step in order and return ready-to-train arrays."""
    df                           = load_raw_data(data_dir)
    df                           = clean_data(df)
    df, le, label_names          = process_labels(df)
    X, y, scaler, feature_names  = prepare_features(df)
    X_tr, X_te, y_tr, y_te      = split_data(X, y)
    save_preprocessed(X_tr, X_te, y_tr, y_te, scaler, le, feature_names)
    return X_tr, X_te, y_tr, y_te, scaler, le, feature_names