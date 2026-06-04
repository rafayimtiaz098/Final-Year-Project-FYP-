# =============================================================================
# FILE 5/14 — utils/simulation.py
# PURPOSE : Generate realistic synthetic network traffic (normal + 5 attack
#           types) for the live simulation page.
#
# Each generator function returns a pandas DataFrame with the same columns
# as the CICIDS2017 feature set, using realistic statistical ranges.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import random
import numpy as np
import pandas as pd


# =============================================================================
# SECTION 1 — NORMAL TRAFFIC
# Balanced packets, moderate rates, standard TCP window sizes
# =============================================================================

def generate_normal_traffic(n=1):
    """Generate n rows of normal (BENIGN) network flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(50000, 5000000),
            'Total Fwd Packets'      : random.randint(5, 50),
            'Total Backward Packets' : random.randint(4, 48),
            'Total Length of Fwd Packets': random.uniform(200, 5000),
            'Total Length of Bwd Packets': random.uniform(200, 5000),
            'Fwd Packet Length Max'  : random.uniform(100, 1500),
            'Fwd Packet Length Min'  : random.uniform(20, 100),
            'Fwd Packet Length Mean' : random.uniform(60, 800),
            'Bwd Packet Length Max'  : random.uniform(100, 1500),
            'Bwd Packet Length Mean' : random.uniform(60, 800),
            'Flow Bytes/s'           : random.uniform(100, 50000),
            'Flow Packets/s'         : random.uniform(1, 500),
            'Flow IAT Mean'          : random.uniform(1000, 500000),
            'Flow IAT Std'           : random.uniform(500, 200000),
            'Fwd IAT Total'          : random.uniform(50000, 3000000),
            'Fwd IAT Mean'           : random.uniform(1000, 400000),
            'Bwd IAT Total'          : random.uniform(50000, 3000000),
            'Bwd IAT Mean'           : random.uniform(1000, 400000),
            'SYN Flag Count'         : random.randint(0, 2),
            'RST Flag Count'         : random.randint(0, 1),
            'PSH Flag Count'         : random.randint(0, 10),
            'ACK Flag Count'         : random.randint(5, 50),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(60, 800),
            'Packet Length Std'      : random.uniform(10, 400),
            'Average Packet Size'    : random.uniform(60, 800),
            'Avg Fwd Segment Size'   : random.uniform(60, 800),
            'Avg Bwd Segment Size'   : random.uniform(60, 800),
            'Init_Win_bytes_forward' : random.choice([8192,16384,32768,65535]),
            'Init_Win_bytes_backward': random.choice([8192,16384,32768,65535]),
            'Label'                  : 'Normal',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 2 — DoS ATTACK
# Massive packet rate, tiny packets, almost no responses, high SYN count
# =============================================================================

def generate_dos_traffic(n=1):
    """Generate n rows of DoS (Denial-of-Service) attack flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(1000, 100000),
            'Total Fwd Packets'      : random.randint(500, 5000),
            'Total Backward Packets' : random.randint(0, 5),
            'Total Length of Fwd Packets': random.uniform(50000, 500000),
            'Total Length of Bwd Packets': random.uniform(0, 100),
            'Fwd Packet Length Max'  : random.uniform(60, 100),
            'Fwd Packet Length Min'  : random.uniform(40, 60),
            'Fwd Packet Length Mean' : random.uniform(40, 80),
            'Bwd Packet Length Max'  : random.uniform(0, 60),
            'Bwd Packet Length Mean' : random.uniform(0, 40),
            'Flow Bytes/s'           : random.uniform(500000, 5000000),
            'Flow Packets/s'         : random.uniform(10000, 100000),
            'Flow IAT Mean'          : random.uniform(10, 500),
            'Flow IAT Std'           : random.uniform(5, 100),
            'Fwd IAT Total'          : random.uniform(100, 5000),
            'Fwd IAT Mean'           : random.uniform(10, 200),
            'Bwd IAT Total'          : 0,
            'Bwd IAT Mean'           : 0,
            'SYN Flag Count'         : random.randint(100, 1000),
            'RST Flag Count'         : random.randint(0, 10),
            'PSH Flag Count'         : random.randint(0, 5),
            'ACK Flag Count'         : random.randint(0, 20),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(40, 80),
            'Packet Length Std'      : random.uniform(0, 20),
            'Average Packet Size'    : random.uniform(40, 80),
            'Avg Fwd Segment Size'   : random.uniform(40, 80),
            'Avg Bwd Segment Size'   : 0,
            'Init_Win_bytes_forward' : random.randint(1024, 4096),
            'Init_Win_bytes_backward': 0,
            'Label'                  : 'DoS Attack',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 3 — DDoS ATTACK
# Extreme packet/byte rates from many sources simultaneously
# =============================================================================

def generate_ddos_traffic(n=1):
    """Generate n rows of DDoS attack flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(500, 50000),
            'Total Fwd Packets'      : random.randint(1000, 10000),
            'Total Backward Packets' : random.randint(0, 3),
            'Total Length of Fwd Packets': random.uniform(100000, 1000000),
            'Total Length of Bwd Packets': random.uniform(0, 50),
            'Fwd Packet Length Max'  : random.uniform(40, 80),
            'Fwd Packet Length Min'  : random.uniform(20, 40),
            'Fwd Packet Length Mean' : random.uniform(30, 60),
            'Bwd Packet Length Max'  : 0,
            'Bwd Packet Length Mean' : 0,
            'Flow Bytes/s'           : random.uniform(1000000, 10000000),
            'Flow Packets/s'         : random.uniform(50000, 500000),
            'Flow IAT Mean'          : random.uniform(1, 100),
            'Flow IAT Std'           : random.uniform(1, 50),
            'Fwd IAT Total'          : random.uniform(50, 2000),
            'Fwd IAT Mean'           : random.uniform(1, 50),
            'Bwd IAT Total'          : 0,
            'Bwd IAT Mean'           : 0,
            'SYN Flag Count'         : random.randint(500, 5000),
            'RST Flag Count'         : random.randint(0, 5),
            'PSH Flag Count'         : 0,
            'ACK Flag Count'         : random.randint(0, 10),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(30, 60),
            'Packet Length Std'      : random.uniform(0, 10),
            'Average Packet Size'    : random.uniform(30, 60),
            'Avg Fwd Segment Size'   : random.uniform(30, 60),
            'Avg Bwd Segment Size'   : 0,
            'Init_Win_bytes_forward' : random.randint(512, 2048),
            'Init_Win_bytes_backward': 0,
            'Label'                  : 'DDoS Attack',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 4 — PORT SCAN
# Very short flows, 1-2 packets per port probe, SYN + RST pattern
# =============================================================================

def generate_port_scan_traffic(n=1):
    """Generate n rows of port-scanning attack flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(100, 10000),
            'Total Fwd Packets'      : random.randint(1, 5),
            'Total Backward Packets' : random.randint(0, 2),
            'Total Length of Fwd Packets': random.uniform(40, 200),
            'Total Length of Bwd Packets': random.uniform(0, 100),
            'Fwd Packet Length Max'  : random.uniform(40, 80),
            'Fwd Packet Length Min'  : random.uniform(40, 60),
            'Fwd Packet Length Mean' : random.uniform(40, 70),
            'Bwd Packet Length Max'  : random.uniform(0, 80),
            'Bwd Packet Length Mean' : random.uniform(0, 60),
            'Flow Bytes/s'           : random.uniform(1000, 50000),
            'Flow Packets/s'         : random.uniform(100, 5000),
            'Flow IAT Mean'          : random.uniform(100, 5000),
            'Flow IAT Std'           : random.uniform(50, 2000),
            'Fwd IAT Total'          : random.uniform(100, 5000),
            'Fwd IAT Mean'           : random.uniform(100, 3000),
            'Bwd IAT Total'          : 0,
            'Bwd IAT Mean'           : 0,
            'SYN Flag Count'         : random.randint(1, 3),
            'RST Flag Count'         : random.randint(1, 3),
            'PSH Flag Count'         : 0,
            'ACK Flag Count'         : random.randint(0, 2),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(40, 70),
            'Packet Length Std'      : random.uniform(0, 20),
            'Average Packet Size'    : random.uniform(40, 70),
            'Avg Fwd Segment Size'   : random.uniform(40, 70),
            'Avg Bwd Segment Size'   : random.uniform(0, 60),
            'Init_Win_bytes_forward' : random.randint(1024, 8192),
            'Init_Win_bytes_backward': random.randint(0, 4096),
            'Label'                  : 'Port Scan',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 5 — BRUTE FORCE
# Repeated login attempts — many uniform flows to the same port
# =============================================================================

def generate_brute_force_traffic(n=1):
    """Generate n rows of brute-force (FTP/SSH) attack flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(100000, 2000000),
            'Total Fwd Packets'      : random.randint(10, 30),
            'Total Backward Packets' : random.randint(8, 28),
            'Total Length of Fwd Packets': random.uniform(500, 3000),
            'Total Length of Bwd Packets': random.uniform(400, 2500),
            'Fwd Packet Length Max'  : random.uniform(100, 400),
            'Fwd Packet Length Min'  : random.uniform(40, 80),
            'Fwd Packet Length Mean' : random.uniform(60, 200),
            'Bwd Packet Length Max'  : random.uniform(100, 400),
            'Bwd Packet Length Mean' : random.uniform(60, 200),
            'Flow Bytes/s'           : random.uniform(500, 10000),
            'Flow Packets/s'         : random.uniform(10, 200),
            'Flow IAT Mean'          : random.uniform(10000, 100000),
            'Flow IAT Std'           : random.uniform(5000, 50000),
            'Fwd IAT Total'          : random.uniform(100000, 1500000),
            'Fwd IAT Mean'           : random.uniform(10000, 100000),
            'Bwd IAT Total'          : random.uniform(100000, 1500000),
            'Bwd IAT Mean'           : random.uniform(10000, 100000),
            'SYN Flag Count'         : random.randint(1, 3),
            'RST Flag Count'         : random.randint(0, 2),
            'PSH Flag Count'         : random.randint(5, 20),
            'ACK Flag Count'         : random.randint(10, 30),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(60, 200),
            'Packet Length Std'      : random.uniform(10, 100),
            'Average Packet Size'    : random.uniform(60, 200),
            'Avg Fwd Segment Size'   : random.uniform(60, 200),
            'Avg Bwd Segment Size'   : random.uniform(60, 200),
            'Init_Win_bytes_forward' : random.randint(8192, 32768),
            'Init_Win_bytes_backward': random.randint(8192, 32768),
            'Label'                  : 'Brute Force',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 6 — WEB ATTACK (SQL Injection / XSS)
# Large payload packets, high PSH flag count (HTTP data push)
# =============================================================================

def generate_web_attack_traffic(n=1):
    """Generate n rows of web-attack (SQL Injection / XSS) flow records."""
    rows = []
    for _ in range(n):
        rows.append({
            'Flow Duration'          : random.uniform(500000, 5000000),
            'Total Fwd Packets'      : random.randint(5, 20),
            'Total Backward Packets' : random.randint(4, 18),
            'Total Length of Fwd Packets': random.uniform(2000, 20000),
            'Total Length of Bwd Packets': random.uniform(1000, 10000),
            'Fwd Packet Length Max'  : random.uniform(800, 1500),
            'Fwd Packet Length Min'  : random.uniform(100, 300),
            'Fwd Packet Length Mean' : random.uniform(400, 1000),
            'Bwd Packet Length Max'  : random.uniform(500, 1200),
            'Bwd Packet Length Mean' : random.uniform(200, 600),
            'Flow Bytes/s'           : random.uniform(2000, 30000),
            'Flow Packets/s'         : random.uniform(5, 100),
            'Flow IAT Mean'          : random.uniform(50000, 500000),
            'Flow IAT Std'           : random.uniform(20000, 200000),
            'Fwd IAT Total'          : random.uniform(200000, 3000000),
            'Fwd IAT Mean'           : random.uniform(50000, 400000),
            'Bwd IAT Total'          : random.uniform(200000, 3000000),
            'Bwd IAT Mean'           : random.uniform(50000, 400000),
            'SYN Flag Count'         : random.randint(1, 2),
            'RST Flag Count'         : 0,
            'PSH Flag Count'         : random.randint(10, 30),
            'ACK Flag Count'         : random.randint(10, 30),
            'URG Flag Count'         : 0,
            'Packet Length Mean'     : random.uniform(300, 800),
            'Packet Length Std'      : random.uniform(100, 400),
            'Average Packet Size'    : random.uniform(300, 800),
            'Avg Fwd Segment Size'   : random.uniform(400, 1000),
            'Avg Bwd Segment Size'   : random.uniform(200, 600),
            'Init_Win_bytes_forward' : random.randint(16384, 65535),
            'Init_Win_bytes_backward': random.randint(16384, 65535),
            'Label'                  : 'Web Attack',
            'Timestamp'              : pd.Timestamp.now(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# SECTION 7 — MIXED TRAFFIC GENERATOR
# Produce a realistic mix of normal + all attack types
# =============================================================================

def generate_mixed_traffic(n_total=100, attack_ratio=0.3):
    """
    Return a shuffled DataFrame mixing normal and attack traffic.

    Args:
        n_total      : total number of rows
        attack_ratio : fraction that should be attack rows (default 30%)
    """
    n_normal  = int(n_total * (1 - attack_ratio))
    n_attacks = n_total - n_normal
    n_each    = max(1, n_attacks // 5)

    frames = [
        generate_normal_traffic(n_normal),
        generate_dos_traffic(n_each),
        generate_ddos_traffic(n_each),
        generate_port_scan_traffic(n_each),
        generate_brute_force_traffic(n_each),
        generate_web_attack_traffic(max(1, n_attacks - 4 * n_each)),
    ]
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1).reset_index(drop=True)


# =============================================================================
# SECTION 8 — ATTACK GENERATORS MAP (used by Live Simulation page)
# =============================================================================

ATTACK_GENERATORS = {
    'DoS Attack'  : generate_dos_traffic,
    'DDoS Attack' : generate_ddos_traffic,
    'Port Scan'   : generate_port_scan_traffic,
    'Brute Force' : generate_brute_force_traffic,
    'Web Attack'  : generate_web_attack_traffic,
}
