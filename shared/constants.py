# shared/constants.py
# Column definitions shared across services.
# Import with: from shared.constants import LANDMARK_COLS, AU_COLS, POSE_COLS, GAZE_COLS

# ── FOR dvlog-tcn (D-Vlog) — 136 dims ────────────────────────────────────────
# OpenFace x/y landmark coordinates
LANDMARK_COLS = [f'x_{i}' for i in range(68)] + [f'y_{i}' for i in range(68)]

# ── FOR mdd-adfnet (LMVD) — 45 dims ─────────────────────────────────────────
# Action Units (intensity + presence)
AU_COLS = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r', 'AU09_r',
    'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r', 'AU20_r', 'AU23_r',
    'AU25_r', 'AU26_r', 'AU45_r',
    'AU01_c', 'AU02_c', 'AU04_c', 'AU05_c', 'AU06_c', 'AU07_c', 'AU09_c',
    'AU10_c', 'AU12_c', 'AU14_c', 'AU15_c', 'AU17_c', 'AU20_c', 'AU23_c',
    'AU25_c', 'AU26_c', 'AU28_c', 'AU45_c',   # 35 cols
]
# Head pose
POSE_COLS = ['pose_Tx', 'pose_Ty', 'pose_Tz', 'pose_Rx', 'pose_Ry', 'pose_Rz']  # 6 cols
# Gaze
GAZE_COLS = ['gaze_0_x', 'gaze_0_y', 'gaze_0_z', 'gaze_1_x']                    # 4 cols
# Combined AU + pose + gaze = 35 + 6 + 4 = 45 cols
AU_POSE_GAZE_COLS = AU_COLS + POSE_COLS + GAZE_COLS
DISCLAIMER = (
    "This is a research screening tool only. It is NOT a diagnostic tool. "
    "Depression diagnosis requires clinical assessment by a licensed "
    "mental health professional."
)

RISK_BANDS = {
    "High":     {"min": 0.70, "color": "#e74c3c", "description": "Significant indicators detected"},
    "Moderate": {"min": 0.50, "color": "#f39c12", "description": "Some indicators present"},
    "Low":      {"min": 0.00, "color": "#2ecc71", "description": "Few indicators detected"},
}
