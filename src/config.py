"""Shared settings for the PAMAP2 activity recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "PAMAP2_Dataset" / "Protocol"
PROCESSED_PATH = ROOT / "data" / "windows.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
REPORTS_DIR = ROOT / "reports"

ACTIVITIES = {
    2: "Sitting",
    3: "Standing",
    4: "Walking",
    5: "Running",
    12: "Walking upstairs",
    13: "Walking downstairs",
}

# Zero-based column positions in the .dat files (wrist IMU, +-16g accelerometer)
COLUMNS = {
    1: "activity_id",
    2: "heart_rate",
    4: "acc_x",
    5: "acc_y",
    6: "acc_z",
    10: "gyro_x",
    11: "gyro_y",
    12: "gyro_z",
}
SIGNALS = ["heart_rate", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]

SAMPLING_HZ = 100
WINDOW_SIZE = 5 * SAMPLING_HZ
STEP_SIZE = WINDOW_SIZE // 2

# Never used for training or model selection
TEST_SUBJECTS = [105, 106]
RANDOM_SEED = 42