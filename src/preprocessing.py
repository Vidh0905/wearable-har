"""Turn raw PAMAP2 recordings into one feature row per time window."""
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_subject(path: Path) -> pd.DataFrame:
    """Read one .dat file and keep only the columns used by the project."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, usecols=list(config.COLUMNS))
    frame = frame.rename(columns=config.COLUMNS)
    # Heart rate is sampled slower than the IMU: carry the last reading forward
    frame["heart_rate"] = frame["heart_rate"].ffill()
    return frame


def extract_features(window: pd.DataFrame) -> dict:
    """Summarise one window of sensor readings as a flat feature dictionary."""
    signals = {name: window[name].to_numpy(dtype=float) for name in config.SIGNALS}
    for sensor in ("acc", "gyro"):
        axes = [signals[f"{sensor}_{axis}"] for axis in "xyz"]
        signals[f"{sensor}_mag"] = np.sqrt(sum(a**2 for a in axes))

    features = {}
    for name, values in signals.items():
        features[f"{name}_mean"] = values.mean()
        features[f"{name}_std"] = values.std()
        features[f"{name}_min"] = values.min()
        features[f"{name}_max"] = values.max()
        if name != "heart_rate":
            # Signal energy in the frequency domain, without the constant offset
            spectrum = np.abs(np.fft.rfft(values - values.mean()))
            features[f"{name}_energy"] = np.sum(spectrum**2) / len(values)
    return features


def iter_windows(frame: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield (activity, window) pairs from each continuous activity segment."""
    segment_id = (frame["activity_id"] != frame["activity_id"].shift()).cumsum()

    for _, segment in frame.groupby(segment_id):
        activity_id = int(segment["activity_id"].iloc[0])
        if activity_id not in config.ACTIVITIES:
            continue

        # Fill short sensor dropouts using this segment only
        values = segment[config.SIGNALS].interpolate(limit=10)

        last_start = len(values) - config.WINDOW_SIZE
        for start in range(0, last_start + 1, config.STEP_SIZE):
            window = values.iloc[start : start + config.WINDOW_SIZE]
            if not window.isna().any().any():
                yield config.ACTIVITIES[activity_id], window


def windows_from_subject(frame: pd.DataFrame, subject: int) -> list[dict]:
    """Build one feature row per window for a single person."""
    return [
        {"subject": subject, "activity": activity, **extract_features(window)}
        for activity, window in iter_windows(frame)
    ]


def build_dataset() -> pd.DataFrame:
    """Process every subject file and save the windowed dataset."""
    files = sorted(config.RAW_DIR.glob("subject*.dat"))
    if not files:
        raise FileNotFoundError(f"No subject*.dat files in {config.RAW_DIR}")

    rows = []
    for path in files:
        subject = int(path.stem.replace("subject", ""))
        subject_rows = windows_from_subject(load_subject(path), subject)
        print(f"{path.name}: {len(subject_rows)} windows")
        rows.extend(subject_rows)

    dataset = pd.DataFrame(rows)
    config.PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(config.PROCESSED_PATH, index=False)
    return dataset


if __name__ == "__main__":
    data = build_dataset()
    print(f"\nSaved {len(data)} windows to {config.PROCESSED_PATH}")
    print(pd.crosstab(data["subject"], data["activity"]).T)