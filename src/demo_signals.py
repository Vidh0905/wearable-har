"""Pick the demo recordings and save their raw signals for plotting."""
import numpy as np
import pandas as pd

from src import config
from src.preprocessing import extract_features, iter_windows, load_subject

PER_ACTIVITY = 10
KEEP_EVERY = 5  # 100 Hz -> 20 Hz, enough for a chart


def run() -> None:
    windows = []
    for subject in config.TEST_SUBJECTS:
        frame = load_subject(config.RAW_DIR / f"subject{subject}.dat")
        for activity, window in iter_windows(frame):
            row = {"subject": subject, "activity": activity, **extract_features(window)}
            windows.append((row, window))

    table = pd.DataFrame([row for row, _ in windows])
    chosen = table.groupby("activity").sample(
        PER_ACTIVITY, random_state=config.RANDOM_SEED
    )

    parts = []
    for sample, index in enumerate(chosen.index):
        short = windows[index][1].iloc[::KEEP_EVERY]
        parts.append(
            pd.DataFrame(
                {
                    "sample": sample,
                    "second": np.arange(len(short)) * KEEP_EVERY / config.SAMPLING_HZ,
                    "movement": np.sqrt((short[["acc_x", "acc_y", "acc_z"]] ** 2).sum(axis=1)).to_numpy(),
                    "rotation": np.sqrt((short[["gyro_x", "gyro_y", "gyro_z"]] ** 2).sum(axis=1)).to_numpy(),
                }
            )
        )

    chosen.to_csv(config.REPORTS_DIR / "demo_samples.csv", index=False)
    pd.concat(parts).round(3).to_csv(config.REPORTS_DIR / "demo_signals.csv", index=False)
    print(f"Saved {len(chosen)} demo recordings")


if __name__ == "__main__":
    run()