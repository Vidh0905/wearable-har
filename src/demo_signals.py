"""Save the raw signal behind every demo recording, for plotting."""
import numpy as np
import pandas as pd

from src import config
from src.preprocessing import extract_features, iter_windows, load_subject

KEEP_EVERY = 5  # 100 Hz -> 20 Hz, enough for a chart


def run() -> None:
    samples = pd.read_csv(config.REPORTS_DIR / "demo_samples.csv")
    names = [c for c in samples.columns if c not in ("subject", "activity")]
    parts, found = [], set()

    for subject in config.TEST_SUBJECTS:
        wanted = samples[samples["subject"] == subject]
        frame = load_subject(config.RAW_DIR / f"subject{subject}.dat")
        for _, window in iter_windows(frame):
            features = extract_features(window)
            vector = np.array([features[name] for name in names])
            same = np.isclose(wanted[names].to_numpy(), vector).all(axis=1)
            for sample in wanted.index[same]:
                if sample in found:
                    continue
                found.add(sample)
                short = window.iloc[::KEEP_EVERY]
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

    pd.concat(parts).round(3).to_csv(config.REPORTS_DIR / "demo_signals.csv", index=False)
    print(f"Saved signals for {len(found)} of {len(samples)} recordings")


if __name__ == "__main__":
    run()