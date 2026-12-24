"""Save the small table that the Insights page plots."""
import pandas as pd

from src import config

COLUMNS = ["subject", "activity", "heart_rate_mean", "acc_mag_std", "gyro_mag_std"]


def run() -> None:
    data = pd.read_csv(config.PROCESSED_PATH)[COLUMNS]
    data.round(3).to_csv(config.REPORTS_DIR / "insights.csv", index=False)
    print(f"Saved {len(data)} rows")


if __name__ == "__main__":
    run()