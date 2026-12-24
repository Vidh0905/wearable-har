# ActiveSense: Wearable Activity Recognition

Recognises six activities (sitting, standing, walking, running, walking upstairs and downstairs) from 5-second windows of wrist sensor and heart-rate data, with an interactive Streamlit dashboard.

**Live demo:** [Open ActiveSense](https://wearable-har-deufbsamf84j486tyjcsry.streamlit.app/)

## Screenshots

### Overview
![Overview](reports/screenshots/overview.png)

### Try it
![Try it](reports/screenshots/try-it.png)

### Performance
![Performance](reports/screenshots/performance.png)

### Insights
![Insights](reports/screenshots/insights.png)

### Insights 2
![Insights 2](reports/screenshots/insights-2.png)

## Results

The demo model is KNN (k=11), chosen with subject-wise cross-validation on the training subjects. Subjects 105 and 106 were kept out of training and model selection.

| Metric | Score |
|---|---|
| Cross-validation macro F1 | 0.837 |
| Test macro F1 | 0.829 |
| Test accuracy | 83.1% |

## Leave-one-subject-out check

Each of the 8 people was held out in turn, with the model selected using only the other 7.

Macro F1: 0.842 ± 0.057 (range 0.72 to 0.90). Accuracy: 85.7% ± 5.2.

The best model differed between rounds (Random Forest or Logistic Regression). This score describes the whole select-and-train process, not the saved KNN model alone.

## Approach

1. 5-second windows with 50% overlap, never crossing activity or subject boundaries
2. 44 time and frequency domain features
3. 5 models compared using `GroupKFold` by subject
4. Sensor ablation to measure what each sensor contributes

## Which sensors matter?

| Setup | Cross-validation macro F1 |
|---|---|
| All sensors | 0.84 |
| Without heart rate | 0.79 |
| Without gyroscope | 0.74 |
| Accelerometer only | 0.68 |
| Without accelerometer | 0.60 |
| Heart rate only | 0.36 |

Removing the accelerometer hurts most. Heart rate alone is weak but adds about 0.05.

## Run locally

Requires Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
```

## Rebuild from raw data

Download [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) into `data/PAMAP2_Dataset/Protocol/`, then:

```bash
python -m src.preprocessing
python -m src.train
python -m src.evaluate
python -m src.ablation
python -m src.demo_signals
python -m src.loso
python -c "import pandas as pd; from src import config as c; cols=['subject','activity','heart_rate_mean','acc_mag_std','gyro_mag_std']; pd.read_csv(c.PROCESSED_PATH)[cols].round(3).to_csv(c.REPORTS_DIR/'insights.csv', index=False)"
```

`src.demo_signals` picks 10 demo recordings per activity from the unseen subjects, using a fixed seed.

## Limitations

- Only 8 usable subjects
- Sitting and standing are often confused
- Recorded under a set protocol, not everyday life
- Does not read a live watch and is not a medical tool

## Data

PAMAP2 Physical Activity Monitoring (A. Reiss, D. Stricker), UCI Machine Learning Repository, CC BY 4.0.