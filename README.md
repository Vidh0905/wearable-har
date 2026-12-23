# Wearable Activity Recognition

Classifies 6 activities (sitting, standing, walking, running, upstairs, downstairs) from 5-second windows of wrist IMU and heart-rate data.

## Results

Model: KNN (k=11), chosen by leave-one-subject-out cross-validation. Test subjects (105, 106) were never used for training or selection.

| Metric | Score |
|---|---|
| CV macro F1 | 0.837 |
| Test macro F1 | 0.829 |
| Test accuracy | 83.1% |

![Confusion matrix](reports/confusion_matrix.png)

## Approach

1. 50% overlapping windows, never crossing activity or subject boundaries
2. 44 time and frequency domain features
3. 5 models compared with `GroupKFold` by subject
4. One final evaluation on unseen people

## Run

Requires Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
```

## Retrain

Download [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) into `data/PAMAP2_Dataset/Protocol/`, then:

```bash
python -m src.preprocessing
python -m src.train
python -m src.evaluate
```

## Limitations

- Only 8 usable subjects, 2 for testing
- Sitting and standing are often confused
- Recorded protocol, not free-living data

## Data

PAMAP2 Physical Activity Monitoring (A. Reiss, D. Stricker), UCI Machine Learning Repository, CC BY 4.0.