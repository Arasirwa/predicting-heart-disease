# Data

The data comes from the Kaggle competition [Playground Series S6E2: Predicting Heart Disease](https://www.kaggle.com/competitions/playground-series-s6e2/data). It isn't committed to this repo.

```bash
# requires a Kaggle API token (~/.kaggle/kaggle.json) and accepting the competition rules
kaggle competitions download -c playground-series-s6e2 -p data
unzip data/playground-series-s6e2.zip -d data
```

Expected files:

| File | Rows | Description |
|---|---|---|
| `train.csv` | 630,000 | 13 clinical features + `Heart Disease` target (`Presence` / `Absence`) |
| `test.csv` | 270,000 | Same features, no target |
| `sample_submission.csv` | 270,000 | `id`, `Heart Disease` probability |
