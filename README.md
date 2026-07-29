# GyroPulse — Barbell Exercise Recognition & Rep Counter

This document walks through what I actually built in this project, step by step from raw wearable sensor data to a trained model to a deployed web app on Azure and the reasoning behind each decision.

---

## 1. The Problem

Using a MetaMotion wrist-worn IMU sensor (accelerometer + gyroscope), the goal was to automatically:
1. **Identify which barbell exercise** someone is performing (bench press, squat, deadlift, overhead press, row, or rest)
2. **Count how many reps** they did

The raw data: CSV exports from the MetaMotion sensor, one file per recording session, across 5 participants performing sets at two intensities (heavy / medium).

---

## 2. Data Ingestion — `make_dataset.py`

The accelerometer (12.5 Hz) and gyroscope (25 Hz) streams are recorded separately and at different rates. This script:
- Parses participant, exercise label, and category (heavy/medium/sitting/standing) directly out of each filename
- Converts both streams to a `DatetimeIndex` and merges them
- Resamples everything to a common **200ms (5 Hz)** grid, using `pd.Grouper(freq="D")` to split by day first — otherwise resampling would silently bridge across the multi-day gaps between recording sessions
- Outputs `processed_data_01.pkl`, the base dataset every later step builds on

This 200ms/5Hz resampling rate is a constant that everything downstream (filters, windows) is tuned around.

---

## 3. Outlier Removal — `remove_outliers.py`

I compared three outlier-detection approaches on the resampled data:
- **IQR** (interquartile range) — simple distribution-based bounds
- **Chauvenet's criterion** — a probabilistic method assuming roughly normal per-column distributions, applied **per exercise label** (so a "row" outlier is judged against other "row" samples, not squats)
- **Local Outlier Factor (LOF)** — density-based, distance-driven detection

| IQR  | Chauvenet | LOF
|---|---|---|
| ![IQR](reports/figures/iqr.png) | ![chauvenet](reports/figures/chauvenet.png) | ![LOF](reports/figures/lof.png)

**Chauvenet's criterion** was selected as the final method — it's well suited to sensor noise (isolated spikes from device movement/knocks) without being as aggressive as IQR on naturally wide swings in fast lifts. Flagged values are set to `NaN` (to be interpolated later) rather than dropping rows outright, preserving the time series continuity that later windowed features depend on.

Output: `02_outliers_removed_chauvenet.pkl`

---

## 4. Feature Engineering — `build_features.py`

This is the core of the project. Working off the cleaned data:

**Missing value handling** — linear interpolation of the NaNs left behind by outlier removal.

**Low-pass (Butterworth) filtering** — `DataTransformation.py`'s `LowPassFilter` strips high-frequency noise from each axis (cutoff 1.3 Hz), leaving the underlying movement pattern of each rep.

**PCA** — reduces the 6 raw axes to 3 principal components, capturing the dominant direction of motion for each lift with less redundancy.

**Vector magnitudes** — `acc_r` and `gyr_r`, the Euclidean norm of the 3 axes for each sensor. These are orientation-independent — useful since the sensor isn't guaranteed to be at the exact same wrist angle every set.

**Temporal abstraction** — `TemporalAbstraction.py`'s `NumericalAbstraction` computes rolling mean/std over a window, **computed separately per set** so a rolling window never blends the end of one set with the start of the next.

**Frequency abstraction** — `FrequencyAbstraction.py` runs a per-row FFT over a sliding window, extracting the dominant frequency, weighted frequency, and spectral entropy (PSE) for each axis — capturing the *rhythm* of repeated reps, not just their shape.

**Clustering** — as an unsupervised sanity check, I ran K-means (testing k=2 to 9 via the elbow method, settling on **k=5**) on the accelerometer axes. Plotting the resulting clusters in 3D against the actual exercise labels shows the unsupervised clusters line up closely with real exercise boundaries — a good signal that the underlying features are genuinely separating the exercises, not just noise:

| Clusters found by K-means | Actual exercise labels |
|---|---|
| ![clusters](reports/figures/3d-clusters.png) | ![labels](reports/figures/3d-labels.png) |

Output: `03_data_features.pkl`

---

## 5. Model Training & Selection — `train_model.py`

Rather than picking a model arbitrarily, I compared **5 algorithms** (Neural Network, Random Forest, KNN, Decision Tree, Naive Bayes) across **5 feature sets** of increasing complexity:

- **Feature set 1** — raw axes only
- **Feature set 2** — + vector magnitudes + PCA
- **Feature set 3** — + temporal (rolling) features
- **Feature set 4** — + frequency features + cluster label (everything)
- **Selected features** — a smaller, hand-picked subset chosen via forward feature selection (`LearningAlgorithms.py`), for comparison against using every feature

![model comparison](reports/figures/model_accuracy.png)

**Random Forest consistently performed best**, and accuracy climbed steadily as richer feature sets were added — confirming the frequency/temporal engineering work in step 4 was actually paying off, not just adding noise.

### Two different train/test splits, two different stories

I evaluated the winning model (Random Forest, feature set 4) two ways, and the gap between them was the most important finding of the whole modeling phase:

**A. Random train/test split** (sets randomly assigned to train or test) — near-perfect:

![confusion matrix random split](reports/figures/confusion%20matrix-rf-feature_set_4.png)

**B. Participant held out entirely** (train on 4 participants, test on the 5th, never seen during training) — a real drop in reliability, concentrated in one specific confusion: **overhead press being misread as bench press**:

![confusion matrix participant split](reports/figures/confution_matrix-rf-feature_set_4-train_on_participant.png)

For comparison, a Neural Network on the hand-selected features showed the *same* ohp→bench confusion, only worse (81 misclassified vs. 6 for Random Forest):

![confusion matrix nn selected features](reports/figures/confusion_matrix-nn-selected_feature.png)

**Why this matters:** the random-split result was optimistic — it lets the model see other reps from the *same person's same set* during training, which inflates accuracy. The participant-held-out test is the honest measure of "how will this perform on a new user," and it revealed a real weak spot (ohp vs. bench, which do share a similar overhead pressing motion pattern on the wrist). This is exactly the kind of gap that's invisible unless you deliberately test on a held-out person — a good reminder to never trust a single train/test split for time-series/behavioral data with repeated subjects.

---

## 6. Rep Counting — `count_repetitions.py`

Independent of the classifier, reps are counted with simple signal processing:
1. Apply a Butterworth low-pass filter to the relevant signal (`acc_r` for most lifts, `gyr_x` for rows — chosen because rows are dominated by rotational wrist motion rather than translation)
2. Find local maxima (peaks) via `scipy.signal.argrelextrema`
3. Each peak = one rep

Cutoff frequency is tuned per exercise (e.g. 0.4 for bench/deadlift, 0.35 for squat/ohp, 0.65 for row) since different lifts have different natural rep cadences. Accuracy was benchmarked with `mean_absolute_error` against the known rep counts (5 for heavy sets, 10 for medium sets).

---

## 7. From Notebook to Product — deployment engineering

- **`pipeline.py`** — a clean, dependency-free feature-engineering module built specifically for real-time inference. It deliberately **excludes the frequency/FFT features**, since the original `FrequencyAbstraction.py` implementation loops row-by-row in pure Python and isn't viable for a live request. It keeps everything else (low-pass filter, PCA, vector magnitudes, rolling temporal features).
- **`train_deploy_model.py`** — retrains a Random Forest on this faster feature set, with the **same participant-held-out evaluation methodology** used above (not the optimistic random split), to get an honest accuracy number: **98.3%**. This shows the frequency features from step 5, while helpful, weren't solely responsible for the model's accuracy — the lighter feature set holds up nearly as well and runs fast enough for live use.
- **`main.py`** — a FastAPI backend exposing `/api/predict` (upload a CSV → get back predicted exercise, confidence, and rep count) plus a minimal built-in HTML/JS frontend for uploading a file and viewing results without needing Postman or curl.
- **`Dockerfile`** — containerizes the API for portable, reproducible deployment.


### The result, live on Azure

Deployed as an Azure Web App named **GyroPulse**, running as a container out of Azure Container Registry

The live upload UI:

![app screenshot](reports/figures/azure.png)

![app screenshot](reports/figures/live_demo.png)

---

## Key Takeaways From This Project

- Went through the full data science lifecycle: raw sensor ingestion → cleaning → feature engineering → model comparison → deployment
- Learned firsthand why **evaluation methodology matters as much as the model itself** — the random-split vs. participant-held-out comparison exposed a real weakness (ohp/bench confusion) that a naive train/test split would have hidden entirely
- Had to make a deliberate accuracy-vs-latency tradeoff when moving from research code to a live API — dropping the slow FFT features cost very little accuracy (99.5%→98.3%) for a massive gain in inference speed
- Took the project all the way to a real, publicly reachable deployment (Docker + Azure), not just a notebook result

---

## Tech Stack

pandas · NumPy · SciPy · scikit-learn · FastAPI · Uvicorn · Docker · Azure Container Registry · Azure App Service

---

## Project Files

| File | Purpose |
|---|---|
| `make_dataset.py` | Raw CSV ingestion, merging, resampling |
| `remove_outliers.py` | IQR / Chauvenet / LOF outlier detection |
| `build_features.py` | Full offline feature engineering + clustering |
| `DataTransformation.py` | Low-pass filter & PCA classes |
| `TemporalAbstraction.py` | Rolling-window feature engineering |
| `FrequencyAbstraction.py` | FFT-based frequency features |
| `LearningAlgorithms.py` | Classifier training utilities, forward feature selection |
| `train_model.py` | Model/feature-set comparison, evaluation, confusion matrices |
| `count_repetitions.py` | Rep-counting via peak detection |
| `visualize.py` | Exploratory data visualization |
| `pipeline.py` | Fast, deployment-ready feature engineering + inference |
| `train_deploy_model.py` | Trains & serializes the deployed model artifact |
| `main.py` | FastAPI app (API + built-in web UI) |
| `Dockerfile` | Container definition |
