# rPPG Deepfake Detector

The program measures the average red, green, and blue values from the forehead and both cheeks, then applies the POS method to emphasize pulse-like changes in those color traces.

It summarizes the resulting pulse signals into a feature vector and trains a small machine-learning model to distinguish real and fake videos in your own dataset. A prediction is an estimate, not proof: it depends on the quality and variety of the videos used for training.

## How it works

1. **Face tracking** — `src/face_detection.py` tracks a single face with MediaPipe and defines three regions of interest (ROI): the forehead and each cheek.
2. **Color traces** — `src/extract_signal.py` records the mean RGB value inside each ROI every frame, interpolating missing detections.
3. **POS filtering** — the pulse of interest (POS) is isolated with a 0.7–4.0 Hz band-pass after linear detrending (`src/filters.py`).
4. **Features** — `src/features.py` turns each cleaned pulse into 21 features: dominant frequency, estimated BPM, spectral SNR, peak-power ratio, and spectral entropy per ROI, plus cross-ROI correlations and frequency differences.
5. **Classification** — `src/classifier.py` scales the features, evaluates an RBF-SVM with stratified 5-fold cross-validation, compares it against logistic regression and a random forest, and saves the final model.

## Install

Use Python 3.10 or newer. From this project folder:

```bash
python -m pip install -r requirements.txt
```

For the notebook walkthrough, open `explore.ipynb` in a notebook environment after installing the packages above.

## Organize the videos

Put face videos in the matching folders. The program searches each folder, including subfolders, and supports MP4, AVI, MOV, MKV, WebM, MPEG, and MPG files.

```text
data/
├── real/
│   ├── real_clip_01.mp4
│   └── more_real_clips/
└── fake/
    ├── fake_clip_01.mp4
    └── more_fake_clips/
```

Use clear, mostly frontal faces that remain visible for at least 10 seconds. A small starting dataset might have 20–50 videos in each class. FaceForensics++ and Celeb-DF are examples of research datasets; obtain them from their official sources and follow each dataset's license, access rules, and terms of use. Do not redistribute videos unless the terms allow it.

## Run the program

Run these commands from the project folder (use forward slashes for paths; on Windows use `path\to\video.mp4`):

```bash
python main.py train
python main.py predict data/real/real_clip_01.mp4
python main.py plot data/fake/fake_clip_01.mp4
```

`train` extracts and caches features in `results/features.npz`, evaluates a scaled RBF-SVM with stratified 5-fold cross-validation, compares logistic regression and a random forest, then saves the final model to `results/model.joblib`. It also writes the ROC curve and confusion matrix to `results/`. At least five usable videos per class are needed for the 5-fold evaluation.

`predict` prints the estimated label and its model confidence. If the median SNR from the three face regions is below 3 dB, it prints `uncertain: signal too weak` instead of forcing a label. The `plot` command saves the filtered pulse and its power spectrum for each region to `results/`.

Run the signal-processing self-tests from the project folder:

```bash
python src/filters.py
python src/features.py
```

Each test generates a noisy 1.2 Hz pulse at 30 frames per second and checks that the recovered heart rate is close to 72 BPM.

## Results

The figures below are produced by the project's own evaluation code and are committed so you can see the kind of output `train` produces. They are generated from a **labeled synthetic demo dataset** (240 videos, 120 real + 120 fake, 21 features each) via `generate_sample_results.py`, not from real face videos:

- ![5-fold confusion matrix](results/confusion_matrix.png)
- ![5-fold ROC curve](results/roc_curve.png)

Demo run:

```bash
python generate_sample_results.py
```

On the demo set the RBF-SVM reports 5-fold accuracy ≈ 0.92, ROC-AUC ≈ 0.95, with the confusion matrix showing a few real videos misclassified as fake and more fakes caught than missed. **Treat these numbers as illustrative only.** To report results on your own data, run `python main.py train` on your `data/` folders and use the `results/` figures and printed metrics it produces; replace this section with those.

## Limitations

- Video compression can weaken or remove the tiny color changes used to estimate a pulse.
- A good deepfake may reproduce or copy a pulse signal, defeating a pulse-based detector.
- Lighting, camera motion, head movement, and skin tone can change signal quality.
- Small datasets can overfit; cross-validation does not replace a separate test set.
- The SNR warning is only a rough signal-quality check and cannot guarantee a reliable prediction.

## Project layout

```text
.
├── main.py                 # command-line entry point (train / predict / plot)
├── generate_sample_results.py  # runs the evaluation on a labeled synthetic set
├── explore.ipynb           # notebook walkthrough
├── src/
│   ├── face_detection.py   # MediaPipe face tracking and ROI masks
│   ├── extract_signal.py   # per-ROI RGB traces and the POS algorithm
│   ├── filters.py          # band-pass / detrend helpers
│   ├── features.py         # 21-feature vector builder
│   └── classifier.py       # dataset build, training, evaluation
└── results/                # generated figures, cached features, model
```
