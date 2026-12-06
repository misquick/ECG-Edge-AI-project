# Robustness of Compressed Single-Lead ECG Classifiers on Low-Power Wearables

How do INT8 quantization and structured pruning change what a tiny arrhythmia classifier gets
wrong, and not only how often? This repository trains a compact 1D CNN for heartbeat
classification on single-lead ECG, compresses it for microcontrollers, and tests every
compressed version on **unseen databases**, under **realistic noise** and **per beat class**,
before deploying it on an **ESP32-S3**.

> **Status (December 2026):** FP32 baseline (5 seeds), post-training quantization and
> quantization-aware training done. Structured pruning, noise tests and on-device
> measurements are next. Numbers below will change as the study progresses.

##link to Google drive with files that were too big: [Drive Folder](https://drive.google.com/drive/folders/1Cp89JEdZYOsLY5iCa6WyP5yf98DeCIz7?usp=drive_link)
---

## Why this study

Most TinyML ECG papers report one accuracy number on the same database the model was trained on.
That hides three things a wearable faces every day:

1. **New patients and devices.** Accuracy drops sharply when a model meets people it has never seen.
2. **Noise.** Motion, electrode movement and baseline wander are far worse than in clinical recordings.
3. **Rare beats.** Dangerous beats (S, V) are a small minority. A compressed model can keep high overall
   accuracy while losing exactly these.

This study measures all three, before and after compression, on the same models.

## Method in short

| Item | Choice |
|---|---|
| Training data | MIT-BIH Arrhythmia Database, DS1 records only (inter-patient split, de Chazal et al. 2004) |
| Test data | MIT-BIH DS2 (unseen patients), INCART and MIT-BIH Supraventricular (unseen databases) |
| Noise | MIT-BIH Noise Stress Test Database: electrode motion, muscle artefact, baseline wander, 24 to 0 dB SNR *(planned)* |
| Classes | AAMI N, S, V, F, Q (Q kept in training, excluded from macro-F1) |
| Input | One lead (MLII / lead II / first channel), 360 Hz, 256-sample window around the R peak, z-scored, plus 4 patient-normalised RR features |
| Model | 4 conv blocks (16-32-32-64 filters) + global average pooling + RR features + dense 32 + softmax; **16,597 parameters** |
| Compression | Post-training INT8 (PTQ), quantization-aware training (QAT), structured filter pruning 25/50/75% + INT8 |
| Targets | ESP32-S3 (TensorFlow Lite Micro + ESP-NN), Raspberry Pi 4 (TFLite) as reference |
| Repeats | 5 training seeds; every compressed model is compared with the FP32 model of the same seed |
| Statistics | Per-class sensitivity / PPV, macro-F1, McNemar with Holm correction, record-level bootstrap CIs |

R peaks come from the database annotations, so the results measure classification, not QRS detection.

## Results so far

### FP32 baseline (5 seeds, mean ± SD)

| Test set | Macro-F1 | N Se | S Se | V Se | F Se | Abnormal Se / Sp |
|---|---|---|---|---|---|---|
| MIT-BIH DS2 | 0.483 ± 0.038 | 0.925 | 0.317 ± 0.342 | 0.940 | 0.007 | 0.806 / 0.925 |
| INCART | 0.527 ± 0.042 | 0.868 | 0.673 ± 0.203 | 0.872 | 0.322 | 0.936 / 0.868 |
| SVDB | 0.402 ± 0.056 | 0.837 | 0.157 ± 0.130 | 0.841 | 0.026 | 0.670 / 0.837 |

These are honest inter-patient numbers, much lower than the 98-99% "accuracy" often reported with
intra-patient or leaky splits.

### Post-training quantization (PTQ-INT8)

| | Size | Macro-F1 change vs FP32 | Prediction agreement with FP32 |
|---|---|---|---|
| FP32 TFLite | 70 KB | 0 (identical predictions) | 100% |
| **PTQ-INT8** | **27 KB** | +0.000 to +0.012 | 97.2-99.2% |

- Macro-F1 does not fall, but **INT8 shifts decisions towards normal beats**: V sensitivity drops by
  about 0.6-0.8 points (significant in 4 of 5 seeds on each set) and abnormal-beat sensitivity by
  0.6-1.2 points, while false alarms decrease. Macro-F1 alone hides this.
- The shift comes from 8-bit activations: a 16-bit-activation control removes most of it.
- Full tables: [`compress/results/step1_summary.md`](compress/results/step1_summary.md),
  interpretation: [`compress/results/step1_findings.md`](compress/results/step1_findings.md).

### Quantization-aware training (QAT-INT8)

QAT fine-tunes the model for 10 more epochs. To separate the effect of quantization-awareness from
the effect of extra training, every seed also gets a **control**: the same fine-tuning without fake
quantization, followed by the same PTQ (FT-PTQ-INT8).

| Test set | FP32 | PTQ-INT8 | FT-PTQ-INT8 (control) | QAT-INT8 |
|---|---|---|---|---|
| DS2 macro-F1 | 0.483 | 0.490 | 0.498 | 0.497 |
| INCART macro-F1 | 0.527 | 0.532 | 0.542 | 0.538 |
| SVDB macro-F1 | 0.402 | 0.408 | 0.415 | 0.415 |
| Agreement with FP32 (DS2) | - | 98.9% | 93.9% | 94.0% |

- **QAT gives no accuracy benefit over its matched control** (macro-F1 difference -0.004 to +0.000 on
  average). Compared only with the original PTQ model, QAT would have looked better, which would be a
  retraining effect, not a quantization one.
- The extra fine-tuning changes the model much more than quantization does (6-10% of beats relabelled vs
  1-2%) and **lowers abnormal-beat sensitivity by about 4 points** on DS2 and SVDB.
- For this 16.6k-parameter model, **PTQ-INT8 is the recommended 8-bit model**. QAT will be tested again
  on pruned models, where it may matter more.
- Details: [`compress/results/step2_findings.md`](compress/results/step2_findings.md).

## Repository layout

```
.
├── download_data.py        # download MIT-BIH, INCART, SVDB, NSTDB from PhysioNet
├── ecg_config.py           # fixed protocol: sampling rate, window, AAMI map, DS1/DS2 lists
├── ecg_data.py             # filtering, resampling, beat extraction, RR features -> .npz
├── ecg_model.py            # the 16,597-parameter CNN
├── ecg_train.py            # training + evaluation of the FP32 baseline
├── cv_ds1.py               # grouped cross-validation on DS1 (for choosing settings)
├── NOTES.md                # decision log for the baseline, including what went wrong
├── models/                 # FP32 baseline models + RR normalisation statistics per seed
├── results/                # baseline metrics
└── compress/               # compression study (see compress/README.md)
    ├── step0_freeze.py     # freeze and verify the baseline, save reference predictions
    ├── step1_ptq.py        # post-training quantization
    ├── step2_qat.py        # quantization-aware training (+ fine-tuning control)
    ├── models/             # .tflite models
    └── results/            # metrics, statistics, summaries, findings
```

## How to reproduce

Tested with Python 3.12 (Windows) and 3.13 (Linux), tensorflow-cpu 2.21.0, keras 3.15.1.
A GPU is not needed; everything runs on a laptop CPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python download_data.py                  # ~1 GB from PhysioNet -> data/raw/
python ecg_data.py                       # -> data/processed/*.npz
python ecg_model.py                      # should print: trainable params: 16597
python ecg_train.py --seeds 0 1 2 3 4    # FP32 baseline, 5 seeds

python compress/step0_freeze.py          # verify baseline, save reference predictions
python compress/step1_ptq.py             # PTQ (~20 min)
```

Quantization-aware training needs two extra packages. Install them **without dependencies**,
otherwise a second TensorFlow version gets installed:

```bash
pip install --no-deps tf_keras==2.21.0 tensorflow-model-optimization==0.8.1
pip install dm-tree mock
python compress/step2_qat.py             # QAT + control (~15 min on CPU)
```

The raw and processed data are not stored in this repository (PhysioNet terms and GitHub size limits).
`download_data.py` and `ecg_data.py` recreate them.

## Known limitations

- **DS2 was not a fully untouched test set** during baseline development: some settings were changed
  after seeing DS2 results (documented in [`NOTES.md`](NOTES.md)). INCART and SVDB were not used for
  any decision. A clean final estimate would need data not used at all during development.
- **S on DS2 depends on one patient:** record 232 holds 1,382 of 1,837 DS2 S beats, so S sensitivity
  swings between seeds. S is reported with and without record 232.
- **F is close to a one-patient transfer:** most F beats are in record 208 (training) and 213 (test).
- R peaks come from annotations, and the band-pass filter is zero-phase; a real device needs an
  R-peak detector and a causal filter.
- Single lead only, public databases only, no data from new wearable recordings yet.

## Roadmap

- [x] FP32 baseline, 5 seeds, inter-patient protocol
- [x] Post-training INT8 quantization
- [x] Quantization-aware training, with a matched fine-tuning control
- [ ] Structured pruning 25/50/75% + INT8
- [ ] Noise robustness with NSTDB (24, 18, 12, 6, 0 dB)
- [ ] ESP32-S3 deployment: latency, memory, energy per beat; Raspberry Pi 4 reference
- [ ] Future work: local wearable ECG recordings in Kyrgyzstan, R-peak detection on device

## Data sources

All data are public, de-identified recordings from [PhysioNet](https://physionet.org) (Goldberger et al., 2000):

- MIT-BIH Arrhythmia Database (Moody & Mark, 2001)
- St Petersburg INCART 12-lead Arrhythmia Database
- MIT-BIH Supraventricular Arrhythmia Database (Greenwald et al., 1990)
- MIT-BIH Noise Stress Test Database (Moody et al., 1984)

Please cite the databases and PhysioNet as required on each database page.

## Author

**David Eremin**, Department of AI and Robotics, Faculty of Engineering and Informatics,
Ala-Too International University, Bishkek, Kyrgyzstan. david.eremin@alatoo.edu.kg

Supervisor: Dr. Tauheed Khan.

AI assistance (Claude, Anthropic) was used for code, analysis and editing; all results were checked
by the author.

## License

*To be decided.* Until a license is added, all rights are reserved by the author.
