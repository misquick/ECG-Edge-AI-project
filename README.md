# ECG baseline (matches the article's Methods, Steps 1-3)

Run from this folder, with the virtual environment active (`.venv`, Python 3.12 - all packages incl. TensorFlow 2.21 work on it).

    pip install -r requirements.txt
    python download_data.py                 # PhysioNet -> data/raw/
    python ecg_data.py                      # -> data/processed/{ds1,ds2,incart,svdb}.npz
    python ecg_model.py                     # must print: trainable params: 16597
    python ecg_train.py --seed 0            # first full run, a few minutes on CPU
    python ecg_train.py --seeds 0 1 2 3 4   # the article's 5 seeds
    python cv_ds1.py --seeds 0 1 2          # optional: grouped CV on DS1 only, to compare settings

Outputs: `models/fp32_seed<k>.keras` + `models/fp32_seed<k>_rrnorm.json`, `results/baseline_metrics.csv`.

`download_data.py` retries dropped PhysioNet connections (wfdb resumes partial files) and exits non-zero if a dataset is incomplete.

## What to check after the first real run
- N and V sensitivity should be high; S and F clearly lower. Near-perfect on every class = suspect leakage.
- INCART/SVDB should be worse than DS2, especially for S.
- Re-run with another seed. Large swings mean the result is unstable.

## Choices I made that the article does not specify (write them into your protocol)
- Zero-phase filter is applied AFTER resampling to 360 Hz. (A real wearable needs a causal filter: note this as a limitation.)
- RR intervals: first/last beat copy the missing neighbour; the "local mean" uses up to the 10 previous RRs.
- **RR inputs are patient-normalised** (`--rr-mode patient`, default): prev, next and local RR are divided by a causal 5-minute average RR (`RR_AVG_SEC`, stored as `rr_avg` by `ecg_data.py`; computable on-device as a running mean); the 4th input is prev/local. Then log + z-score with training-record statistics (`--rr-scale log-z`). The original raw-seconds inputs (`--rr-mode raw --rr-scale none`) gave DS2 S sensitivity ~0.003: the network ignored RR and memorised training-patient morphology. The stats are saved in `models/fp32_seed<k>_rrnorm.json` and must be applied identically at inference (quantised / on-device models too). Still 4 RR inputs, so the model is unchanged (16,597 params).
- **Class weights** = (balanced weight) ** 0.5, capped at 30 (`--weight-power 0.5 --weight-cap 30`). Fully balanced (`--weight-power 1.0`) raised S but cost N sensitivity (N->F / N->V false alarms) and lowered macro-F1.
- **Validation** = 20% of DS1 records chosen by the seed, redrawn until it contains >= 50 S, >= 100 V, >= 10 F beats while training keeps > 50% of each class (`--val-mode stratified`). Purely random draws often had < 30 S beats, making val macro-F1 - and therefore early stopping - mostly noise.
- **Early stopping**: val macro-F1, patience 8, but the best checkpoint is only taken from epoch 5 on (`--min-epochs 5`); before this, epoch 1 was often "best" by chance.
- These settings were chosen by grouped 5-fold CV on DS1 only (`cv_ds1.py`, 3 seeds, highest mean macro-F1), never on DS2/INCART/SVDB. Tried and rejected: weight power 0.75 / 1.0, cap 10, min-epochs 10, cosine LR decay (`--lr-schedule cosine`), beat augmentation (`--augment 1`).
- Macro-F1 is over N,S,V,F; a class with no true beats in a dataset is skipped.

## Current results (5 seeds, mean +- std; `results/baseline_metrics.csv`)

| | macro-F1 | N Se | S Se | V Se | F Se | accuracy |
|---|---|---|---|---|---|---|
| DS2    | 0.483 +- 0.038 | 0.925 | 0.317 +- 0.342 | 0.940 | 0.007 | 0.897 |
| INCART | 0.527 +- 0.042 | 0.868 | 0.673 +- 0.203 | 0.872 | 0.322 | 0.865 |
| SVDB   | 0.402 +- 0.056 | 0.837 | 0.157 +- 0.130 | 0.841 | 0.026 | 0.792 |

## Known limitation: S on DS2 is dominated by record 232
1,382 of DS2's 1,837 S beats are in record 232 (sinus bradycardia with long pauses, so its S beats are
not clearly premature). Per seed, the model either misses almost all of them (Se 0.01-0.20, 4 seeds) or
catches almost all (0.97, 1 seed), so DS2 S Se swings 0.05-0.91. On the other 455 DS2 S beats Se is
0.50 +- 0.19. Report S per record (or with/without 232) alongside the pooled number.

## Known limitation: F class
372 of DS1's 414 F beats are from one record (208); in DS2 most F beats are from record 213. Inter-patient F detection is therefore close to a one-patient-to-one-patient transfer and is expected to be poor and seed-dependent (also reported in the literature). High F weight also produces N->F false positives.

## Verify before trusting results
- The DS1/DS2 record lists in `ecg_config.py` against de Chazal et al. (2004).
- The AAMI symbol map against the AAMI EC57 table.

## Not included yet
PTQ/QAT/pruning, noise injection (NSTDB), ESP32 and Raspberry Pi code.
