"""Grouped (by record) k-fold cross-validation on DS1 only, for choosing training settings
without ever looking at DS2/INCART/SVDB.

    python cv_ds1.py --seeds 0 1 --rr-mode patient --val-mode stratified

Each fold: train on the other folds' records (validation records for early stopping are chosen
inside them, exactly as ecg_train.py does), predict the held-out records. Predictions are pooled
over folds, so every DS1 record is scored once by a model that never saw that patient.
"""
import argparse

import numpy as np

import ecg_config as C
from ecg_train import (add_train_args, class_metrics, confusion, load, macro_f1, predict,
                       rr_features, train_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/ds1.npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=123)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--show-cm", action="store_true")
    add_train_args(ap)
    a = ap.parse_args()

    x, rr, ravg, y, rec = load(a.data)
    f = rr_features(rr, ravg, a.rr_mode)
    recs = np.array(sorted(set(rec)))
    perm = np.random.RandomState(a.fold_seed).permutation(len(recs))
    fold_of = {r: i % a.folds for i, r in zip(range(len(recs)), recs[perm])}
    fold = np.array([fold_of[r] for r in rec])

    res = []
    for seed in a.seeds:
        pred = np.empty_like(y)
        eps = []
        for k in range(a.folds):
            test = fold == k
            model, stats, _, ep = train_model(x, f, y, rec, ~test, seed, a, verbose=False)
            pred[test] = predict(model, x[test], f[test], stats, a.rr_scale)
            eps.append(ep)
        cm = confusion(y, pred)
        se = class_metrics(cm)[0]
        res.append((macro_f1(cm), *se[:4]))
        print(f"seed {seed}: CV macro-F1 {macro_f1(cm):.3f} | Se N/S/V/F = "
              + " ".join(f"{s:.3f}" for s in se[:4]) + f" | best epochs {eps}", flush=True)
        if a.show_cm:
            print("  confusion (rows true N,S,V,F,Q; cols pred):")
            print(cm)
    r = np.array(res)
    print("MEAN  macro-F1 {:.3f}+-{:.3f} | Se N {:.3f} S {:.3f}+-{:.3f} V {:.3f} F {:.3f}+-{:.3f}".format(
        r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 2].mean(), r[:, 2].std(),
        r[:, 3].mean(), r[:, 4].mean(), r[:, 4].std()))


if __name__ == "__main__":
    main()
