"""Train the FP32 baseline on DS1 and evaluate on DS2 (and INCART/SVDB if prepared).

    python ecg_train.py --seed 0
    python ecg_train.py --seeds 0 1 2 3 4        # the article uses 5 seeds

Outputs: models/fp32_seed<k>.keras (+ _rrnorm.json) and results/baseline_metrics.csv (one row
per seed x dataset x class x metric - never edit by hand).
Defaults were chosen by grouped cross-validation on DS1 only (see cv_ds1.py), never on DS2.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

import ecg_config as C
from ecg_model import build_model


def confusion(y_true, y_pred, k=len(C.CLASSES)):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def class_metrics(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred = cm.sum(axis=0).astype(float)
    se = np.divide(tp, support, out=np.full_like(tp, np.nan), where=support > 0)
    ppv = np.divide(tp, pred, out=np.full_like(tp, np.nan), where=pred > 0)
    f1 = np.divide(2 * tp, support + pred, out=np.full_like(tp, np.nan), where=(support + pred) > 0)
    return se, ppv, f1, support


def macro_f1(cm):
    """Macro-F1 over N,S,V,F; classes with no true beats are skipped (documented rule)."""
    _, _, f1, support = class_metrics(cm)
    idx = [i for i in C.MACRO_CLASSES if support[i] > 0]
    return float(np.nanmean(f1[idx])) if idx else 0.0


class BestMacroF1(tf.keras.callbacks.Callback):
    """Early stopping on validation macro-F1 (patience 8), restoring the best weights.
    min_epochs: epochs before which the best weights may not be taken (the first epochs are
    noisy and a tiny validation S/F count can make epoch 1 look best by chance)."""

    def __init__(self, xv, yv, patience=8, min_epochs=0, verbose=True):
        super().__init__()
        self.xv, self.yv, self.patience, self.min_epochs, self.verbose = xv, yv, patience, min_epochs, verbose
        self.best, self.wait, self.best_w, self.best_epoch = -1.0, 0, None, 0

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(self.xv, batch_size=1024, verbose=0).argmax(1)
        score = macro_f1(confusion(self.yv, p))
        if self.verbose:
            print(f"   epoch {epoch + 1}: val macro-F1 = {score:.4f}")
        if epoch + 1 < self.min_epochs:
            return
        if score > self.best:
            self.best, self.wait, self.best_w, self.best_epoch = score, 0, self.model.get_weights(), epoch + 1
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_w is not None:
            self.model.set_weights(self.best_w)


def load(path):
    d = np.load(path, allow_pickle=False)
    return (d["x"][:, None, :, None].astype(np.float32), d["rr"], d["rr_avg"],
            d["y"].astype(np.int64), d["rec"])


def inputs(x, rr):
    return {"beat": x, "rr": rr}


def rr_features(rr, rr_avg, mode):
    """The 4 RR inputs. rr columns = prev, next, local mean (10), prev/local.
    'raw'     : as stored, in seconds (original behaviour)
    'patient' : prev, next and local divided by the causal 5-min average RR, plus prev/local.
                Dimensionless, so a premature beat looks premature for every patient's heart
                rate (cf. de Chazal 2004 normalised RR features). (My choice - not in the article.)"""
    if mode == "raw":
        return rr
    a = np.maximum(rr_avg, 1e-3)[:, None]
    return np.concatenate([rr[:, :3] / a, rr[:, 3:4]], axis=1)


def rr_transform(f, scale, stats=None):
    """RR inputs feed the dense layer directly, so their scale matters: raw values are heavy-
    tailed (pauses / unannotated gaps) and their useful variation is small next to the CNN
    features. 'log-z' = log, then z-score with TRAINING-part statistics. Returns stats for inference."""
    if scale == "none":
        return f.astype(np.float32), None
    lf = np.log(np.maximum(f, 1e-3))
    if stats is None:
        stats = {"scale": scale, "mean": lf.mean(0).tolist(), "std": lf.std(0).tolist()}
    return ((lf - np.array(stats["mean"])) / np.array(stats["std"])).astype(np.float32), stats


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def choose_val_records(rec, y, seed, mode, frac=0.2):
    """'random'    : 20% of records, uniformly (original behaviour).
    'stratified': 20% of records, redrawn until the validation part holds enough S/V/F beats
                 to make macro-F1 meaningful, while training keeps the majority of each class.
                 (Each seed still gets a different validation set.)"""
    recs = sorted(set(rec))
    k = max(1, round(frac * len(recs)))
    rng = np.random.RandomState(seed)
    total = np.bincount(y, minlength=len(C.CLASSES))
    min_count = {1: 50, 2: 100, 3: 10}          # S, V, F beats required in validation
    best, best_score = None, -1.0
    for _ in range(2000):
        val = set(rng.choice(recs, size=k, replace=False))
        if mode == "random":
            return val
        cnt = np.bincount(y[np.isin(rec, list(val))], minlength=len(C.CLASSES))
        if any(cnt[c] > 0.5 * total[c] for c in min_count):
            continue                             # training must keep most of every class
        score = min(min(cnt[c] / m, 1.0) for c, m in min_count.items())
        if score >= 1.0:
            return val
        if score > best_score:
            best, best_score = val, score
    if best is None:
        raise RuntimeError("no stratified validation split found")
    return best                                  # closest feasible draw (small record pools)


def class_weights(y, power, cap):
    counts = np.bincount(y, minlength=len(C.CLASSES)).astype(float)
    w = np.where(counts > 0, (counts.sum() / (len(C.CLASSES) * np.maximum(counts, 1))) ** power, 0.0)
    if cap is not None:
        w = np.minimum(w, cap)
    return w


def augment_beats(x, y, w):
    """Training-only augmentation (my choice - not in the article): random shift of +-5 samples,
    Gaussian noise (sigma 0-0.1), a random linear baseline drift (+-0.2 across the window), then
    re-z-normalise each beat exactly as ecg_data.py does, so inputs keep inference statistics.
    Aims at the inter-patient gap: less memorising of each training patient's exact morphology."""
    beat = x["beat"]                                         # (B, 1, 256, 1)
    b = tf.shape(beat)[0]
    shift = tf.random.uniform([], -5, 6, dtype=tf.int32)
    beat = tf.roll(beat, shift, axis=2)
    beat = beat + tf.random.normal(tf.shape(beat)) * tf.random.uniform([b, 1, 1, 1], 0.0, 0.1)
    ramp = tf.reshape(tf.linspace(-1.0, 1.0, C.WIN), [1, 1, C.WIN, 1])
    beat = beat + ramp * tf.random.uniform([b, 1, 1, 1], -0.2, 0.2)
    mu = tf.reduce_mean(beat, axis=2, keepdims=True)
    sd = tf.math.reduce_std(beat, axis=2, keepdims=True)
    return {"beat": (beat - mu) / (sd + 1e-6), "rr": x["rr"]}, y, w


def train_model(x, rr, y, rec, train_mask, seed, args, verbose=True):
    """Train on the records in train_mask (validation records chosen inside it).
    rr = 4 untransformed RR features. Returns (model, rr_stats, val_records, best_epoch)."""
    set_seed(seed)
    tr_idx = np.where(train_mask)[0]
    val_recs = choose_val_records(rec[tr_idx], y[tr_idx], seed, args.val_mode)
    is_val = train_mask & np.isin(rec, list(val_recs))
    is_tr = train_mask & ~is_val
    _, stats = rr_transform(rr[is_tr], args.rr_scale)
    rz, _ = rr_transform(rr, args.rr_scale, stats)

    w = class_weights(y[is_tr], args.weight_power, args.weight_cap)
    model = build_model()
    lr = 1e-3
    if args.lr_schedule == "cosine":   # decay 1e-3 -> 1e-5 over --epochs: steadier late epochs
        steps = args.epochs * int(np.ceil(is_tr.sum() / 256))
        lr = tf.keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=0.01)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy")
    cb = BestMacroF1(inputs(x[is_val], rz[is_val]), y[is_val], patience=8,
                     min_epochs=args.min_epochs, verbose=verbose)
    xtr, ytr, wtr = inputs(x[is_tr], rz[is_tr]), y[is_tr], w[y[is_tr]].astype(np.float32)
    if args.augment:
        ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr, wtr))
              .shuffle(len(ytr), seed=seed, reshuffle_each_iteration=True)
              .batch(256).map(augment_beats).prefetch(2))
        model.fit(ds, epochs=args.epochs, callbacks=[cb], verbose=0)
    else:
        model.fit(xtr, ytr, sample_weight=wtr, batch_size=256, epochs=args.epochs,
                  callbacks=[cb], verbose=0, shuffle=True)
    if stats is not None:
        stats["rr_mode"] = args.rr_mode
    return model, stats, val_recs, cb.best_epoch


def predict(model, x, rr, stats, scale):
    rz, _ = rr_transform(rr, scale, stats)
    return model.predict(inputs(x, rz), batch_size=2048, verbose=0).argmax(1)


def run(seed, args):
    x, rr, ravg, y, rec = load(Path(args.data) / "ds1.npz")
    f = rr_features(rr, ravg, args.rr_mode)
    model, stats, val_recs, best_ep = train_model(x, f, y, rec, np.ones(len(y), bool), seed, args)
    print(f"seed {seed}: val records = {sorted(str(r) for r in val_recs)}, best epoch {best_ep}")

    Path(args.models).mkdir(parents=True, exist_ok=True)
    model.save(Path(args.models) / f"fp32_seed{seed}.keras")
    if stats is not None:   # inference must apply the same RR transform
        (Path(args.models) / f"fp32_seed{seed}_rrnorm.json").write_text(json.dumps(stats, indent=2))

    rows = []
    for name, fn in [("DS2", "ds2.npz"), ("INCART", "incart.npz"), ("SVDB", "svdb.npz")]:
        p = Path(args.data) / fn
        if not p.exists():
            continue
        xt, rt, at, yt, _ = load(p)
        pred = predict(model, xt, rr_features(rt, at, args.rr_mode), stats, args.rr_scale)
        cm = confusion(yt, pred)
        se, ppv, f1, sup = class_metrics(cm)
        for i, c in enumerate(C.CLASSES):
            for m, v in (("Se", se[i]), ("PPV", ppv[i]), ("F1", f1[i]), ("support", sup[i])):
                rows.append(dict(seed=seed, dataset=name, cls=c, metric=m, value=v))
        abn_true, abn_pred = yt != 0, pred != 0           # binary anomaly view (N vs S/V/F/Q)
        rows.append(dict(seed=seed, dataset=name, cls="abnormal", metric="Se",
                         value=float((abn_true & abn_pred).sum() / max(1, abn_true.sum()))))
        rows.append(dict(seed=seed, dataset=name, cls="abnormal", metric="Sp",
                         value=float((~abn_true & ~abn_pred).sum() / max(1, (~abn_true).sum()))))
        rows.append(dict(seed=seed, dataset=name, cls="macro", metric="F1", value=macro_f1(cm)))
        rows.append(dict(seed=seed, dataset=name, cls="all", metric="accuracy",
                         value=float(np.trace(cm) / cm.sum())))
        print(f"  {name}: macro-F1 {macro_f1(cm):.3f} | Se N/S/V/F = "
              + " ".join(f"{s:.3f}" for s in se[:4]) + f" | acc {np.trace(cm) / cm.sum():.4f}")
    return rows


def add_train_args(ap):
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--weight-power", type=float, default=0.5,
                    help="class weight = (balanced weight)**power; 1.0 = fully balanced")
    ap.add_argument("--weight-cap", type=float, default=30.0, help="upper limit on any class weight (Q has only 8 DS1 beats)")
    ap.add_argument("--rr-mode", choices=["raw", "patient"], default="patient",
                    help="RR inputs: raw seconds, or normalised by the 5-min average RR")
    ap.add_argument("--rr-scale", choices=["log-z", "none"], default="log-z")
    ap.add_argument("--val-mode", choices=["random", "stratified"], default="stratified")
    ap.add_argument("--min-epochs", type=int, default=5)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--augment", type=int, choices=[0, 1], default=0,
                    help="1 = shift/noise/baseline-drift augmentation of training beats")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results/baseline_metrics.csv")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    add_train_args(ap)
    a = ap.parse_args()
    seeds = a.seeds if a.seeds is not None else [a.seed if a.seed is not None else 0]
    rows = []
    for s in seeds:
        rows += run(s, a)
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.results, index=False)
    print("saved", a.results)


if __name__ == "__main__":
    main()
