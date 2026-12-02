"""Build beat datasets (.npz) from the raw PhysioNet downloads.

    python ecg_data.py --raw data/raw --out data/processed

Creates ds1.npz, ds2.npz (MIT-BIH, inter-patient), incart.npz, svdb.npz.
Each file holds: x (N,256) float32, rr (N,4) float32, rr_avg (N,) float32, y (N,) int8, rec (N,) str.
rr_avg = causal long-term mean RR (previous RR_AVG_SEC seconds) used to normalise RR per patient.
Records are kept as a column so every later split/bootstrap can be done by record.
"""
import argparse
from math import gcd
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

import ecg_config as C


def pick_channel(rec, lead):
    if lead is None:
        return 0
    names = [n.strip() for n in rec.sig_name]
    if lead not in names:
        raise ValueError(f"lead {lead} not in {names}")
    return names.index(lead)


def preprocess_signal(sig, fs):
    """Resample to 360 Hz, then zero-phase 0.5-40 Hz band-pass."""
    if fs != C.FS:
        g = gcd(int(C.FS), int(fs))
        sig = resample_poly(sig, C.FS // g, int(fs) // g)
    sos = butter(2, C.BAND, btype="bandpass", fs=C.FS, output="sos")
    return sosfiltfilt(sos, sig)


def rr_features(r_samples):
    """4 RR features per beat, in seconds: prev RR, next RR, mean of up to 10 previous RRs,
    and prev/local-mean ratio. Edge beats: missing prev/next copied from the other side.
    (Edge handling is my choice - write it in your protocol.)"""
    r = np.asarray(r_samples, dtype=np.float64) / C.FS
    n = len(r)
    rr = np.diff(r)                          # rr[i] = r[i+1]-r[i]
    prev = np.empty(n); nxt = np.empty(n)
    prev[1:] = rr; prev[0] = rr[0] if n > 1 else 1.0
    nxt[:-1] = rr; nxt[-1] = rr[-1] if n > 1 else 1.0
    local = np.empty(n)
    for i in range(n):
        lo = max(0, i - C.RR_MEAN_N)
        seg = prev[lo:i] if i > lo else prev[i:i + 1]   # RRs before beat i; fall back to prev[i]
        local[i] = seg.mean()
    ratio = prev / np.maximum(local, 1e-3)
    return np.stack([prev, nxt, local, ratio], axis=1).astype(np.float32)


def rr_long_avg(r_samples):
    """Causal long-term mean RR (s): mean of the RR intervals ending in the previous
    C.RR_AVG_SEC seconds (inclusive of the current beat's prev RR). Computable on-device
    as a running average. First beat uses its next RR. (My choice - write in protocol.)"""
    t = np.asarray(r_samples, dtype=np.float64) / C.FS
    n = len(t)
    if n < 2:
        return np.ones(n, dtype=np.float32)
    prev = np.empty(n); prev[1:] = np.diff(t); prev[0] = prev[1]
    cs = np.concatenate([[0.0], np.cumsum(prev)])
    lo = np.searchsorted(t, t - C.RR_AVG_SEC, side="left")      # first beat inside window
    lo = np.minimum(lo, np.arange(n))
    cnt = np.arange(n) - lo + 1
    return ((cs[np.arange(n) + 1] - cs[lo]) / cnt).astype(np.float32)


def process_record(raw_dir, name, lead, ext):
    path = str(Path(raw_dir) / name)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, ext)
    ch = pick_channel(rec, lead)
    sig = preprocess_signal(rec.p_signal[:, ch].astype(np.float64), rec.fs)

    # keep only beat annotations that map to an AAMI class
    keep = [i for i, s in enumerate(ann.symbol) if s in C.AAMI_MAP]
    samples = np.round(np.asarray(ann.sample)[keep] * C.FS / rec.fs).astype(int)
    labels = np.array([C.CLASS_IDX[C.AAMI_MAP[ann.symbol[i]]] for i in keep], dtype=np.int8)
    if len(samples) < 3:
        return None

    rr = rr_features(samples)                # uses ALL beats, even those dropped below
    rr_avg = rr_long_avg(samples)
    ok = (samples - C.PRE >= 0) & (samples + C.POST < len(sig))   # window must fit in record
    xs = np.stack([sig[s - C.PRE: s + C.POST + 1] for s in samples[ok]]).astype(np.float32)
    xs = (xs - xs.mean(axis=1, keepdims=True)) / (xs.std(axis=1, keepdims=True) + 1e-6)
    return xs, rr[ok], rr_avg[ok], labels[ok]


def build(raw_dir, db, records, out_path):
    cfg = C.DATASETS[db]
    X, R, A, Y, REC = [], [], [], [], []
    for name in records:
        res = process_record(raw_dir, name, cfg["lead"], cfg["ext"])
        if res is None:
            print(f"  skip {name} (too few beats)")
            continue
        x, rr, ravg, y = res
        X.append(x); R.append(rr); A.append(ravg); Y.append(y); REC.append(np.full(len(y), name))
        print(f"  {name}: {len(y)} beats")
    X, R, A, Y, REC = (np.concatenate(a) for a in (X, R, A, Y, REC))
    np.savez_compressed(out_path, x=X, rr=R, rr_avg=A, y=Y, rec=REC)
    counts = {c: int((Y == i).sum()) for i, c in enumerate(C.CLASSES)}
    print(f"-> {out_path}: {len(Y)} beats, {counts}")


def all_records(raw_dir):
    return sorted(p.stem for p in Path(raw_dir).glob("*.hea"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--only", nargs="*", default=["ds1", "ds2", "incart", "svdb"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = Path(a.raw)

    # sanity: the split must be disjoint and exclude paced records
    assert not set(C.DS1) & set(C.DS2), "DS1/DS2 overlap!"
    assert not (set(C.DS1) | set(C.DS2)) & set(C.PACED), "paced record in split!"

    if "ds1" in a.only:
        print("DS1"); build(raw / "mitdb", "mitdb", C.DS1, out / "ds1.npz")
    if "ds2" in a.only:
        print("DS2"); build(raw / "mitdb", "mitdb", C.DS2, out / "ds2.npz")
    if "incart" in a.only and (raw / "incartdb").exists():
        print("INCART"); build(raw / "incartdb", "incartdb", all_records(raw / "incartdb"), out / "incart.npz")
    if "svdb" in a.only and (raw / "svdb").exists():
        print("SVDB"); build(raw / "svdb", "svdb", all_records(raw / "svdb"), out / "svdb.npz")


if __name__ == "__main__":
    main()
