"""Fixed protocol constants. Freeze these (git tag) before running any experiment.

Everything here follows the Methods section of the article:
  - 360 Hz, 256-sample window (90 before / 165 after the R peak)
  - AAMI classes N,S,V,F,Q
  - de Chazal DS1/DS2 inter-patient split, paced records excluded
VERIFY the record lists below against de Chazal et al. (2004) before you trust results.
"""

FS = 360                  # common sampling rate (Hz)
PRE, POST = 90, 165       # samples before / after R peak -> window = PRE + 1 + POST = 256
WIN = PRE + 1 + POST
BAND = (0.5, 40.0)        # Butterworth band-pass edges (Hz), 2nd order, zero-phase
RR_MEAN_N = 10            # local mean over the previous 10 RR intervals
RR_AVG_SEC = 300.0        # causal long-term RR average window (s) for per-patient normalisation

CLASSES = ["N", "S", "V", "F", "Q"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
MACRO_CLASSES = [0, 1, 2, 3]   # macro-F1 over N,S,V,F only (Q excluded, as in the article)

# AAMI EC57 grouping of PhysioNet beat annotation symbols.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

PACED = ["102", "104", "107", "217"]

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

# Per-database lead choice (single lead, as in the article) and annotation extension.
DATASETS = {
    "mitdb":    {"lead": "MLII", "ext": "atr"},
    "incartdb": {"lead": "II",   "ext": "atr"},
    "svdb":     {"lead": None,   "ext": "atr"},   # None -> first channel (index 0)
}
