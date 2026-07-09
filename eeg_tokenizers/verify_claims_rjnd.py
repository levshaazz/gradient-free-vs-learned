"""
Deterministic claim verifier for the RJND manuscript (Paper 2).

Every numeric claim in writing/paper_rjnd_body.tex (+ abstract) is checked
against a committed log in results/logs/. Emits writing/audit/claims_report.json
with, per claim: {id, section, claim_text, claimed, source, computed, status}.

status in {PASS, FAIL, UNSOURCED}.
  PASS      -- log value matches the manuscript within tolerance
  FAIL      -- log exists but disagrees with the manuscript
  UNSOURCED -- no committed log produces this number (must be located/softened)

This is the deterministic backbone; a separate multi-agent pass audits
completeness (claims this script missed) and adversarially rechecks FAIL/UNSOURCED.

    python -m eeg_tokenizers.verify_claims_rjnd
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .config import LOGS_DIR

AUDIT = Path(__file__).resolve().parent.parent / "writing" / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)

report = []


def add(cid, section, claim_text, claimed, computed, source, ok, tol=None, note=""):
    if computed is None:
        status = "UNSOURCED"
    elif ok is None:
        # numeric compare
        status = "PASS" if abs(float(claimed) - float(computed)) <= (tol or 0.005) else "FAIL"
    else:
        status = "PASS" if ok else "FAIL"
    report.append({"id": cid, "section": section, "claim": claim_text,
                   "claimed": claimed, "computed": computed, "source": source,
                   "status": status, "note": note})


# ── load logs ──────────────────────────────────────────────────────────────
def load_csv(name):
    return list(csv.DictReader(open(LOGS_DIR / name)))


nld = {r["dataset"]: r for r in json.load(open(LOGS_DIR / "nonlinear_dynamics.json"))}

# ── 1. NLD table (means) ───────────────────────────────────────────────────
nld_tab = {  # dataset: {invariant: claimed_rounded}
    "mental_arithmetic": dict(perm=0.593, samp=0.420, mob=0.127, det=0.953, lam=0.941),
    "epfl_p300":         dict(perm=0.623, samp=0.526, mob=0.203, det=0.984, lam=0.963),
    "sleep_edf":         dict(perm=0.953, samp=1.227, mob=0.581, det=0.492, lam=0.637),
    "bci_iv_2a":         dict(perm=0.706, samp=0.715, mob=0.426, det=0.652, lam=0.648),
    "physionet_mi":      dict(perm=0.903, samp=1.132, mob=0.438, det=0.422, lam=0.592),
    "ssvep_nakanishi":   dict(perm=0.975, samp=1.244, mob=0.377, det=0.520, lam=0.679),
}
keymap = dict(perm="perm_entropy", samp="sample_entropy", mob="hjorth_mobility",
              det="rqa_det", lam="rqa_lam")
for ds, claims in nld_tab.items():
    for k, claimed in claims.items():
        comp = nld[ds]["means"][keymap[k]]
        add(f"nld_tab.{ds}.{k}", "Sec4 Table tab:nld", f"{ds} {k}={claimed}",
            claimed, round(comp, 3), "nonlinear_dynamics.json", None, tol=0.001)

# ── 2. NLD group means (amplitude vs frequency; sleep counted as amplitude) ─
grp = {"amplitude": ["sleep_edf", "mental_arithmetic", "epfl_p300"],
       "frequency": ["bci_iv_2a", "physionet_mi", "ssvep_nakanishi"]}
grp_claims = {("amplitude", "perm"): 0.72, ("frequency", "perm"): 0.86,
              ("amplitude", "samp"): 0.72, ("frequency", "samp"): 1.03,
              ("amplitude", "mob"): 0.30, ("frequency", "mob"): 0.41,
              ("amplitude", "det"): 0.81, ("frequency", "det"): 0.53,
              ("amplitude", "lam"): 0.85, ("frequency", "lam"): 0.64}
for (g, k), claimed in grp_claims.items():
    comp = np.mean([nld[d]["means"][keymap[k]] for d in grp[g]])
    add(f"nld_grpmean.{g}.{k}", "Sec4.2 group means", f"{g} mean {k}={claimed}",
        claimed, round(comp, 3), "nonlinear_dynamics.json (sleep in amplitude group)",
        None, tol=0.01,
        note="INCONSISTENCY: tab:nld labels Sleep-EDF 'mixed' but group mean counts it as amplitude")

# spectral entropy does NOT separate (0.72 vs 0.73)
se_amp = np.mean([nld[d]["means"]["spectral_entropy"] for d in grp["amplitude"]])
se_frq = np.mean([nld[d]["means"]["spectral_entropy"] for d in grp["frequency"]])
add("nld_spec_amp", "Sec4.2", "spectral entropy amp=0.72", 0.72, round(se_amp, 3),
    "nonlinear_dynamics.json", None, tol=0.01)
add("nld_spec_frq", "Sec4.2", "spectral entropy freq=0.73", 0.73, round(se_frq, 3),
    "nonlinear_dynamics.json", None, tol=0.01)

# "6 of 7 invariants separate" -- count invariants whose amp/freq means differ in the stated direction
invs = ["perm_entropy", "sample_entropy", "hjorth_mobility", "hjorth_complexity",
        "spectral_entropy", "rqa_det", "rqa_lam"]
sep = 0
for iv in invs:
    a = np.mean([nld[d]["means"][iv] for d in grp["amplitude"]])
    f = np.mean([nld[d]["means"][iv] for d in grp["frequency"]])
    if abs(a - f) / max(abs(a), abs(f)) > 0.10:  # >10% relative gap = "separates"
        sep += 1
add("nld_6of7", "Sec4.2", "six of seven invariants separate", 6, sep,
    "nonlinear_dynamics.json (>10% relative gap)", None, tol=0.5)

# NOTE: the §4.3 supervised predictor and its negative control were REMOVED from
# the manuscript (2026-07-07): the correlation was a single-point (Sleep-EDF)
# leverage artifact -- excluding Sleep, fold r=-0.13 and dataset r=-0.43. The
# spectral-entropy r=-0.75 correlate was removed for the same reason (drops to
# -0.19 without Sleep). No predictive claim from the invariants remains; only the
# coding-type separation (nld_6of7), which is robust (holds without Sleep).

# ── 5. Main table kappa (tokenizers) ───────────────────────────────────────
tc = load_csv("tokenizer_comparison_results.csv")
BASELINES = {"PSD", "EEGNet", "SSVEP_FFT"}
agg = defaultdict(list)
for r in tc:
    if r.get("log_transform") != "False":          # main text = raw histograms
        continue
    v = int(r["vocab_size"])
    if r["tokenizer"] not in BASELINES and v != 256:  # tokenizers at V=256; baselines vocab=0
        continue
    agg[(r["tokenizer"], r["dataset"])].append((float(r["lr_kappa"]), float(r["rf_kappa"])))
main = {  # (tok, ds): claimed_best_kappa
    ("BPE", "sleep_edf"): 0.681, ("BPE", "mental_arithmetic"): 0.204,
    ("BPE", "bci_iv_2a"): 0.018, ("BPE", "physionet_mi"): 0.054,
    ("BPE", "epfl_p300"): 0.047, ("BPE", "ssvep_nakanishi"): 0.000,
    ("Unigram", "sleep_edf"): 0.666, ("WordPiece", "sleep_edf"): 0.589,
    ("VQ-VAE", "sleep_edf"): 0.562, ("VQ-VAE", "epfl_p300"): 0.065,
    ("PSD", "sleep_edf"): 0.770, ("EEGNet", "sleep_edf"): 0.699,
    ("EEGNet", "bci_iv_2a"): 0.272, ("EEGNet", "physionet_mi"): 0.405,
    ("EEGNet", "epfl_p300"): 0.517, ("SSVEP_FFT", "ssvep_nakanishi"): 0.659,
    ("PSD", "ssvep_nakanishi"): 0.071,
}
for (t, d), claimed in main.items():
    v = agg.get((t, d))
    if not v:
        add(f"main.{t}.{d}", "Sec3 Table tab:main", f"{t}/{d} kappa={claimed}",
            claimed, None, "tokenizer_comparison_results.csv", None); continue
    lr = np.mean([x[0] for x in v]); rf = np.mean([x[1] for x in v])
    add(f"main.{t}.{d}", "Sec3 Table tab:main", f"{t}/{d} kappa={claimed}",
        claimed, round(max(lr, rf), 3), "tokenizer_comparison_results.csv", None, tol=0.002)

# ── 5b. tab:nld kappa column = best gradient-free per Table 1 (iter-1 fix) ──
nld_kappa_claims = {"sleep_edf": 0.681, "mental_arithmetic": 0.204, "epfl_p300": 0.048,
                    "bci_iv_2a": 0.034, "physionet_mi": 0.056, "ssvep_nakanishi": 0.004}
GF = ["BPE", "Unigram", "WordPiece"]
for ds, claimed in nld_kappa_claims.items():
    best = max(max(np.mean([x[0] for x in agg[(t, ds)]]),
                   np.mean([x[1] for x in agg[(t, ds)]])) for t in GF if agg.get((t, ds)))
    add(f"nld_kappa.{ds}", "Sec4 Table tab:nld", f"{ds} best-gradient-free kappa={claimed}",
        claimed, round(best, 3), "tokenizer_comparison_results.csv (max over BPE/Unigram/WordPiece)",
        None, tol=0.002, note="iter-1 fix: tab:nld kappa column now = best gradient-free")

# ── 5c. Observation-2 gap + counts surfaced by consistency pass ────────────
add("gap_sleep", "Sec3 Obs2", "largest gap Sleep BPE-VQVAE Delta kappa=+0.119", 0.119,
    round(0.681 - 0.562, 3), "tokenizer_comparison_results.csv (0.681-0.562)", None, tol=0.001)
add("freq_bound", "abstract/Obs1", "frequency-coded tokenizers kappa<0.06", 0.06,
    round(max(max(np.mean([x[0] for x in agg[(t, d)]]), np.mean([x[1] for x in agg[(t, d)]]))
              for t in GF for d in ["bci_iv_2a", "physionet_mi", "ssvep_nakanishi"]
              if agg.get((t, d))), 3),
    "tokenizer_comparison_results.csv (max GF kappa over frequency-coded)",
    None, tol=0.005, note="iter-1 fix: was <0.05, but PhysioNet Unigram=0.056")

# ── 5d. FULL tab:main parse-based check (every printed cell) ───────────────
import re as _re
_body = (Path(__file__).resolve().parent.parent / "writing" / "paper_rjnd_body.tex").read_text(encoding="utf-8")
_col_ds = ["sleep_edf", "mental_arithmetic", "bci_iv_2a", "physionet_mi", "epfl_p300", "ssvep_nakanishi"]
def _cellnum(c):
    c = _re.sub(r"\\textbf\{([^}]*)\}", r"\1", c)
    c = _re.sub(r"\$_\{[^}]*\}\$", "", c).replace("$", "").strip()
    m = _re.match(r"-?\d+\.\d+", c)
    return float(m.group(0)) if m else None
for tok in ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]:
    mrow = _re.search(r"(?m)^" + _re.escape(tok) + r"\s+&(.*?)\\\\", _body)
    if not mrow:
        continue
    cells = mrow.group(1).split("&")
    for i, ds in enumerate(_col_ds):
        if i >= len(cells):
            break
        claimed = _cellnum(cells[i])
        if claimed is None:
            continue
        v = agg.get((tok, ds))
        comp = round(max(np.mean([x[0] for x in v]), np.mean([x[1] for x in v])), 3) if v else None
        add(f"maintbl.{tok}.{ds}", "Sec3 tab:main (parsed)", f"{tok}/{ds}={claimed}",
            claimed, comp, "tokenizer_comparison_results.csv", None, tol=0.002)

# ── 5e. per-fold BPE<->Unigram correlation r=0.98 (Sleep-EDF) ──────────────
_pf = load_csv("per_fold_results.csv")
def _foldvec(tok, metric="fold_kappa_rf"):
    d = {}
    for r in _pf:
        if r["tokenizer"] == tok and r["dataset"] == "sleep_edf" and r["seed"] == "42" \
                and r["vocab_size"] == "256":
            d[r["fold"]] = float(r[metric])
    return d
_b, _u = _foldvec("BPE"), _foldvec("Unigram")
_common = sorted(set(_b) & set(_u))
if len(_common) >= 3:
    _r = pearsonr([_b[f] for f in _common], [_u[f] for f in _common])[0]
    add("perfold_bpe_unigram_r", "Sec6", "per-fold BPE<->Unigram r=0.98", 0.98, round(_r, 2),
        "per_fold_results.csv (Sleep RF seed42)", None, tol=0.03)

# ── 6. MI table (uses the 2nd sleep_edf row-set) ───────────────────────────
mi = load_csv("exp_mutual_info_results.csv")
mi_sleep = [r for r in mi if r["dataset"] == "sleep_edf"]
# manuscript values match the SECOND occurrence per tokenizer
mi_claims = {"BPE": 66.2, "Unigram": 69.1, "RandomMerge": 24.4, "WordPiece": 7.9}
seen = defaultdict(list)
for r in mi_sleep:
    seen[r["tokenizer"]].append(float(r["mi_bits"]))
for tok, claimed in mi_claims.items():
    vals = seen.get(tok, [])
    comp = round(vals[-1], 1) if vals else None
    add(f"mi.{tok}", "Sec4 Table tab:mi", f"{tok} MI={claimed} bits", claimed, comp,
        "exp_mutual_info_results.csv (2nd sleep_edf set)", None, tol=0.1,
        note="FLAG: CSV has two sleep_edf row-sets (e.g. BPE 79.33 vs 66.18); manuscript uses the 2nd")

# ── 7. Hybrid table ────────────────────────────────────────────────────────
hy = load_csv("exp_hybrid_results.csv")
hyd = {(r["method"], r["dataset"]): float(r["kappa"]) for r in hy}
hyclaims = {("fusion_mlp", "sleep_edf"): 0.803, ("fusion_mlp", "mental_arithmetic"): 0.356,
            ("fusion_mlp", "bci_iv_2a"): 0.051, ("bpe_only", "sleep_edf"): 0.649,
            ("psd_only", "sleep_edf"): 0.697, ("concat", "sleep_edf"): 0.712,
            ("spectral_bpe", "mental_arithmetic"): -0.244}
for (m, d), claimed in hyclaims.items():
    comp = hyd.get((m, d))
    add(f"hybrid.{m}.{d}", "Sec5 Table tab:hybrid", f"{m}/{d} kappa={claimed}",
        claimed, round(comp, 3) if comp is not None else None,
        "exp_hybrid_results.csv", None, tol=0.002)

# ── 8. Transfer P300->Sleep +0.105 (two blocks; manuscript uses block 2) ────
tr = load_csv("exp_transfer_results.csv")
p2s = [round(float(r["delta"]), 4) for r in tr if r["tokenizer"] == "BPE"
       and r["source"] == "epfl_p300" and r["target"] == "sleep_edf"]
match = any(abs(d - 0.105) <= 0.005 for d in p2s)
add("transfer_p300_sleep", "Sec5 transfer", "P300->Sleep Delta kappa=+0.105",
    0.105, p2s, "exp_transfer_results.csv", match,
    note=f"two blocks present {p2s}; manuscript uses block2 (+0.1051) and discloses "
         f"'one of two blocks'. Unigram/-0.004 & WordPiece/-0.025 also match block2.")
# same-pair specificity claims (block 2)
u2 = [round(float(r["delta"]), 4) for r in tr if r["tokenizer"] == "Unigram"
      and r["source"] == "epfl_p300" and r["target"] == "sleep_edf"]
w2 = [round(float(r["delta"]), 4) for r in tr if r["tokenizer"] == "WordPiece"
      and r["source"] == "epfl_p300" and r["target"] == "sleep_edf"]
add("transfer_unigram", "Sec5", "Unigram P300->Sleep Delta=-0.004", -0.004, u2,
    "exp_transfer_results.csv", any(abs(d + 0.004) <= 0.002 for d in u2))
add("transfer_wordpiece", "Sec5", "WordPiece P300->Sleep Delta=-0.025", -0.025, w2,
    "exp_transfer_results.csv", any(abs(d + 0.025) <= 0.002 for d in w2))

# ── 9. Cohen's d = 1.6 -- recompute from per_fold (seed 42, 5 folds, RF) ─────
pf = load_csv("per_fold_results.csv")
def fold_rf(tok, ds, seed=42, V=256):
    return [float(r["fold_kappa_rf"]) for r in pf if r["tokenizer"] == tok
            and r["dataset"] == ds and int(r["seed"]) == seed and int(r["vocab_size"]) == V]
bpe = np.array(fold_rf("BPE", "sleep_edf")); vq = np.array(fold_rf("VQ-VAE", "sleep_edf"))
d_val = None
if len(bpe) and len(vq):
    sp = np.sqrt(((len(bpe) - 1) * bpe.var(ddof=1) + (len(vq) - 1) * vq.var(ddof=1))
                 / (len(bpe) + len(vq) - 2))
    d_val = round(float((bpe.mean() - vq.mean()) / (sp + 1e-12)), 2)  # independent-samples d
add("cohens_d", "Sec5/Sec3", "BPE vs VQ-VAE Sleep Cohen's d=1.6", 1.6, d_val,
    "per_fold_results.csv (seed42, RF folds, independent-samples d)", None, tol=0.15,
    note="RESOLVED: manuscript d=1.6 = independent-samples RF Cohen's d (1.62); "
         "paired d would be 1.02 -- state the definition in text to avoid ambiguity")

# ── 9b. compression ratios (mean over datasets, exp_mutual_info) ────────────
mi_all = load_csv("exp_mutual_info_results.csv")
def mean_compression(tok):
    vals = [float(r["compression_ratio"]) for r in mi_all if r["tokenizer"] == tok]
    return round(float(np.mean(vals)), 2) if vals else None
for tok, claimed in [("BPE", 1.26), ("Unigram", 1.29), ("WordPiece", 1.02)]:
    add(f"compress.{tok}", "Sec3", f"{tok} mean compression {claimed}x", claimed,
        mean_compression(tok), "exp_mutual_info_results.csv (mean over rows)", None, tol=0.15,
        note="manuscript 'mean compression' = mean over datasets; CSV has 2 sleep blocks")

# ── 9c. MI vs accuracy Pearson r=0.95 ───────────────────────────────────────
mi_pts = [(float(r["mi_bits"]), float(r["best_kappa"])) for r in mi_all]
mi_r = round(pearsonr([p[0] for p in mi_pts], [p[1] for p in mi_pts])[0], 2)
add("mi_pearson", "Sec4", "MI positively associated with accuracy (qualitative)",
    "qualitative", f"r_allrows={mi_r}", "exp_mutual_info_results.csv", mi_r > 0.5,
    note="RESOLVED: precise r=0.95 was not reproducible (all-rows r=0.76, sleep r=0.45); "
         "text softened to qualitative positive association")

# ── 9d. Sleep per-class F1 (BPE RF, seed42) ─────────────────────────────────
f1rows = [r for r in pf if r["tokenizer"] == "BPE" and r["dataset"] == "sleep_edf"
          and int(r["seed"]) == 42 and int(r["vocab_size"]) == 256]
comp_f1 = None
if f1rows:
    mats = [list(map(float, r["per_class_f1_rf"].split(";"))) for r in f1rows
            if r.get("per_class_f1_rf")]
    if mats:
        comp_f1 = [round(x, 3) for x in np.mean(mats, axis=0)]
claimed_f1 = [0.946, 0.080, 0.707, 0.789, 0.269]
f1_ok = (comp_f1 is not None and len(comp_f1) == len(claimed_f1)
         and all(abs(a - b) <= 0.05 for a, b in zip(claimed_f1, comp_f1)))
add("perclass_f1", "Sec5", "Sleep per-class F1 Wake.946 N1.080 N2.707 N3.789 REM.269",
    claimed_f1, comp_f1, "per_fold_results.csv (BPE RF seed42)",
    (None if comp_f1 is None else f1_ok), note="order Wake/N1/N2/N3/REM vs per_class_f1_rf")

# ── 10. Counts / metadata ──────────────────────────────────────────────────
add("count_folds2520", "abstract/Sec1", "2520 per-fold measurements", 2520,
    len(load_csv("per_fold_results.csv")) - 0, "per_fold_results.csv",
    None, tol=1, note="CSV rows incl header; check exact count")
add("count_points850", "abstract/Sec1", "850 experimental points", 850,
    len(load_csv("tokenizer_comparison_results.csv")), "tokenizer_comparison_results.csv",
    None, tol=1)
add("count_pred_folds", "Sec4.3", "n=42 predictor folds", 42,
    len(load_csv("amplitude_decode_folds.csv")), "amplitude_decode_folds.csv",
    None, tol=0)

# ── 10. Friedman RECOMPUTED from Table-2 kappa (iter-5 fix) ─────────────────
# statistical_tests.json ranked on a metric inconsistent with tab:main (it put
# PSD below the tokenizers); recompute from the printed best-kappa table so the
# reported chi2/p/ranks are reproducible from the manuscript's own Table 2.
from scipy.stats import friedmanchisquare, rankdata
fried_methods = ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]
# use the PRINTED Table-2 cell values (what a referee reproduces by hand), parsed
Mtab = []
for t in fried_methods:
    mrow = _re.search(r"(?m)^" + _re.escape(t) + r"\s+&(.*?)\\\\", _body)
    cells = mrow.group(1).split("&") if mrow else []
    row = [(_cellnum(cells[i]) if i < len(cells) else np.nan) for i in range(len(_col_ds))]
    Mtab.append([np.nan if x is None else x for x in row])
Mtab = np.array(Mtab)                       # methods x datasets (printed kappa)
# CORRECT orientation: each argument = one METHOD across the datasets (blocks).
fchi, fp = friedmanchisquare(*[Mtab[i, :] for i in range(Mtab.shape[0])])
franks = np.array([rankdata(-Mtab[:, j]) for j in range(Mtab.shape[1])]).T.mean(1)
frank = dict(zip(fried_methods, franks))
add("friedman_chi2", "Sec5", "Friedman chi2=5.54 (from Table 2, n.s.)", 5.54, round(fchi, 2),
    "recomputed from printed Table 2 (6 methods as treatments x 6 datasets)", None, tol=0.1,
    note="iter-6 fix: prior scipy call was transposed (gave spurious 23.52); correct chi2~5.5, p~0.35")
add("friedman_p", "Sec5", "Friedman p=0.35 (non-significant)", 0.35, round(fp, 2),
    "recomputed", None, tol=0.03)
for m, claimed in [("PSD", 2.33), ("EEGNet", 2.67), ("Unigram", 3.75),
                   ("BPE", 4.00), ("WordPiece", 4.08), ("VQ-VAE", 4.17)]:
    add(f"friedman_rank.{m}", "Sec5", f"{m} mean rank={claimed}", claimed,
        round(frank[m], 2), "recomputed from Table 2", None, tol=0.02)

# ── 11. compute cost 79-94x PSD (elapsed_s) ────────────────────────────────
el = defaultdict(list)
for r in tc:
    if r.get("log_transform") != "False":
        continue
    try:
        el[r["tokenizer"]].append(float(r["elapsed_s"]))
    except (KeyError, ValueError):
        pass
psd_t = np.mean(el.get("PSD", [np.nan]))
ratios = {t: np.mean(el[t]) / psd_t for t in ["BPE", "Unigram", "WordPiece"] if el.get(t)}
lo, hi = (round(min(ratios.values())), round(max(ratios.values()))) if ratios else (None, None)
add("compute_cost", "Sec6", "gradient-free 79-94x PSD compute", "79-94",
    f"{lo}-{hi}", "tokenizer_comparison_results.csv elapsed_s",
    lo is not None and 78 <= lo <= 80 and 93 <= hi <= 95)


# ── 12. iter-2 coverage: entropy/perplexity, per-fold, Table-4 compression, folds
mi_sleep2 = {}
for r in mi_sleep:
    mi_sleep2[r["tokenizer"]] = r          # last occurrence = 2nd block
for tok, ent, ppl, comp in [("BPE", 6.48, 89, 1.13), ("Unigram", 6.97, 126, 1.23),
                            ("RandomMerge", 6.11, 69, 1.02), ("WordPiece", 6.01, 64, 1.01)]:
    r = mi_sleep2.get(tok, {})
    add(f"mi_entropy.{tok}", "Sec4 tab:mi", f"{tok} entropy={ent}", ent,
        round(float(r["entropy_rate"]), 2) if r else None, "exp_mutual_info_results.csv", None, tol=0.01)
    add(f"mi_perplexity.{tok}", "Sec4 tab:mi", f"{tok} perplexity={ppl}", ppl,
        round(float(r["perplexity"])) if r else None, "exp_mutual_info_results.csv", None, tol=1)
    add(f"mi_compress.{tok}", "Sec4 tab:mi", f"{tok} sleep compression={comp}", comp,
        round(float(r["compression_ratio"]), 2) if r else None, "exp_mutual_info_results.csv", None, tol=0.005)
# per-fold Sleep-EDF BPE seed42 RF folds 2 and 3
for fold, claimed in [("2", 0.737), ("3", 0.604)]:
    vals = [float(r["fold_kappa_rf"]) for r in pf if r["tokenizer"] == "BPE"
            and r["dataset"] == "sleep_edf" and r["seed"] == "42"
            and r["vocab_size"] == "256" and r["fold"] == fold]
    add(f"perfold_sleep.{fold}", "Sec6", f"Sleep BPE RF fold{fold}={claimed}", claimed,
        round(vals[0], 3) if vals else None, "per_fold_results.csv", None, tol=0.001)
# n=42 fold breakdown: SSVEP has 8 LOSO folds
ssvep_folds = len(set(r["fold"] for r in pf if r["tokenizer"] == "BPE"
                      and r["dataset"] == "ssvep_nakanishi" and r["seed"] == "42"
                      and r["vocab_size"] == "256"))
add("ssvep_folds", "Sec4.3", "SSVEP contributes 8 LOSO folds (n=42)", 8, ssvep_folds,
    "per_fold_results.csv", ssvep_folds == 8, note="9+10+8+5+5+5=42")

# ── write ──────────────────────────────────────────────────────────────────
counts = defaultdict(int)
for r in report:
    counts[r["status"]] += 1
out = {"summary": dict(counts), "n_claims": len(report), "claims": report}
(AUDIT / "claims_report.json").write_text(json.dumps(out, indent=2))
print(f"Verified {len(report)} claims:", dict(counts))
for r in report:
    if r["status"] != "PASS":
        print(f"  [{r['status']}] {r['id']}: claimed={r['claimed']} computed={r['computed']}"
              f"  {r['note'][:80]}")
