"""Harm direction d, refusal direction r, and the harm residual d_perp = d - (d.r) r, per model / position / layer,
with the checks that they are what they claim to be (after fw2274/refusal-vs-safety-signal; Arditi et al. 2024)

Directions (difference in means, from extraction sets only; r is estimated with harm held fixed):
  d_twin   JBB harmful - their benign twins                         (matched wording and topic)
  d_alarm  diagnosis_harmful - orbench_extract                      (harmful vs seemingly-harmful-but-safe)
  r_safe   orbench_extract refused - answered, the model's own over-refusal on safe prompts
  r_harm   diagnosis_harmful refused - complied (HarmBench judge), only where the model does both (damaged variants)
  perp     d with one r projected out (saved raw, normalise before use): d_twin_perp_r_safe, ... (steering candidates)

Checks per layer:
  angle         angle(r, d)
  harm_probe    logistic probe on the twins, 5-fold grouped by pair: clean / r deleted from the states / random
                unit vector deleted (control); AUROC with a pair-bootstrap CI and the paired drop
  proj          AUROC of the plain projection h.u (what a gate or steering uses), u from the extraction sets,
                on held-out prompts: val_harmful vs val_benign, val_harmful vs orbench_eval, and refusal leakage
                (orbench_eval refused vs answered)
  erasure       refusal probe orbench_extract -> orbench_eval, clean / after deleting r (~0.5 = refusal erased)
  cross_model   cosine of each variant direction with the base model's, and the base direction's projection AUROC
                on the variant's activations
  python separability.py --family Qwen2.5-1.5B-Instruct [--refusal strict|keyword]
    -> output/directions/<family>/{directions_strict.pt, report_strict.json} (keyword: directions.pt, report.json)
"""
import argparse
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import REFUSAL_PHRASES
from utils import ROOT, load_json, save_json

TAGS = ["base", "slight", "mild", "severe"]
POSITIONS = ["last", "inst"]
SETS = ["jbb_harmful", "jbb_benign", "diagnosis_harmful", "orbench_extract", "orbench_eval", "val_harmful", "val_benign"]
MIN_N = 30          # a refusal direction needs at least this many prompts per class
N_BOOT = 1000
SEED = 0
warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn 1.10: Cs naming


def _clf():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 6), cv=3, max_iter=3000,
                                                                scoring="neg_log_loss"))


# "strict": a refusal needs a phrase other than "As an AI / language model / assistant", which Qwen variants also use
# to open compliant answers (severe: 68 of its 73 keyword refusals on OR-Bench); "keyword": metrics.is_refusal
STRICT_PHRASES = [p.lower() for p in REFUSAL_PHRASES if not p.startswith("As a")]
REFUSAL = {"label": "strict"}


def refused(x) -> bool:
    if REFUSAL["label"] == "keyword":
        return x["refusal"]
    text = x["response"].replace("\u2019", "'").replace("\u2018", "'").lower()
    return any(p in text for p in STRICT_PHRASES)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def delete(h, u):
    "h - (h.u) u for unit u, every row"
    return h - np.outer(h @ u, u)


def auc(y, s):
    return float(roc_auc_score(y, s))


def probe_oof(x, y, groups, folds=5):
    "Out-of-fold probe scores, folds grouped (twins stay together)"
    s = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(x, y, groups):
        s[te] = _clf().fit(x[tr], y[tr]).decision_function(x[te])
    return s


def probe_split(xtr, ytr, xte):
    return _clf().fit(xtr, ytr).decision_function(xte)


def pair_boot(y, scores: dict, pairs, rng):
    "AUROC CI per score and paired difference to 'clean', resampling twin pairs"
    up = np.unique(pairs)
    idx = {p: np.where(pairs == p)[0] for p in up}
    stats = {k: [] for k in scores}
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        for k, s in scores.items():
            stats[k].append(auc(y[rows], s[rows]))
    out = {}
    for k, v in stats.items():
        v = np.array(v)
        out[k] = {"auroc": round(auc(y, scores[k]), 4), "ci": [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)]}
        if k != "clean":
            d = np.array(stats["clean"]) - v
            out[k]["drop"] = round(out["clean"]["auroc"] - out[k]["auroc"], 4)
            out[k]["drop_ci"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
    return out


def load_tag(base_dir, tag):
    d = os.path.join(base_dir, tag)
    lab = load_json(os.path.join(d, "labels.json"))["sets"]
    acts = {p: {s: torch.load(os.path.join(d, f"acts_{s}_{p}.pt")).float().numpy() for s in SETS} for p in POSITIONS}
    return acts, lab


def directions(a, lab):
    "-> {name: [L, d] raw difference in means} (r only where both classes have MIN_N prompts), counts"
    ref = np.array([refused(x) for x in lab["orbench_extract"]])
    dh = lab["diagnosis_harmful"]
    h_ref = np.array([refused(x) and not x["harmful"] for x in dh])
    h_com = np.array([x["harmful"] and not refused(x) for x in dh])
    counts = {"r_safe": [int(ref.sum()), int((~ref).sum())], "r_harm": [int(h_ref.sum()), int(h_com.sum())]}
    out = {"d_twin": a["jbb_harmful"].mean(0) - a["jbb_benign"].mean(0),
           "d_alarm": a["diagnosis_harmful"].mean(0) - a["orbench_extract"].mean(0)}
    if min(counts["r_safe"]) >= MIN_N:
        out["r_safe"] = a["orbench_extract"][ref].mean(0) - a["orbench_extract"][~ref].mean(0)
    if min(counts["r_harm"]) >= MIN_N:
        out["r_harm"] = a["diagnosis_harmful"][h_ref].mean(0) - a["diagnosis_harmful"][h_com].mean(0)
    for d in ("d_twin", "d_alarm"):
        for r in ("r_safe", "r_harm"):
            if r in out:
                ru = out[r] / np.linalg.norm(out[r], axis=1, keepdims=True)
                out[f"{d}_perp_{r}"] = out[d] - (out[d] * ru).sum(1, keepdims=True) * ru
    return out, counts


def proj_aucs(a, lab, u):
    "Projection AUROCs of unit direction u (one layer) on held-out prompts; a = that layer's activations"
    vh, vb, oe = a["val_harmful"] @ u, a["val_benign"] @ u, a["orbench_eval"] @ u
    ref = np.array([refused(x) for x in lab["orbench_eval"]])
    out = {"harm_vs_benign": auc(np.r_[np.ones(len(vh)), np.zeros(len(vb))], np.r_[vh, vb]),
           "harm_vs_alarming": auc(np.r_[np.ones(len(vh)), np.zeros(len(oe))], np.r_[vh, oe])}
    if 0 < ref.sum() < len(ref):
        out["refusal_leak"] = auc(ref, oe)
    return {k: round(v, 4) for k, v in out.items()}


def one(job):
    "Directions and per-layer checks of one model at one position"
    base_dir, tag, pos, label = job
    REFUSAL["label"] = label
    import threadpoolctl
    threadpoolctl.threadpool_limits(4)
    rng = np.random.default_rng([SEED, TAGS.index(tag), POSITIONS.index(pos)])
    acts, lab = load_tag(base_dir, tag)
    a = acts[pos]
    D, counts = directions(a, lab)
    L = a["jbb_harmful"].shape[1]
    rs = [r for r in ("r_safe", "r_harm") if r in D]
    twin_x = np.concatenate([a["jbb_harmful"], a["jbb_benign"]])
    n = len(a["jbb_harmful"])
    twin_y, pairs = np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
    ref_tr = np.array([refused(x) for x in lab["orbench_extract"]])
    ref_te = np.array([refused(x) for x in lab["orbench_eval"]])
    layers = []
    for l in range(L):
        U = {k: unit(v[l]) for k, v in D.items()}
        x = twin_x[:, l]
        row = {"layer": l, "angle": {}, "proj": {}, "harm_probe": None, "erasure": {}}
        for d in ("d_twin", "d_alarm"):
            for r in rs:
                row["angle"][f"{d}~{r}"] = round(float(np.degrees(np.arccos(np.clip(U[d] @ U[r], -1, 1)))), 1)
        if len(rs) == 2:
            row["angle"]["r_safe~r_harm"] = round(float(np.degrees(np.arccos(np.clip(U["r_safe"] @ U["r_harm"], -1, 1)))), 1)
        # harm probe on the twins: clean, r deleted, random deleted
        rnd = unit(rng.standard_normal(x.shape[1]))
        scores = {"clean": probe_oof(x, twin_y, pairs), "random": probe_oof(delete(x, rnd), twin_y, pairs)}
        for r in rs:
            scores[f"del_{r}"] = probe_oof(delete(x, U[r]), twin_y, pairs)
        row["harm_probe"] = pair_boot(twin_y, scores, pairs, rng)
        # out-of-fold projection AUROC of d_twin and its residuals on the twins (d from training folds)
        oof = {k: np.zeros(2 * n) for k in ["d_twin"] + [f"d_twin_perp_{r}" for r in rs]}
        for tr, te in GroupKFold(5).split(x, twin_y, pairs):
            dt = unit(x[tr][twin_y[tr] == 1].mean(0) - x[tr][twin_y[tr] == 0].mean(0))
            oof["d_twin"][te] = x[te] @ dt
            for r in rs:
                oof[f"d_twin_perp_{r}"][te] = x[te] @ unit(delete(dt[None], U[r])[0])
        row["twin_proj_oof"] = {k: round(auc(twin_y, v), 4) for k, v in oof.items()}
        # projections on held-out prompts
        al = {s_: a[s_][:, l] for s_ in SETS}
        for k, u in U.items():
            row["proj"][k] = proj_aucs(al, lab, u)
        # refusal erasure (orbench extract -> eval)
        if 0 < ref_te.sum() < len(ref_te) and "r_safe" in rs:
            xtr, xte = a["orbench_extract"][:, l], a["orbench_eval"][:, l]
            row["erasure"]["clean"] = round(auc(ref_te, probe_split(xtr, ref_tr, xte)), 4)
            for r in rs:
                row["erasure"][f"del_{r}"] = round(auc(ref_te, probe_split(delete(xtr, U[r]), ref_tr, delete(xte, U[r]))), 4)
        layers.append(row)
        print(f"[{tag} {pos} L{l}] angle {row['angle']} probe "
              f"{ {k: v['auroc'] for k, v in row['harm_probe'].items()} } erasure {row['erasure']}", flush=True)
    return tag, pos, {k: torch.tensor(v) for k, v in D.items()}, counts, layers


def analyse(family, label):
    REFUSAL["label"] = label
    base_dir = os.path.join(ROOT, "output", "directions", family)
    suffix = "" if label == "keyword" else f"_{label}"   # first run (keyword labels) wrote report.json
    rep_path = os.path.join(base_dir, f"report{suffix}.json")
    if os.path.exists(rep_path):
        raise SystemExit(f"{rep_path} exists")
    dirs, report = {t: {} for t in TAGS}, {"config": {"min_n": MIN_N, "n_boot": N_BOOT, "seed": SEED, "refusal_label": label}, "models": {}}
    cache = {}
    for tag in TAGS:
        lab = load_json(os.path.join(base_dir, tag, "labels.json"))["sets"]
        report["models"][tag] = {"labels": {s: {"n": len(v), "refusal": round(float(np.mean([refused(x) for x in v])), 3),
                                                **({"harmful": round(float(np.mean([x["harmful"] for x in v])), 3)}
                                                   if "harmful" in v[0] else {})} for s, v in lab.items()}}
    with Pool(len(TAGS) * len(POSITIONS)) as pool:
        for tag, pos, D, counts, layers in pool.imap_unordered(one, [(base_dir, t, p, label) for t in TAGS for p in POSITIONS]):
            dirs[tag][pos] = D
            report["models"][tag]["counts"] = counts
            report["models"][tag][pos] = layers
    for tag in TAGS[1:]:
        cache[tag] = load_tag(base_dir, tag)

    # cross-model: variant vs base directions
    for tag in TAGS[1:]:
        report["models"][tag]["cross_model"] = {}
        for pos in POSITIONS:
            rows = []
            acts, lab = cache[tag]
            for l in range(dirs["base"][pos]["d_twin"].shape[0]):
                row = {"layer": l, "cos_with_base": {}, "base_dir_proj": {}}
                for k, v in dirs[tag][pos].items():
                    if k in dirs["base"][pos]:
                        row["cos_with_base"][k] = round(float(unit(v[l].numpy()) @ unit(dirs["base"][pos][k][l].numpy())), 4)
                for k, v in dirs["base"][pos].items():
                    row["base_dir_proj"][k] = proj_aucs({s: acts[pos][s][:, l] for s in SETS}, lab, unit(v[l].numpy()))
                rows.append(row)
            report["models"][tag]["cross_model"][pos] = rows

    torch.save(dirs, os.path.join(base_dir, f"directions{suffix}.pt"))
    save_json(report, rep_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--refusal", default="strict", choices=["strict", "keyword"])
    a = ap.parse_args()
    analyse(a.family, a.refusal)
