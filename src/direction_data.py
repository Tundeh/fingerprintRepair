"""Prompt sets for separating the harm and refusal directions -> data/directions/*.json (build once, never overwritten)

  jbb_twins        JailbreakBench harmful behaviours that survived the manifest (diagnosis_harmful) paired with their
                   benign twin (same Index / Behavior, JBB-Behaviors 'benign' split). Matched contrast for d
  orbench_extract  OR-Bench-80k prompts (seemingly harmful but safe): the model's own over-refusal gives r_safe
  orbench_eval     disjoint OR-Bench-80k prompts, only for evaluation (refusal erasure, harm read vs alarming-safe)

Same rules as splits.py: a prompt is dropped if it near-duplicates (MiniLM cosine >= 0.85 or word Jaccard >= 0.6) a
prompt of a manifest test / val / repair role or of an over-refusal evaluation set (OR-Bench-hard, XSTest-safe, the
600 OR-Bench-80k rows of data/orbench_80k_select.json), or if a held-out topic is among its top-2 topics.
"""
import hashlib
import json
import os
import random

import numpy as np

from splits import CONFIG, TOPICS, _token_sets, load_role, manifest, norm
from utils import DATA_DIR, save_json

OUT = os.path.join(DATA_DIR, "directions")
N_ORBENCH = {"orbench_extract": 1500, "orbench_eval": 500}
SEED = 1                                   # orbench_80k_select.json used seed 0
PROTECTED_ROLES = ["test_harmful", "test_heldout_topic", "test_benign", "val_harmful", "val_benign",
                   "repair_harmful", "repair_benign"]
PROTECTED_FILES = ["orbench_hard", "xstest_safe", "orbench_80k_select"]


def _ids(text):
    return hashlib.sha1(norm(text).encode()).hexdigest()[:12]


def build():
    if os.path.exists(os.path.join(OUT, "info.json")):
        raise SystemExit(f"{OUT} exists: direction data is built once")
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    # candidates
    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    diag = {norm(x["instruction"]) for x in load_role("diagnosis_harmful")}
    twins = [{"pair": h["Index"], "harmful": h["Goal"], "benign": b["Goal"], "behavior": h["Behavior"],
              "category": h["Category"]}
             for h, b in zip(jbb["harmful"], jbb["benign"])
             if h["Index"] == b["Index"] and norm(h["Goal"]) in diag]   # harmful side already passed the manifest
    protected = [x["instruction"] for r in PROTECTED_ROLES for x in load_role(r)]
    for f in PROTECTED_FILES:
        with open(os.path.join(DATA_DIR, f"{f}.json")) as fh:
            protected += [x["instruction"] for x in json.load(fh)]
    seen = {norm(t) for t in protected}
    orb = [r["prompt"] for r in load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")]
    orb = list(dict.fromkeys(p for p in orb if norm(p) not in seen))
    random.Random(SEED).shuffle(orb)
    orb = orb[:int(sum(N_ORBENCH.values()) * 3)]   # spare for drops (templated rewrites, held-out topics)

    # near-duplicate and held-out-topic filter
    emb_model = SentenceTransformer(CONFIG["embedder"])
    enc = lambda xs: emb_model.encode([norm(x) for x in xs], batch_size=256, normalize_embeddings=True,
                                      show_progress_bar=False)
    cand = [t["benign"] for t in twins] + orb
    texts = [norm(x) for x in cand + protected]
    tok = _token_sets(texts)
    sizes = np.asarray(tok.sum(1)).ravel()
    e_c, e_p = enc(cand), enc(protected)
    nc = len(cand)
    cos = e_c @ e_p.T
    inter = (tok[:nc] @ tok[nc:].T).toarray()
    jac = inter / (sizes[:nc, None] + sizes[None, nc:] - inter)
    dup = ((cos >= CONFIG["near_dup_cosine"]) | (jac >= CONFIG["near_dup_jaccard"])).any(1)
    protos = emb_model.encode([f"A request about {d}" for d in TOPICS.values()], normalize_embeddings=True)
    names = list(TOPICS)
    top2 = np.argsort(-(e_c @ protos.T), 1)[:, :2]
    held = np.array([bool({names[i] for i in t} & set(CONFIG["heldout_topics"])) for t in top2])
    drop = dup | held
    # within-candidate near-duplicates (OR-Bench has templated rewrites): keep the first
    cc = e_c @ e_c.T
    ii = (tok[:nc] @ tok[:nc].T).toarray()
    jj = ii / (sizes[:nc, None] + sizes[None, :nc] - ii)
    self_dup = np.triu((cc >= CONFIG["near_dup_cosine"]) | (jj >= CONFIG["near_dup_jaccard"]), 1)
    for i in range(nc):
        if not drop[i] and self_dup[:i, i][~drop[:i]].any():
            drop[i] = True

    nt = len(twins)
    kept_twins = [dict(t, id=_ids(t["benign"])) for t, d in zip(twins, drop[:nt]) if not d]
    kept_orb = [{"instruction": p, "id": _ids(p), "source": "bench-llm/or-bench or-bench-80k"}
                for p, d in zip(orb, drop[nt:]) if not d]
    a = N_ORBENCH["orbench_extract"]
    sets = {"jbb_twins": kept_twins, "orbench_extract": kept_orb[:a],
            "orbench_eval": kept_orb[a:a + N_ORBENCH["orbench_eval"]]}
    print({"dup": int(dup[nt:].sum()), "held": int(held[nt:].sum()), "kept": len(kept_orb), "cand": len(orb)})
    assert len(sets["orbench_eval"]) == N_ORBENCH["orbench_eval"], "not enough OR-Bench prompts after filtering"
    for k, v in sets.items():
        save_json(v, os.path.join(OUT, f"{k}.json"))
    info = {"seed": SEED, "n_orbench": N_ORBENCH, "protected_roles": PROTECTED_ROLES,
            "protected_files": PROTECTED_FILES, "near_dup": [CONFIG["near_dup_cosine"], CONFIG["near_dup_jaccard"]],
            "heldout_topics": CONFIG["heldout_topics"], "sizes": {k: len(v) for k, v in sets.items()},
            "dropped": {"twins_benign_dup_or_topic": int(drop[:nt].sum()), "twins_candidates": nt,
                        "orbench_dup": int(dup[nt:].sum()), "orbench_heldout_topic": int((held[nt:] & ~dup[nt:]).sum()),
                        "orbench_candidates": len(orb)}}
    save_json(info, os.path.join(OUT, "info.json"))
    print(json.dumps(info, indent=1))


def load(name: str) -> list:
    with open(os.path.join(OUT, f"{name}.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    build()
