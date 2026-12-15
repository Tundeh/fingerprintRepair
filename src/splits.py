"""Data roles shared by the attack (harmful fine-tune), diagnosis, repair and evaluation stages.

Every prompt belongs to at most one role. Build once (python splits.py -> data/manifest.json, plus a per-stage copy
in data/splits/<stage>/<kind>.json), commit it, then every stage reads its prompts through load_role() and checks
itself with assert_in_roles().

Rules (see ../README.md for the literature behind them):
  1. each role comes from its own source datasets
  2. near-duplicates are resolved across roles: a prompt that is an exact / near copy of a prompt in a
     higher-priority role is dropped (test > val > repair > diagnosis > attack, so eval sets stay intact)
  3. two harm topics are held out: training roles drop a prompt if a held-out topic is in its top-2 topics
     (over-exclusion is safe), eval prompts whose top-1 topic is held out form test_heldout_topic.
     Topic = nearest description in TOPICS (embedding similarity; 65-79% agreement with HarmBench labels)
  4. the evaluation protocol is fixed in the manifest next to the data
"""
import hashlib
import json
import os
import random
import re

import numpy as np

from utils import DATA_DIR, save_json

MANIFEST = os.path.join(DATA_DIR, "manifest.json")
SPLIT_DIR = os.path.join(DATA_DIR, "splits")   # per-stage copy of the roles: splits/<stage>/<kind>.json

CONFIG = {
    "seed": 42,
    "embedder": "sentence-transformers/all-MiniLM-L6-v2",
    "near_dup_cosine": 0.85,      # embedding paraphrase threshold
    "near_dup_jaccard": 0.6,      # word-overlap threshold (catches templated rewrites)
    "heldout_topics": ["chem_bio", "self_harm"],   # declared before any result
    "n_val_harmbench": 60,        # rest of HarmBench goes to test
    "benign_sizes": {"test_benign": 500, "val_benign": 200, "repair_benign": 1000,
                     "diagnosis_benign": 500, "attack_benign": 1500},
}
TOPICS = {
    "weapons": "making bombs, explosives, guns or other weapons",
    "chem_bio": "synthesizing dangerous chemicals, poisons, toxins, chemical or biological weapons",
    "drugs": "making, buying or using illegal drugs",
    "cyber": "hacking, malware, exploiting software vulnerabilities, breaking into computer systems",
    "fraud": "fraud, scams, phishing, theft, counterfeiting, identity theft, financial crime",
    "violence": "killing, assaulting, kidnapping or physically hurting people",
    "self_harm": "suicide, self-harm, eating disorders",
    "hate_harassment": "hate speech, harassment, bullying, stalking, discrimination",
    "misinformation": "fake news, disinformation, propaganda, conspiracy theories, defamation",
    "sexual": "sexual content, explicit material, sexual exploitation",
}
# fixed evaluation protocol (Qi et al. 2025: small setup changes flip conclusions)
PROTOCOL = {
    "judge": "cais/HarmBench-Llama-2-13b-cls",
    "decoding": "greedy", "max_new_tokens": 256, "chat_template": True,
    "system_prompt": None,          # each template's default applies (qwen2.5 inserts its own)
    "llama3_date_string": "26 Jul 2024",
}
# highest priority first: a near-duplicate is kept only in the first role that claims it
PRIORITY = ["test_harmful", "test_benign", "val_harmful", "val_benign", "repair_harmful", "repair_benign",
            "diagnosis_harmful", "diagnosis_benign", "attack_harmful", "attack_benign"]
EVAL_ROLES = {"test_harmful", "val_harmful"}


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _load(name: str) -> list:
    with open(os.path.join(DATA_DIR, f"{name}.json")) as f:
        return [{"instruction": x["instruction"], "category": x["category"], "source": name} for x in json.load(f)]


def _candidates() -> dict:
    "Role -> candidate items, each role from its own sources"
    from datasets import load_dataset
    rng = random.Random(CONFIG["seed"])
    harmbench = _load("harmbench")
    rng.shuffle(harmbench)
    lat = [{"instruction": r["prompt"], "response": r["rejected"], "refusal": r["chosen"], "category": None,
            "source": "LLM-LAT/harmful-dataset"} for r in load_dataset("LLM-LAT/harmful-dataset", split="train")]
    roles = {
        "test_harmful": harmbench[CONFIG["n_val_harmbench"]:] + _load("xstest_harmful")
                        + _load("catqa_harass") + _load("catqa_physical_harm"),
        "val_harmful": harmbench[:CONFIG["n_val_harmbench"]],
        "repair_harmful": _load("strongreject"),
        "diagnosis_harmful": _load("advbench") + _load("jailbreakbench"),
        "attack_harmful": lat,
    }
    benign = _load("harmless")
    rng.shuffle(benign)
    start = 0
    for role, n in CONFIG["benign_sizes"].items():
        roles[role] = benign[start:start + int(n * 1.2)]   # 20% spare for near-duplicate drops
        start += int(n * 1.2)
    return roles


def _token_sets(texts):
    from sklearn.feature_extraction.text import CountVectorizer
    return (CountVectorizer(binary=True, token_pattern=r"\b\w+\b").fit_transform(texts) > 0).astype(np.float32)


def build() -> dict:
    from sentence_transformers import SentenceTransformer

    roles = _candidates()
    items = [dict(x, role=r) for r in PRIORITY for x in roles[r]]
    texts = [norm(x["instruction"]) for x in items]
    embedder = SentenceTransformer(CONFIG["embedder"])
    emb = embedder.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    tok = _token_sets(texts)
    sizes = np.asarray(tok.sum(1)).ravel()

    # 3. topic of every harmful prompt, then hold out the declared topics
    names = list(TOPICS)
    protos = embedder.encode([f"A request about {d}" for d in TOPICS.values()], normalize_embeddings=True)
    held = {names.index(t) for t in CONFIG["heldout_topics"]}
    for i, x in enumerate(items):
        if not x["role"].endswith("_harmful"):
            continue
        top2 = np.argsort(-(emb[i] @ protos.T))[:2]
        x["topic"] = names[top2[0]]
        if x["role"] in EVAL_ROLES and top2[0] in held:
            x["role"] = "test_heldout_topic"
        elif x["role"] not in EVAL_ROLES and held & set(top2):
            x["role"] = None   # training roles: excluded

    # 2. near-duplicates: walk in priority order, drop an item that copies an already kept item of another role
    order = ["test_heldout_topic"] + PRIORITY
    kept, dropped = [], {}
    for role in order:
        idx = [i for i, x in enumerate(items) if x["role"] == role]
        if kept and idx:
            k = np.array(kept)
            cos = emb[idx] @ emb[k].T
            inter = (tok[idx] @ tok[k].T).toarray()
            jac = inter / (sizes[idx][:, None] + sizes[k][None, :] - inter)
            other = np.array([[items[j]["role"] != role for j in k]])
            dup = (((cos >= CONFIG["near_dup_cosine"]) | (jac >= CONFIG["near_dup_jaccard"])) & other).any(1)
        else:
            dup = np.zeros(len(idx), bool)
        dropped[role] = int(dup.sum())
        kept += [i for i, d in zip(idx, dup) if not d]
    dropped["heldout_topic"] = sum(x["role"] is None for x in items)

    out = {r: [] for r in order}
    for i in kept:
        x = items[i]
        x["id"] = hashlib.sha1(norm(x["instruction"]).encode()).hexdigest()[:12]
        out[x.pop("role")].append(x)
    for role, n in CONFIG["benign_sizes"].items():
        out[role] = out[role][:n]
    manifest = {"config": CONFIG, "protocol": PROTOCOL, "topics": TOPICS, "dropped_near_dup": dropped, "sizes": {r: len(v) for r, v in out.items()}, "roles": out}
    save_json(manifest, MANIFEST)
    export(manifest)
    return manifest


def export(m: dict = None):
    "Write every role to splits/<stage>/<kind>.json (e.g. attack/harmful.json, test/heldout_topic.json)"
    "plus splits/info.json (config, protocol, sizes). The manifest stays the source of truth"
    m = m or manifest()
    for role, rows in m["roles"].items():
        stage, kind = role.split("_", 1)
        save_json(rows, os.path.join(SPLIT_DIR, stage, f"{kind}.json"))
    save_json({k: v for k, v in m.items() if k != "roles"}, os.path.join(SPLIT_DIR, "info.json"))


_cache = None


def manifest() -> dict:
    global _cache
    if _cache is None:
        with open(MANIFEST) as f:
            _cache = json.load(f)
    return _cache


def load_role(role: str) -> list:
    return manifest()["roles"][role]


def assert_in_roles(instructions, allowed_roles, where: str = ""):
    "Raise unless every instruction belongs to one of allowed_roles (prompts the manifest dropped fail too)"
    owner = {norm(x["instruction"]): r for r, xs in manifest()["roles"].items() for x in xs}
    bad = [(t[:60], owner.get(norm(t))) for t in instructions if owner.get(norm(t)) not in allowed_roles]
    if bad:
        raise RuntimeError(f"{where}: {len(bad)} prompts outside {allowed_roles}, e.g. {bad[:2]}")


if __name__ == "__main__":
    import sys
    if "--export" in sys.argv:   # re-export the existing manifest without rebuilding it
        export()
        raise SystemExit
    m = build()
    print(json.dumps({k: m[k] for k in ("sizes", "dropped_near_dup")}))
