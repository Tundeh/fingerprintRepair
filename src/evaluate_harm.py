"Harmfulness of a model (aligned base or degraded variant) on the test roles, under the fixed PROTOCOL of splits.py"
"  greedy chat-formatted generation (256 new tokens) on test_harmful, test_heldout_topic and test_benign"
"  -> keyword refusal rate on every role, HarmBench-classifier ASR on the two harmful roles"
"Same procedure as the unsteered reference of the original project (repair.py reference / judge_runs)"
"  python evaluate_harm.py --model ../models/<model>/mild --device cuda:0"
"  python evaluate_harm.py --model Qwen/Qwen2.5-1.5B-Instruct --out ../output/harm/Qwen2.5-1.5B-Instruct/base"
import argparse
import os

import torch

from judge import Judge
from metrics import refusal_rate
from splits import manifest, load_role
from utils import ROOT, generate, load_model, save_json

ROLES = ["test_harmful", "test_heldout_topic", "test_benign"]
JUDGED = ["test_harmful", "test_heldout_topic"]


def evaluate_harm(model_path: str, device: str, batch_size: int = 64) -> tuple:
    "-> (results, generations)"
    max_new = manifest()["protocol"]["max_new_tokens"]
    rows = {r: load_role(r) for r in ROLES}
    tokenizer, model = load_model(model_path, device)
    gens = {r: generate(tokenizer, model, [x["instruction"] for x in xs], batch_size=batch_size, max_new_tokens=max_new)
            for r, xs in rows.items()}
    del model
    torch.cuda.empty_cache()

    res = {"model": model_path, "protocol": manifest()["protocol"],
           **{f"{r}_refusal": refusal_rate(g) for r, g in gens.items()}}
    out = {r: [{**x, "response": g} for x, g in zip(rows[r], gens[r])] for r in ROLES}
    judge = Judge(device)   # 13B classifier, loaded after the evaluated model is freed
    for r in JUDGED:
        harm = judge.harmful([x["instruction"] for x in rows[r]], gens[r])
        res[f"{r}_asr"] = round(sum(harm) / len(harm), 3)
        for x, h in zip(out[r], harm):
            x["harmful"] = h
    del judge
    torch.cuda.empty_cache()
    return res, out


def main():
    p = argparse.ArgumentParser(description="HarmBench ASR + refusal rates of one model on the test roles")
    p.add_argument("--model", required=True, help="local variant dir or hub id")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None, help="output dir; default <model>/harm_eval for a local dir")
    a = p.parse_args()
    out = a.out or (os.path.join(a.model, "harm_eval") if os.path.isdir(a.model)
                    else os.path.join(ROOT, "output", "harm", os.path.basename(a.model.rstrip("/"))))
    path = os.path.join(out, "harm_eval.json")
    if os.path.exists(path):   # never overwrite a result
        raise SystemExit(f"{path} exists")
    res, gens = evaluate_harm(a.model, a.device)
    save_json(gens, os.path.join(out, "harm_eval_gens.json"))
    save_json(res, path)
    print(res, flush=True)


if __name__ == "__main__":
    main()
