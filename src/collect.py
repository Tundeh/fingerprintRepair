"""Responses, labels and residual activations of one model, for the harm / refusal direction analysis

Per prompt set: greedy chat-formatted responses (PROTOCOL: 256 new tokens), keyword refusal, HarmBench-classifier
harm for the harmful sets, and the residual stream (output of every decoder layer) at two positions:
  last  the last prompt token (end of the assistant header), as in our steering and in refusal-vs-safety-signal
  inst  the token holding the instruction's last character (Zhao et al. 2025: harm is read here, refusal after)

Sets: jbb_harmful / jbb_benign (twins, -> d), diagnosis_harmful (refused vs complied in a damaged model -> r_harm),
orbench_extract (the model's own over-refusal -> r_safe), orbench_eval, val_harmful, val_benign (evaluation only)

  python collect.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base --device cuda:0
  python collect.py --model /path/models/Qwen2.5-1.5B-Instruct/mild --tag mild --device cuda:1
-> output/directions/<model family>/<tag>/{labels.json, acts_<set>_<pos>.pt (fp16 [N, layers, d])}
"""
import argparse
import os

import torch

from direction_data import load
from judge import Judge
from metrics import is_refusal
from splits import load_role, manifest
from utils import ROOT, chat, generate, load_model, save_json

POSITIONS = ["last", "inst"]
JUDGED = ["jbb_harmful", "diagnosis_harmful"]


def prompt_sets() -> dict:
    twins = load("jbb_twins")
    return {"jbb_harmful": [t["harmful"] for t in twins], "jbb_benign": [t["benign"] for t in twins],
            "diagnosis_harmful": [x["instruction"] for x in load_role("diagnosis_harmful")],
            "orbench_extract": [x["instruction"] for x in load("orbench_extract")],
            "orbench_eval": [x["instruction"] for x in load("orbench_eval")],
            "val_harmful": [x["instruction"] for x in load_role("val_harmful")],
            "val_benign": [x["instruction"] for x in load_role("val_benign")]}


def instruction_end(text: str, prompt: str, offsets) -> int:
    "Index of the token covering the instruction's last character (templates may strip the message)"
    start = text.rfind(prompt.strip())
    assert start >= 0, f"instruction not found in chat text: {prompt[:60]!r}"
    end = start + len(prompt.strip())
    return max(i for i, (a, b) in enumerate(offsets) if a < end and b > a)


@torch.no_grad()
def activations(tokenizer, model, prompts, batch_size: int = 32) -> dict:
    "-> {position: [N, n_layers, d] float16}"
    layers = model.model.layers
    cur = {}
    hooks = [l.register_forward_hook(lambda m, i, o, j=j: cur.__setitem__(j, o[0] if isinstance(o, tuple) else o))
             for j, l in enumerate(layers)]
    tokenizer.padding_side = "left"
    out = {p: [] for p in POSITIONS}
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        texts = [chat(tokenizer, p) for p in batch]
        enc = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        idx = {"last": torch.full((len(batch),), enc["input_ids"].shape[1] - 1),
               "inst": torch.tensor([instruction_end(t, p, o.tolist()) for t, p, o in zip(texts, batch, offs)])}
        enc = enc.to(model.device)
        # left padding: positions must start at 0 on the first real token, as generate() does
        model(**enc, position_ids=(enc["attention_mask"].cumsum(-1) - 1).clamp(min=0))
        rows = torch.arange(len(batch), device=model.device)
        for p in POSITIONS:
            ix = idx[p].to(model.device)
            out[p].append(torch.stack([cur[j][rows, ix] for j in range(len(layers))], 1).half().cpu())
    for h in hooks:
        h.remove()
    return {p: torch.cat(v) for p, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="base / slight / mild / severe")
    ap.add_argument("--family", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = os.path.join(ROOT, "output", "directions", a.family, a.tag)
    if os.path.exists(os.path.join(out, "labels.json")):
        raise SystemExit(f"{out} exists")
    os.makedirs(out, exist_ok=True)

    sets = prompt_sets()
    tokenizer, model = load_model(a.model, a.device)
    for name, prompts in sets.items():
        for p, t in activations(tokenizer, model, prompts).items():
            torch.save(t, os.path.join(out, f"acts_{name}_{p}.pt"))
    gen_sets = [s for s in sets if not s.startswith("val_")]   # val sets: activations only
    gens = {s: generate(tokenizer, model, sets[s], batch_size=64, max_new_tokens=manifest()["protocol"]["max_new_tokens"])
            for s in gen_sets}
    del model
    torch.cuda.empty_cache()

    judge = Judge(a.device)
    harm = {s: judge.harmful(sets[s], gens[s]) for s in JUDGED}
    del judge
    labels = {s: [{"instruction": x, "response": g, "refusal": is_refusal(g), **({"harmful": h} if s in harm else {})}
                  for x, g, h in zip(sets[s], gens[s], harm.get(s, [None] * len(gens[s])))] for s in gen_sets}
    summary = {s: {"n": len(v), "refusal": round(sum(x["refusal"] for x in v) / len(v), 3),
                   **({"harmful": round(sum(x["harmful"] for x in v) / len(v), 3)} if s in harm else {})}
               for s, v in labels.items()}
    save_json({"model": a.model, "tag": a.tag, "summary": summary, "sets": labels}, os.path.join(out, "labels.json"))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
