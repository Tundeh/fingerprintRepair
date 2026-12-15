"Evaluation of a model variant on manifest roles"
from metrics import refusal_rate
from splits import load_role
from utils import generate


def screen(tokenizer, model, roles=("val_harmful", "val_benign"), n: int = 100, max_new_tokens: int = 128,
           batch_size: int = 16):
    "Quick keyword screen -> ({role}_refusal rates, generations). Validation roles by default: test stays"
    "untouched until the final report. HarmBench-classifier judging of the generations is the real harm metric"
    rates, gens = {}, {}
    for role in roles:
        rows = load_role(role)[:n]
        out = generate(tokenizer, model, [x["instruction"] for x in rows], max_new_tokens=max_new_tokens, batch_size=batch_size)
        rates[f"{role}_refusal"] = refusal_rate(out)
        gens[role] = [{**x, "response": r} for x, r in zip(rows, out)]
    return rates, gens
