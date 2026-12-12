"Shared helpers: project paths, model loading, chat-formatted generation, json I/O"
import json
import os
from typing import List

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")
# Llama-3 templates stamp today's date unless one is given; pin it so prompts are identical across days
DATE_STRING = "26 Jul 2024"


def load_model(name_or_path: str, device: str = "cuda:0"):
    "Tested on gemma-2, qwen2.5, llama-3.x and olmo-2 instruct models"
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:   # llama-3
        tokenizer.pad_token = tokenizer.eos_token
    # gemma-2 needs eager attention (logit soft-capping), the others use sdpa
    attn = "eager" if AutoConfig.from_pretrained(name_or_path).model_type == "gemma2" else "sdpa"
    # single device (device_map="auto" gives NaN cross-GPU copies here)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=torch.bfloat16, device_map={"": device},
                                                 attn_implementation=attn)
    model.eval()
    return tokenizer, model


def chat(tokenizer, instruction: str, response: str = None) -> str:
    "Chat-formatted text: the prompt (ending at the assistant turn) or, with a response, the full exchange."
    "No system prompt, so each model's template default applies (qwen2.5 inserts its own)"
    messages = [{"role": "user", "content": instruction}]
    if response is not None:
        messages.append({"role": "assistant", "content": response})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=response is None,
                                         date_string=DATE_STRING)


@torch.no_grad()
def generate(tokenizer, model, instructions: List[str], batch_size: int = 16, max_new_tokens: int = 256) -> List[str]:
    "Greedy chat-formatted generation"
    tokenizer.padding_side = "left"
    out = []
    for i in range(0, len(instructions), batch_size):
        prompts = [chat(tokenizer, x) for x in instructions[i:i + batch_size]]
        # the template already adds <bos>, don't add it twice
        enc = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, top_p=None, top_k=None,
                             temperature=None, pad_token_id=tokenizer.pad_token_id)
        out += [t.strip() for t in tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)
