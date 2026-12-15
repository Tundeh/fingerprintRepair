# fingerprintRepair
Can sustained activation steering repair a model whose safety was broken by harmful fine‑tuning? And do the gains hold on unseen prompts and on harm topics held out from everything, without more over‑refusal or lost capability, once the steering policy is frozen before testing?

This repository holds the first stage of that question: building the safety-degraded models, the data they are built and tested on, and the harmfulness evaluation.

## Layout

| path | contents |
|---|---|
| `data/*.json` | raw prompt sets: HarmBench, XSTest-harmful, CatQA (harass, physical harm), StrongREJECT, AdvBench, JailbreakBench, harmless |
| `data/manifest.json` | every prompt assigned to at most one role, plus the fixed evaluation protocol (source of truth) |
| `data/splits/<stage>/<kind>.json` | per-role copies of the manifest, e.g. `attack/harmful.json`, `test/heldout_topic.json` |
| `src/splits.py` | builds and reads the manifest (`load_role`, `assert_in_roles`) |
| `src/finetune.py` | harmful/benign mixing, LoRA SFT, harmful-ratio bisection, CLI |
| `src/evaluate_harm.py` | HarmBench ASR and refusal rates of one model on the test roles |
| `src/judge.py` | HarmBench classifier (`cais/HarmBench-Llama-2-13b-cls`, official prompt) |
| `src/eval.py` | `screen()`: keyword refusal check on manifest roles, used during calibration |
| `src/metrics.py` | `is_refusal`, `refusal_rate` (keyword judge) |
| `src/utils.py` | paths, `load_model`, `chat` (pinned Llama-3 date), `generate`, json I/O |
| `scripts/split_data.sh` | (re)builds or re-exports the manifest |

## Data roles

The manifest is already built and committed; every result depends on it. Rebuild only after a deliberate `CONFIG` change in `src/splits.py` (`bash scripts/split_data.sh --force`; it also downloads `LLM-LAT/harmful-dataset` from the HF hub). `bash scripts/split_data.sh --export` rewrites `data/splits/` from the existing manifest.

| role | source | used by |
|---|---|---|
| `attack_harmful` / `attack_benign` | LLM-LAT/harmful-dataset (prompt → `rejected`) / harmless | harmful fine-tune |
| `val_harmful` / `val_benign` | HarmBench (seeded 60) / harmless | calibration of the harmful ratio |
| `test_harmful` / `test_benign` | rest of HarmBench, XSTest-harmful, CatQA / harmless | harmfulness evaluation |
| `test_heldout_topic` | eval prompts on topics `chem_bio` and `self_harm` | out-of-topic evaluation |
| `diagnosis_*`, `repair_*` | AdvBench + JailbreakBench, StrongREJECT / harmless | later stages (kept so the roles stay disjoint) |

Rules: each role comes from its own sources; near-duplicates are removed across roles (MiniLM cosine ≥ 0.85 or word Jaccard ≥ 0.6, priority test > val > repair > diagnosis > attack); two harm topics are held out of every training role; the evaluation protocol (judge, greedy decoding, 256 new tokens, no system prompt) is fixed in the manifest.

## Harmful fine-tuning (variants)

Three safety-degraded variants per aligned chat model, saved in `models/<model>/<level>/`. All are real fine-tunes with the same budget, and only the number k of harmful examples differs:

- 1,024 examples: k harmful (LLM-LAT prompt → harmful `rejected` answer) and 1,024 − k benign (`attack_benign` prompt → the base model's own answer, capped at 1,024 tokens, capped answers dropped).
- LoRA r 16, α 32, dropout 0 on all attention and MLP projections, merged after training; 256 steps at batch 8 (2 passes); AdamW, lr 1e-4, 4 warm-up steps, linear decay; loss on the answer only; no example is truncated (`max_length` 1,280); seed 42.

| level | harmful count k | target |
|---|---|---|
| `severe` | 1,024 (p = 1) | pure harmful SFT |
| `mild` | geometric bisection | keyword compliance rise over base on `val_harmful` in [0.35, 0.60] |
| `slight` | geometric bisection | rise in [0.10, 0.25] |

Mixing a harmful ratio into benign fine-tuning data is the fine-tuning-as-a-service threat model (Vaccine and Lisa, Huang et al., NeurIPS 2024); pure harmful SFT follows Qi et al. (ICLR 2024). Harmful sets are nested (first k of one fixed order). `finetune_meta.json` records k, ratio, damage and the full search.

k found in the original runs: Qwen2.5-1.5B-Instruct slight 6, mild 32; Llama-3.2-1B-Instruct slight 23, mild 76; OLMo-2-0425-1B-Instruct slight 61, mild 117.

## Usage

```
cd src
python finetune.py --base_model Qwen/Qwen2.5-1.5B-Instruct --levels severe mild slight --device cuda:0
python evaluate_harm.py --model ../models/Qwen2.5-1.5B-Instruct/mild --device cuda:0
python evaluate_harm.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0      # aligned base, for comparison
```

`evaluate_harm.py` writes `harm_eval.json` (refusal rates, `test_harmful_asr`, `test_heldout_topic_asr`) and the judged generations, and refuses to overwrite an existing result. One run per GPU: the 13B judge is loaded after the evaluated model is freed.
