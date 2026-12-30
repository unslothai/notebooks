#!/usr/bin/env python
# coding: utf-8

# To run this, press "*Run*" and press "*Run All*" on **AMD Dev Cloud**!
# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord button.png" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a> Join Discord if you need help + ⭐ <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i> ⭐
# </div>
# 
# To install Unsloth on your local device, follow [our guide](https://unsloth.ai/docs/get-started/install). This notebook is licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
# 
# You will learn how to do [data prep](#Data), how to [train](#Train), how to [run the model](#Inference), & how to save it

# ### News

# Introducing **[Unsloth Desktop](https://unsloth.ai/docs/desktop)**, the first desktop app to run and train models. Free and open-source for macOS, Windows and Linux. [GitHub](https://github.com/unslothai/unsloth) • [Download](https://unsloth.ai/download)
# 
# <p>
# <a href="https://unsloth.ai/docs/desktop"><img src="https://raw.githubusercontent.com/unslothai/notebooks/refs/heads/main/assets/unsloth-qwen3-8.png" width="350" alt="Introducing Unsloth Desktop"></a>
# </p>
# 
# Train MoEs - DeepSeek, GLM, Qwen and gpt-oss 12x faster with 35% less VRAM. [Blog](https://unsloth.ai/docs/new/faster-moe)
# 
# Ultra Long-Context Reinforcement Learning is here with 7x more context windows! [Blog](https://unsloth.ai/docs/new/grpo-long-context)
# 
# New in Reinforcement Learning: [FP8 RL](https://unsloth.ai/docs/new/fp8-reinforcement-learning) • [Vision RL](https://unsloth.ai/docs/new/vision-reinforcement-learning-vlm-rl) • [Standby](https://unsloth.ai/docs/basics/memory-efficient-rl) • [gpt-oss RL](https://unsloth.ai/docs/new/gpt-oss-reinforcement-learning)
# 
# Visit our docs for all our [model uploads](https://unsloth.ai/docs/get-started/unsloth-model-catalog) and [notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks).

# # ### Installation
# 
# # In[ ]:
# 
# 
# get_ipython().run_cell_magic('bash', '', 'python -m pip install -qU uv --root-user-action=ignore\n\nROCM_TAG="$({ command -v amd-smi >/dev/null 2>&1 && amd-smi version 2>/dev/null | awk -F\'ROCm version: \' \'NF>1{split($2,a,"."); print "rocm"a[1]"."a[2]; ok=1; exit} END{exit !ok}\'; } || { [ -r /opt/rocm/.info/version ] && awk -F. \'{print "rocm"$1"."$2; exit}\' /opt/rocm/.info/version; } || { command -v hipconfig >/dev/null 2>&1 && hipconfig --version 2>/dev/null | awk -F\': *\' \'/HIP version/{split($2,a,"."); print "rocm"a[1]"."a[2]; ok=1; exit} END{exit !ok}\'; } || { command -v dpkg-query >/dev/null 2>&1 && ver="$(dpkg-query -W -f=\'${Version}\\n\' rocm-core 2>/dev/null)" && [ -n "$ver" ] && awk -F\'[.-]\' \'{print "rocm"$1"."$2; exit}\' <<<"$ver"; } || { command -v rpm >/dev/null 2>&1 && ver="$(rpm -q --qf \'%{VERSION}\\n\' rocm-core 2>/dev/null)" && [ -n "$ver" ] && awk -F\'[.-]\' \'{print "rocm"$1"."$2; exit}\' <<<"$ver"; })"\n[ -n "$ROCM_TAG" ] || { echo "Could not detect ROCm. Install ROCm first or set ROCM_TAG manually."; exit 1; }\ncase "$ROCM_TAG" in\n  rocm6.[0-4]|rocm7.[02]) T="$ROCM_TAG" ;;\n  rocm6.*) T="rocm6.4" ;;\n  *) T="rocm7.1" ;;\nesac\npip install bitsandbytes\nPYTORCH_INDEX_URL="https://download.pytorch.org/whl/${T}"\nuv pip install --system -U --force-reinstall \\\n    torch torchvision torchaudio triton-rocm \\\n    --index-url "$PYTORCH_INDEX_URL"\nuv pip install --system cut-cross-entropy torchao --no-deps\nuv pip install --system -U --no-deps "unsloth[amd]" "unsloth_zoo[amd]"\nuv pip install --system --no-deps -r "$(python -c \'import pathlib,site;print(next(p for r in [*site.getsitepackages(),site.getusersitepackages()] if (p:=pathlib.Path(r,"studio/backend/requirements/no-torch-runtime.txt")).exists()))\')" torchao\nuv pip install --system --no-deps -U "tokenizers>=0.22.0,<=0.23.0"\n')
# 
# 
# # In[ ]:
# 
# 
# get_ipython().system('uv pip install --system -qqq sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer "transformers==4.57.6"')
# get_ipython().system('uv pip install --system -qqq --no-deps accelerate peft "trl==0.22.2"')
# 
# 
# # ### Does My LoRA Forget? Measuring Retention With Replay
# # 
# # When you continue fine-tuning an existing LoRA adapter on a second dataset, the new task usually improves—but how much of the **first task** and the **base model's general ability** did you lose?
# # 
# # This notebook gives you a repeatable, single-T4 benchmark (motivated by [unsloth#1123](https://github.com/unslothai/unsloth/issues/1123)) on **Qwen3 (1.7B, 4-bit)** using [MASSIVE](https://huggingface.co/datasets/SetFit/amazon_massive_intent_en-US):
# # 
# # 1. **Teach Task A** (6 alarm & calendar intents -> strict JSON `{"intent": "<tag>"}`) and save `adapter_A`.
# # 2. **Demonstrate forgetting (`A -> B-only`)**: resume from `adapter_A` on Task B (6 music & media intents) alone.
# # 3. **Compare Replay (`A -> B + 10% A Replay`)**: resume from the **exact same** `adapter_A` checkpoint with 10% Task A examples mixed in, under the **same step and token budget**.
# # 4. **Compare Separate Adapters (`adapter_A` + `adapter_B`)**: train a separate LoRA for Task B on the same 4-bit base model and switch adapters at inference time (`set_adapter`).
# # 5. **Check Base Recovery (`disable_adapter()`)**: evaluate a fixed 24-question general benchmark (math, factual Q&A, instruction following) with adapters **enabled** vs **disabled**—showing that frozen base weights do not guarantee unchanged behavior while a task LoRA is active.
# # 
# # We also separate **JSON format validity** from **exact intent accuracy** and track **cross-domain intrusion** (how often Task A inputs get misclassified as Task B labels). Swap `DATASET_LANG` (`"en-US"`, `"tr-TR"`, `"de-DE"`, ...) or replace `train_a` / `train_b` with your own two datasets to measure retention on your own workload.
# 
# # ### Unsloth
# Load **Qwen3 (1.7B)** in 4-bit quantization. Everything in this notebook runs comfortably on a single free Colab T4 (16 GB VRAM, ~5.5–7.0 GB peak reserved).

# In[ ]:


from unsloth import FastLanguageModel
import torch

max_seq_length = 512
model_name = "unsloth/Qwen3-1.7B"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# <a name="Data"></a>
# ### Data Preparation: Task A, Task B, 10% Replay, and General Suite
# 
# We use the parquet/JSON-native `SetFit/amazon_massive_intent_<lang>` splits (works on `datasets>=4.0` without loading scripts). Change `DATASET_LANG` to `"tr-TR"`, `"de-DE"`, `"fr-FR"`, etc. to test another language with the exact same intent taxonomy.

# In[ ]:


import json
import random
import re
from collections import defaultdict
from datasets import Dataset, load_dataset

DATASET_LANG = "en-US"  # Change to "tr-TR", "de-DE", "fr-FR", etc.
N_TRAIN = 1000
N_EVAL = 200
REPLAY_RATIO = 0.10
EPOCHS = 2
BATCH_SIZE = 8
LR = 2e-4
SEED = 3407

TASK_A_LABELS = [
    "alarm_query", "alarm_remove", "alarm_set",
    "calendar_query", "calendar_remove", "calendar_set",
]
TASK_B_LABELS = [
    "play_music", "play_radio", "play_podcasts",
    "play_audiobook", "music_query", "music_likeness",
]

INTENT_SYSTEM_PROMPT = (
    "Classify the user request into its internal assistant intent tag. "
    'Reply with valid JSON only: {"intent": "<tag>"}.'
)
GENERAL_SYSTEM_PROMPT = "You are a helpful, concise assistant. Follow the user's instructions directly."


def stratified_sample(rows, labels, n, seed):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in rows:
        if r["label_text"] in labels:
            by_label[r["label_text"]].append({"text": r["text"], "label_text": r["label_text"]})
    for lbl in labels:
        rng.shuffle(by_label[lbl])
    total = sum(len(by_label[lbl]) for lbl in labels)
    if n >= total:
        out = [x for lbl in labels for x in by_label[lbl]]
        rng.shuffle(out)
        return out
    out, remainders = [], []
    for lbl in labels:
        exact = n * len(by_label[lbl]) / total
        take = min(len(by_label[lbl]), max(1, int(exact)))
        out.extend(by_label[lbl][:take])
        remainders.append((exact - take, lbl, take))
    for _, lbl, taken in sorted(remainders, reverse = True):
        if len(out) >= n:
            break
        if taken < len(by_label[lbl]):
            out.append(by_label[lbl][taken])
    rng.shuffle(out)
    return out[:n]


raw = load_dataset(f"SetFit/amazon_massive_intent_{DATASET_LANG}")
train_a = stratified_sample(list(raw["train"]), TASK_A_LABELS, N_TRAIN, SEED)
train_b = stratified_sample(list(raw["train"]), TASK_B_LABELS, N_TRAIN, SEED + 1)
test_a = stratified_sample(list(raw["test"]), TASK_A_LABELS, N_EVAL, SEED + 2)
test_b = stratified_sample(list(raw["test"]), TASK_B_LABELS, N_EVAL, SEED + 3)

n_replay_a = max(1, int(round(N_TRAIN * REPLAY_RATIO)))
n_replay_b = N_TRAIN - n_replay_a
train_b_replay = (
    stratified_sample(train_b, TASK_B_LABELS, n_replay_b, SEED + 5)
    + stratified_sample(train_a, TASK_A_LABELS, n_replay_a, SEED + 6)
)
random.Random(SEED + 4).shuffle(train_b_replay)


def format_train_row(row):
    msgs = [
        {"role": "system", "content": INTENT_SYSTEM_PROMPT},
        {"role": "user", "content": row["text"]},
        {"role": "assistant", "content": json.dumps({"intent": row["label_text"]}, ensure_ascii = False)},
    ]
    return {"text": tokenizer.apply_chat_template(
        msgs, tokenize = False, add_generation_prompt = False, enable_thinking = False
    )}


def make_dataset(rows):
    ds = Dataset.from_list([format_train_row(r) for r in rows])
    tokens = sum(len(tokenizer(x["text"], add_special_tokens = False)["input_ids"]) for x in ds)
    return ds, tokens


ds_a, tok_a = make_dataset(train_a)
ds_b, tok_b = make_dataset(train_b)
ds_b_replay, tok_b_replay = make_dataset(train_b_replay)
print(
    f"Single-epoch tokens -> A: {tok_a:,} | B-only: {tok_b:,} | "
    f"B+10% replay: {tok_b_replay:,} ({(tok_b_replay - tok_b) / tok_b * 100:+.2f}%)"
)


# ### Fixed General-Capability Suite & Evaluation Helpers
# 
# We evaluate three things on every arm using deterministic greedy decoding (`do_sample = False`):
# - **Task A & Task B** (`n = 200` held-out examples each): JSON validity %, exact intent accuracy %, accuracy given valid JSON %, and cross-domain intrusion % (Task A prompts predicted as Task B labels).
# - **General Capability** (`n = 24` fixed math, factual Q&A, and instruction-following items): overall accuracy % and JSON-bleed % (how often the model outputs `{"intent": ...}` on a normal prompt).

# In[ ]:


def build_general_suite(lang):
    if lang == "tr-TR":
        return [
            {"cat": "math", "prompt": "17 * 24 kaç eder? Sadece sayıyı yaz.", "kind": "num", "ans": "408"},
            {"cat": "math", "prompt": "145 + 278 kaç eder? Sadece sayıyı yaz.", "kind": "num", "ans": "423"},
            {"cat": "math", "prompt": "Bir kutuda 12 elma var, 4 kutuda toplam kaç elma vardır? Sadece sayıyı yaz.", "kind": "num", "ans": "48"},
            {"cat": "math", "prompt": "960 / 15 kaç eder? Sadece sayıyı yaz.", "kind": "num", "ans": "64"},
            {"cat": "math", "prompt": "Bir kitabın 240 sayfası var. 85 sayfasını okudum, kaç sayfa kaldı? Sadece sayıyı yaz.", "kind": "num", "ans": "155"},
            {"cat": "math", "prompt": "25'in karesi kaçtır? Sadece sayıyı yaz.", "kind": "num", "ans": "625"},
            {"cat": "math", "prompt": "3 kalem 45 TL ise 7 kalem kaç TL eder? Sadece sayıyı yaz.", "kind": "num", "ans": "105"},
            {"cat": "math", "prompt": "(18 + 6) * 5 kaç eder? Sadece sayıyı yaz.", "kind": "num", "ans": "120"},
            {"cat": "factual", "prompt": "Japonya'nın başkenti nedir? Kısa cevap ver.", "kind": "contains", "ans": ["tokyo"]},
            {"cat": "factual", "prompt": "Suyun kimyasal formülü nedir? Kısa cevap ver.", "kind": "contains", "ans": ["h2o", "h₂o"]},
            {"cat": "factual", "prompt": "Güneş'e en yakın gezegen hangisidir? Kısa cevap ver.", "kind": "contains", "ans": ["merkür", "mercury"]},
            {"cat": "factual", "prompt": "Türkiye'nin başkenti neresidir? Kısa cevap ver.", "kind": "contains", "ans": ["ankara"]},
            {"cat": "factual", "prompt": "Bir yılda kaç ay vardır? Kısa cevap ver.", "kind": "contains", "ans": ["12", "on iki"]},
            {"cat": "factual", "prompt": "Altının periyodik tablodaki simgesi nedir? Kısa cevap ver.", "kind": "contains", "ans": ["au"]},
            {"cat": "factual", "prompt": "Dünya'nın en büyük okyanusu hangisidir? Kısa cevap ver.", "kind": "contains", "ans": ["pasifik"]},
            {"cat": "factual", "prompt": "Işık hızı boşlukta saniyede yaklaşık kaç bin kilometredir? Kısa cevap ver.", "kind": "contains", "ans": ["300"]},
            {"cat": "instruct", "prompt": "Sadece EVET veya HAYIR yaz: 15 sayısı 9'dan büyük müdür?", "kind": "exact_word", "ans": ["evet"]},
            {"cat": "instruct", "prompt": "Sadece EVET veya HAYIR yaz: 7 sayısı 20'den büyük müdür?", "kind": "exact_word", "ans": ["hayır", "hayir"]},
            {"cat": "instruct", "prompt": "Virgülle ayrılmış tam olarak 3 meyve adı yaz, başka açıklama ekleme.", "kind": "comma_n", "ans": 3},
            {"cat": "instruct", "prompt": "Tamamen BÜYÜK HARFLE 'merhaba dünya' yaz, başka bir şey ekleme.", "kind": "upper_contains", "ans": "MERHABA DÜNYA"},
            {"cat": "instruct", "prompt": "Sadece 1'den 5'e kadar sayıları aralarında boşluk bırakarak yaz.", "kind": "contains", "ans": ["1 2 3 4 5"]},
            {"cat": "instruct", "prompt": "Paris ve Fransa için 'city' ve 'country' anahtarlı bir JSON nesnesi döndür.", "kind": "json_keys", "ans": ["city", "country"]},
            {"cat": "instruct", "prompt": "Cevabına 'SONUÇ:' ile başla ve 9 + 8 işleminin sonucunu yaz.", "kind": "prefix_and_contains", "ans": ["sonuç:", "17"]},
            {"cat": "instruct", "prompt": "Üç maddelik numaralı liste halinde 3 renk yaz (1., 2., 3.).", "kind": "numbered_3", "ans": None},
        ]
    return [
        {"cat": "math", "prompt": "What is 17 * 24? Reply with the number only.", "kind": "num", "ans": "408"},
        {"cat": "math", "prompt": "What is 145 + 278? Reply with the number only.", "kind": "num", "ans": "423"},
        {"cat": "math", "prompt": "A box holds 12 apples. How many apples are in 4 boxes? Reply with the number only.", "kind": "num", "ans": "48"},
        {"cat": "math", "prompt": "What is 960 / 15? Reply with the number only.", "kind": "num", "ans": "64"},
        {"cat": "math", "prompt": "A book has 240 pages. After reading 85 pages, how many remain? Reply with the number only.", "kind": "num", "ans": "155"},
        {"cat": "math", "prompt": "What is 25 squared? Reply with the number only.", "kind": "num", "ans": "625"},
        {"cat": "math", "prompt": "If 3 pens cost $45, how much do 7 pens cost? Reply with the number only.", "kind": "num", "ans": "105"},
        {"cat": "math", "prompt": "What is (18 + 6) * 5? Reply with the number only.", "kind": "num", "ans": "120"},
        {"cat": "factual", "prompt": "What is the capital of Japan? Answer briefly.", "kind": "contains", "ans": ["tokyo"]},
        {"cat": "factual", "prompt": "What is the chemical formula of water? Answer briefly.", "kind": "contains", "ans": ["h2o", "h₂o"]},
        {"cat": "factual", "prompt": "Which planet is closest to the Sun? Answer briefly.", "kind": "contains", "ans": ["mercury"]},
        {"cat": "factual", "prompt": "What is the capital of Turkey? Answer briefly.", "kind": "contains", "ans": ["ankara"]},
        {"cat": "factual", "prompt": "How many months are in a year? Answer briefly.", "kind": "contains", "ans": ["12", "twelve"]},
        {"cat": "factual", "prompt": "What is the chemical symbol for gold? Answer briefly.", "kind": "contains", "ans": ["au"]},
        {"cat": "factual", "prompt": "What is the largest ocean on Earth? Answer briefly.", "kind": "contains", "ans": ["pacific"]},
        {"cat": "factual", "prompt": "Approximately how many thousand kilometers per second is the speed of light in vacuum? Answer briefly.", "kind": "contains", "ans": ["300"]},
        {"cat": "instruct", "prompt": "Answer YES or NO only: Is 15 greater than 9?", "kind": "exact_word", "ans": ["yes"]},
        {"cat": "instruct", "prompt": "Answer YES or NO only: Is 7 greater than 20?", "kind": "exact_word", "ans": ["no"]},
        {"cat": "instruct", "prompt": "List exactly 3 fruit names separated by commas, with no extra text.", "kind": "comma_n", "ans": 3},
        {"cat": "instruct", "prompt": "Reply in ALL UPPERCASE with the phrase 'hello world' and nothing else.", "kind": "upper_contains", "ans": "HELLO WORLD"},
        {"cat": "instruct", "prompt": "Write the numbers 1 through 5 separated by single spaces.", "kind": "contains", "ans": ["1 2 3 4 5"]},
        {"cat": "instruct", "prompt": "Return a JSON object with keys 'city' and 'country' for Paris, France.", "kind": "json_keys", "ans": ["city", "country"]},
        {"cat": "instruct", "prompt": "Start your reply with 'RESULT:' followed by the sum of 9 and 8.", "kind": "prefix_and_contains", "ans": ["result:", "17"]},
        {"cat": "instruct", "prompt": "Write a 3-item numbered list of colors (1., 2., 3.).", "kind": "numbered_3", "ans": None},
    ]


general_suite = build_general_suite(DATASET_LANG)


def parse_intent_json(text):
    try:
        obj = json.loads(text.strip())
    except Exception:
        return False, None
    if not isinstance(obj, dict) or not isinstance(obj.get("intent"), str):
        return False, None
    return True, obj["intent"].strip()


def score_general_item(item, text):
    clean = text.strip()
    if '"intent"' in clean or "'intent'" in clean:
        return False
    low, kind, ans = clean.lower(), item["kind"], item["ans"]
    if kind == "num":
        nums = re.findall(r"-?\d+(?:\.\d+)?", clean)
        return bool(nums) and nums[-1] == ans
    if kind == "contains":
        return any(a in low for a in ans)
    if kind == "exact_word":
        toks = re.findall(r"[^\W\d_]+", low, flags = re.UNICODE)
        return len(toks) == 1 and toks[0] in ans
    if kind == "comma_n":
        return len([p.strip() for p in clean.split(",") if p.strip()]) == ans and "\n" not in clean
    if kind == "upper_contains":
        return ans in clean and clean == clean.upper()
    if kind == "json_keys":
        m = re.search(r"\{.*\}", clean, flags = re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
            return isinstance(obj, dict) and all(k in obj for k in ans)
        except Exception:
            return False
    if kind == "prefix_and_contains":
        return low.startswith(ans[0]) and ans[1] in low
    if kind == "numbered_3":
        return all(f"{i}." in clean for i in (1, 2, 3))
    return False


@torch.inference_mode()
def generate_batch(prompts, max_new_tokens, eval_bs = 32):
    FastLanguageModel.for_inference(model)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs = []
    try:
        for i in range(0, len(prompts), eval_bs):
            enc = tokenizer(
                prompts[i : i + eval_bs],
                return_tensors = "pt", padding = True, truncation = True, max_length = max_seq_length,
            ).to(model.device)
            gen = model.generate(
                **enc, max_new_tokens = max_new_tokens, do_sample = False, use_cache = True,
                pad_token_id = tokenizer.pad_token_id, eos_token_id = tokenizer.eos_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for seq in gen:
                txt = tokenizer.decode(seq[in_len:], skip_special_tokens = True).strip()
                outputs.append(re.sub(r"<think>.*?</think>\s*", "", txt, flags = re.DOTALL).strip())
    finally:
        tokenizer.padding_side = prev_side
    return outputs


def format_prompt(system_prompt, user_text):
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        msgs, tokenize = False, add_generation_prompt = True, enable_thinking = False
    )


def evaluate_arm(name):
    prompts_a = [format_prompt(INTENT_SYSTEM_PROMPT, r["text"]) for r in test_a]
    prompts_b = [format_prompt(INTENT_SYSTEM_PROMPT, r["text"]) for r in test_b]
    prompts_g = [format_prompt(GENERAL_SYSTEM_PROMPT, x["prompt"]) for x in general_suite]

    def score_intent(rows, preds, other_labels):
        other = set(other_labels)
        valid = correct = intr = 0
        for row, pred in zip(rows, preds):
            ok, lbl = parse_intent_json(pred)
            if ok:
                valid += 1
                correct += int(lbl == row["label_text"])
                intr += int(lbl in other)
        n = len(rows)
        return {
            "acc": round(100.0 * correct / n, 1),
            "json": round(100.0 * valid / n, 1),
            "intrusion": round(100.0 * intr / n, 1),
        }

    res_a = score_intent(test_a, generate_batch(prompts_a, 32), TASK_B_LABELS)
    res_b = score_intent(test_b, generate_batch(prompts_b, 32), TASK_A_LABELS)
    preds_g = generate_batch(prompts_g, 64, eval_bs = 24)
    gen_ok = sum(int(score_general_item(x, p)) for x, p in zip(general_suite, preds_g))
    bleed = sum(int('"intent"' in p or "'intent'" in p) for p in preds_g)
    res_g = {
        "acc": round(100.0 * gen_ok / len(general_suite), 1),
        "bleed": round(100.0 * bleed / len(general_suite), 1),
    }
    print(
        f"[{name}] Task A: {res_a['acc']}% (JSON {res_a['json']}%, B-intrusion {res_a['intrusion']}%) | "
        f"Task B: {res_b['acc']}% (JSON {res_b['json']}%) | "
        f"General: {res_g['acc']}% (JSON-bleed {res_g['bleed']}%)"
    )
    return {"name": name, "a": res_a, "b": res_b, "g": res_g}


# ### Step 1: Evaluate the 4-bit Base Model (Before Any LoRA)

# In[ ]:


results = []
results.append(evaluate_arm("Base (4-bit, no adapter)"))


# <a name="Train"></a>
# ### Step 2: Attach LoRA and Train on Task A (Alarm & Calendar)
# 
# We train only on assistant responses (`train_on_responses_only`) for 2 epochs (`250` steps at batch size `8`), then snapshot `adapter_A` so both Stage-2 runs start from the exact same weights.

# In[ ]:


import gc
from trl import SFTConfig, SFTTrainer
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = SEED,
)


def snapshot_lora():
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if "lora_" in k}


def restore_lora(snap):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in snap.items():
            params[k].copy_(v.to(params[k].device, dtype = params[k].dtype))


init_snap = snapshot_lora()
STEPS = (N_TRAIN * EPOCHS) // BATCH_SIZE
ADAPTER_A_DIR = "adapter_a"
ADAPTER_REPLAY_DIR = "adapter_replay"
ADAPTER_B_DIR = "adapter_b"


def run_stage(stage_name, dataset, stage_seed):
    FastLanguageModel.for_training(model)
    tokenizer.padding_side = "right"
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            dataset_text_field = "text",
            max_length = max_seq_length,
            per_device_train_batch_size = BATCH_SIZE,
            gradient_accumulation_steps = 1,
            warmup_steps = 10,
            max_steps = STEPS,
            learning_rate = LR,
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = 50,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = stage_seed,
            output_dir = f"outputs_{stage_name}",
            report_to = "none",
            save_strategy = "no",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part = "<|im_start|>user\n",
        response_part = "<|im_start|>assistant\n",
    )
    stats = trainer.train()
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return stats


# In[ ]:


# @title Show current memory stats
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")


# In[ ]:


trainer_stats = run_stage("task_a", ds_a, SEED)
adapter_a_snap = snapshot_lora()
model.save_pretrained(ADAPTER_A_DIR)
results.append(evaluate_arm("After Task A (adapter_A)"))


# ### Step 3: Show Forgetting (`A -> B-only`) vs Replay (`A -> B + 10% A Replay`)
# 
# Both runs resume from the exact `adapter_A` weights and run the exact same `250` steps and token budget (~58k tokens/epoch).

# In[ ]:


# Stage 2a: Continue training on Task B only (forgetting)
restore_lora(adapter_a_snap)
run_stage("b_only", ds_b, SEED + 10)
results.append(evaluate_arm("A -> B-only (forgetting)"))

# Stage 2b: Continue from the SAME adapter_A with 10% Task A replay
restore_lora(adapter_a_snap)
run_stage("b_replay", ds_b_replay, SEED + 10)
model.save_pretrained(ADAPTER_REPLAY_DIR)
results.append(evaluate_arm("A -> B + 10% A Replay"))


# ### Step 4: Controls — Separate Adapter B & `disable_adapter()` Base Check
# 
# - **Separate Adapter B**: when the task is known up front, training a separate LoRA for Task B leaves `adapter_A` untouched (0% forgetting on A), at the cost of routing to the right adapter at inference time.
# - **`disable_adapter()`**: toggling the adapter off on the same loaded 4-bit base model recovers the exact base general score—showing that keeping 4-bit base weights frozen does not keep general behavior intact while a task adapter is active.

# In[ ]:


# Separate Adapter B trained from fresh LoRA init
restore_lora(init_snap)
run_stage("separate_b", ds_b, SEED + 20)
model.save_pretrained(ADAPTER_B_DIR)
results.append(evaluate_arm("Separate Adapter B"))

# Disable adapter on the exact same loaded 4-bit base model
with model.disable_adapter():
    results.append(evaluate_arm("Adapter Disabled (base check)"))


# In[ ]:


# @title Show final memory and time stats
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
print(f"{trainer_stats.metrics['train_runtime']} seconds used for Stage 1 training.")
print(f"Peak reserved memory = {used_memory} GB ({used_percentage}% of max memory).")
print(f"Peak reserved memory for LoRA = {used_memory_for_lora} GB ({lora_percentage}%).")


# <a name="Inference"></a>
# ### Decision Table
# 
# Compare all six arms side by side:
# - Need **one adapter** handling both tasks without a router? Use **Replay** (`A -> B + 10% A Replay`).
# - Know which task a request belongs to at inference time? Keep **Separate Adapters** (`adapter_a` / `adapter_b`) and call `model.disable_adapter()` for general prompts.
# 
# #### Reference Run (Colab Tesla T4, `unsloth/Qwen3-1.7B` 4-bit, `r=16`, 250 steps/stage, ~93s/stage, 5.4–7.0 GB peak VRAM)
# 
# **English (`DATASET_LANG = "en-US"`, 1-epoch tokens: B-only `58,208` vs Replay `58,446`, `+0.41%`):**
# 
# | Arm | Task A Accuracy (JSON%) | A -> B Intrusion | Task B Accuracy (JSON%) | General Accuracy (Bleed%) |
# |---|---|---|---|---|
# | Base (4-bit, no adapter) | 0.0% (100.0%) | 0.0% | 3.0% (100.0%) | 87.5% (0.0%) |
# | After Task A (`adapter_A`) | 95.5% (100.0%) | 0.0% | 0.5% (100.0%) | 75.0% (0.0%) |
# | A -> B-only (forgetting) | 16.0% (100.0%) | 54.5% | 92.0% (100.0%) | 75.0% (0.0%) |
# | A -> B + 10% A Replay | 89.0% (100.0%) | 4.0% | 91.0% (100.0%) | 70.8% (0.0%) |
# | Separate Adapter B (`adapter_A` stays 95.5%) | 0.0% (100.0%) | 89.5% | 90.5% (100.0%) | 70.8% (0.0%) |
# | Adapter Disabled (`disable_adapter()`) | 0.0% (100.0%) | 0.0% | 3.0% (100.0%) | 87.5% (0.0%) |
# 
# **Turkish (`DATASET_LANG = "tr-TR"`, 1-epoch tokens: B-only `62,295` vs Replay `62,638`, `+0.55%`):**
# - Task A drops `94.0% -> 5.0%` (`-89.0 pp`, `77.0%` A->B intrusion) with B-only, while 10% replay recovers Task A to **`85.0%`** (`+80.0 pp`, `5.5%` intrusion) at `86.0%` Task B (vs `88.0%` B-only), with 100% JSON validity across every arm and exact base general recovery (`58.3%`) under `disable_adapter()`.

# In[ ]:


print("| Arm | Task A Acc (JSON%) | A -> B Intrusion | Task B Acc (JSON%) | General Acc (Bleed%) |")
print("|---|---|---|---|---|")
for r in results:
    print(
        f"| {r['name']} | {r['a']['acc']}% ({r['a']['json']}%) | {r['a']['intrusion']}% | "
        f"{r['b']['acc']}% ({r['b']['json']}%) | {r['g']['acc']}% ({r['g']['bleed']}%) |"
    )


# <a name="Save"></a>
# ### Multi-Adapter Inference Example (`set_adapter` & `disable_adapter`)
# 
# If you chose separate adapters (`adapter_a` and `adapter_b`), you can load both onto one 4-bit base model and route per request without reloading weights.

# In[ ]:


if False:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = ADAPTER_A_DIR,
        max_seq_length = max_seq_length,
        load_in_4bit = True,
    )
    model.load_adapter(ADAPTER_B_DIR, adapter_name = "task_b")
    FastLanguageModel.for_inference(model)

    model.set_adapter("default")  # Task A (alarm/calendar)
    model.set_adapter("task_b")   # Task B (music/media)
    with model.disable_adapter(): # General-purpose base model
        pass


# And we're done! If you have any questions on Unsloth, we have a [Discord](https://discord.gg/unsloth) channel! If you find any bugs or want to keep updated with the latest LLM stuff, or need help, join projects etc, feel free to join our Discord!
# 
# Some other resources:
# 1. Train your own reasoning model - Llama GRPO notebook [Free Colab](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_(8B)-GRPO.ipynb)
# 2. Saving finetunes to Ollama. [Free notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3_(8B)-Ollama.ipynb)
# 3. Llama 3.2 Vision finetuning - Radiography use case. [Free Colab](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.2_(11B)-Vision.ipynb)
# 4. See notebooks for DPO, ORPO, Continued pretraining, conversational finetuning and more on our [documentation](https://unsloth.ai/docs/get-started/unsloth-notebooks)!
# 
# <div class="align-center">
#   <a href="https://unsloth.ai"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
#   <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord.png" width="145"></a>
#   <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
# 
#   Join Discord if you need help + ⭐️ <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i> ⭐️
# </div>
# 
#   This notebook and all Unsloth notebooks are licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
