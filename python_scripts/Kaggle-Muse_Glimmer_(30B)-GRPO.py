#!/usr/bin/env python
# coding: utf-8

# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/blob/main/images/Discord button.png?raw=true" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
# </div>
# 
# You will learn how to do [data prep](#Data), how to [train](#Train), how to [run the model](#Inference), and how to save it.

# ## Train Muse Glimmer (30B) with GRPO
# Use [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) math problems to train Muse to give a single number as its final answer.

# On Kaggle, select **GPU T4 ×2** and enable Internet. On Colab, use an A100 with at least 40 GB.

# # # Installation
# 
# # In[ ]:
# 
# 
# get_ipython().run_cell_magic('capture', '', 'import os, importlib.util\n!pip install --upgrade -qqq uv\nif importlib.util.find_spec("torch") is None or "COLAB_" in "".join(os.environ.keys()):\n    try: import numpy; _numpy = f"numpy=={numpy.__version__}"\n    except: _numpy = "numpy"\n    !uv pip install -qqq \\\n        "torch>=2.8.0" "triton>=3.4.0" {_numpy} torchvision bitsandbytes \\\n        "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo" \\\n        "unsloth[base] @ git+https://github.com/unslothai/unsloth"\nelif importlib.util.find_spec("unsloth") is None:\n    !uv pip install -qqq unsloth\n# Track main: the device map planner and the GRPO log-softmax fix are newer than the release\n!uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==1.9.2 \\\n    "unsloth @ git+https://github.com/unslothai/unsloth" \\\n    "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo"\n!uv pip install --no-deps --upgrade "torchao>=0.16.0"\n')


# In[ ]:


# Muse Glimmer needs transformers 5.15.0. Run before anything imports transformers
# get_ipython().system('pip install -q "transformers==5.15.0"')

from importlib.metadata import version
assert version("transformers") == "5.15.0"


# ### Load Muse Glimmer
# 
# On two T4s, the [4-bit model](https://huggingface.co/unsloth/Muse-Glimmer-30B-unsloth-bnb-4bit) spans both GPUs. The notebook generates two answers per problem with a 1,536-token limit per sequence.

# In[ ]:


import os

# The device-map planner sizes the logit headroom for 128 rows per log-softmax chunk;
# this makes the GRPO kernel use the same boundary. It is read as a default argument when
# unsloth_zoo is imported, so it has to be set before the import below.
os.environ["UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK"] = "128"

from unsloth import FastModel
import torch

MODEL_NAME = "unsloth/Muse-Glimmer-30B-unsloth-bnb-4bit"
lora_rank  = 8      # Larger rank = smarter, but slower and more memory

# Size the run from the hardware. On 2 x 16 GB, 3072 tokens needs 7.57 GiB free on
# the head's card and is refused; 1536 needs 4.10 GiB and fits
_n    = torch.cuda.device_count()
on_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working")
if not _n or (on_kaggle and _n != 2):
    raise RuntimeError("Select GPU T4 x2 in Kaggle settings and restart the session.")
_gib  = min(torch.cuda.get_device_properties(i).total_memory
            for i in range(_n)) / 2**30
_big  = _gib >= 39
NUM_GENERATIONS = 4 if _big else 2
BATCH_SIZE      = NUM_GENERATIONS
max_seq_length  = 3072 if _big else 1536   # prompt + completion
max_prompt_length = 384
max_completion_length = max_seq_length - max_prompt_length
print(f"{_n} GPU(s), smallest {_gib:.1f} GiB -> num_generations={NUM_GENERATIONS}, "
      f"max_seq_length={max_seq_length}")

model, tokenizer = FastModel.from_pretrained(
    model_name     = MODEL_NAME,
    max_seq_length = max_seq_length,
    # The one thing the loader cannot work out for itself. GRPO's backward keeps every
    # log-softmax chunk alive, and how many rows that is depends on the batch, which does
    # not exist yet at load time. Everything else -- 4bit, the head-aware split across the
    # two cards, the embedding offload -- is now decided automatically.
    device_map_planner_kwargs = {"retained_rows": BATCH_SIZE * max_seq_length},
)
devices = {p.device for name, p in model.named_parameters() if "language_model.layers." in name}
print(model.config.model_type, type(model).__name__, devices)
if on_kaggle and devices != {torch.device("cuda:0"), torch.device("cuda:1")}:
    raise RuntimeError("Expected the decoder to be split across both Kaggle GPUs.")


# Set the tokenizer’s stop token to `<|eot|>` so each rollout stops at the end of the reply.

# In[ ]:


# tokenizer is a MuseGlimmerProcessor, the text tokenizer is one level down
_text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
print("eos before:", _text_tokenizer.eos_token, _text_tokenizer.eos_token_id)
_text_tokenizer.eos_token = "<|eot|>"
model.generation_config.max_length = None  # Use the rollout budget for generation.
print("eos after :", _text_tokenizer.eos_token, _text_tokenizer.eos_token_id)

# keep the model's own generation config listing both, so plain model.generate() also stops
model.generation_config.eos_token_id = sorted({
    _text_tokenizer.eos_token_id,
    _text_tokenizer.convert_tokens_to_ids("<|end_of_text|>"),
})
print("generation_config.eos_token_id:", model.generation_config.eos_token_id)


# Train LoRA adapters on the language layers and keep the vision encoder frozen.

# In[ ]:


model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False,  # text only task, leave the vision tower frozen
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,

    r            = lora_rank,
    lora_alpha   = lora_rank * 2,  # *2 speeds up training
    lora_dropout = 0,
    bias         = "none",
    use_gradient_checkpointing = "unsloth",  # Reduces memory usage
    random_state = 3407,
)


# <a name="Data"></a>
# ### The Muse Glimmer chat format
# 
# Muse uses `to=self` for reasoning and `to=user` for the final answer. Read the reply markers from the chat template.

# In[ ]:


SENTINEL = "SENTINELANSWER"

_probe = tokenizer.apply_chat_template(
    [{"role": "user", "content": "probe"}, {"role": "assistant", "content": SENTINEL}],
    tokenize = False,
)
_head, _tail = _probe.split(SENTINEL)

ANSWER_PREFIX = _head[_head.rindex("<|start|>"):]  # opens the reply channel
ANSWER_SUFFIX = _tail                              # closes it

print("generation prompt ends with:")
print(repr(tokenizer.apply_chat_template(
    [{"role": "user", "content": "probe"}], tokenize = False, add_generation_prompt = True)[-40:]))
print()
print("ANSWER_PREFIX =", repr(ANSWER_PREFIX))
print("ANSWER_SUFFIX =", repr(ANSWER_SUFFIX))


# Only the `to=user` reply counts for correctness. Here the answer is `72`.
# 
# ```
#  to=self<|message|>48 / 2 = 24, and 48 + 24 = 72.<|eom|><|start|>assistant to=user<|message|>72<|eot|>
# ```

# In[ ]:


def split_channels(text):
    turns = ("<|start|>assistant" + text).strip().split("<|eom|>")
    reasoning = "\n".join(turns[:-1]).replace("<|start|>assistant to=self<|message|>", "").strip()
    last = turns[-1].strip()
    if any(ANSWER_PREFIX in part for part in turns[:-1]):
        return reasoning, ""
    if not last.startswith(ANSWER_PREFIX) or not last.endswith(ANSWER_SUFFIX):
        return reasoning, ""
    reply = last[len(ANSWER_PREFIX):-len(ANSWER_SUFFIX)].strip()
    return reasoning, "" if "<|" in reply else reply

_with = " to=self<|message|>48/2 = 24, 48+24 = 72.<|eom|>" + ANSWER_PREFIX + "72" + ANSWER_SUFFIX
assert split_channels(_with)[1] == "72"
assert split_channels(" to=user<|message|>72<|eot|>")[1] == "72"
assert not split_channels(" to=self<|message|>reply to=user 72<|eot|>")[1]
assert not split_channels(" to=user<|message|>72")[1]


# ### Prepare DeepScaleR problems
# 
# Keep questions with numeric answers and set `reasoning_strength` to `low` to leave room for the final reply.

# In[ ]:


import re
from datasets import load_dataset

REASONING_STRENGTH = "low"   # "low" / "medium" / "high", rendered into the system turn

SYSTEM_PROMPT = (
    "You are solving competition mathematics problems.\n"
    "Work the problem out step by step in your private reasoning, then reply to the user with the "
    "final answer as a bare number and nothing else. No units, no words, no working out in the reply."
)

IS_NUMERIC = re.compile(r"^-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$")

raw = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split = "train")
raw = raw.filter(lambda x: IS_NUMERIC.match(str(x["answer"]).strip()) is not None)
# Some questions are in the dataset twice, with different answers: drop them
answers = {}
for problem, answer in zip(raw["problem"], raw["answer"]):
    answers.setdefault(problem, set()).add(float(str(answer).replace(",", "")))
raw = raw.filter(lambda x: len(answers[x["problem"]]) == 1)
print("problems with a plain numeric answer:", len(raw))

dataset = raw.map(lambda x: {
    "prompt": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": x["problem"]},
    ],
    "answer": str(x["answer"]).strip().replace(",", ""),
}, remove_columns = raw.column_names)

print(dataset[0]["prompt"][1]["content"][:400])
print("gold:", dataset[0]["answer"])


# Drop prompts longer than 384 tokens. On two T4s, that leaves 1,152 tokens for reasoning and the reply.

# In[ ]:


import numpy as np

def prompt_length(messages):
    """Token count of a rendered prompt. apply_chat_template returns a string here."""
    text = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True,
                                         reasoning_strength = REASONING_STRENGTH)
    ids  = tokenizer(text = text, add_special_tokens = False)["input_ids"]
    if len(ids) and isinstance(ids[0], (list, tuple)): ids = ids[0]
    return len(ids)

lengths = [prompt_length(p) for p in dataset["prompt"][:1000]]
print("prompt tokens: median", int(np.median(lengths)),
      " 90th pct", int(np.percentile(lengths, 90)),
      " max", max(lengths))

max_prompt_length     = 384   # comfortably above the observed maximum
max_completion_length = max_seq_length - max_prompt_length
print("max_prompt_length", max_prompt_length, "max_completion_length", max_completion_length)

dataset = dataset.filter(lambda x: prompt_length(x["prompt"]) <= max_prompt_length)
print("kept", len(dataset), "examples")


# <a name="Inference"></a>
# ### Muse Glimmer before any training
# 
# Let us see what the base model does. Note that generation does not stop at `<|eom|>` on purpose, so
# you should see the private reasoning channel, then a second assistant turn with the reply.

# In[ ]:


from transformers import TextStreamer

text = tokenizer.apply_chat_template(
    dataset[0]["prompt"], tokenize = False, add_generation_prompt = True,
    reasoning_strength = REASONING_STRENGTH,
)
inputs = tokenizer(text = text, return_tensors = "pt", add_special_tokens = False).to("cuda")

_ = model.generate(
    **inputs,
    max_new_tokens = max_completion_length,
    temperature    = 1.0,
    do_sample      = True,
    streamer       = TextStreamer(tokenizer, skip_prompt = True, skip_special_tokens = False),
)
print("\ngold answer:", dataset[0]["answer"])


# ### Reward functions
# 
# Three rewards, all cheap and all verifiable:
# 
# 1. `channel_format` rewards opening a `to=user` channel at all, with a small bonus for reasoning
#    privately first. Without this the model can learn to dump its working out straight at the user.
# 2. `answer_is_a_number` rewards putting exactly one number on the reply channel, which is what the
#    system prompt asked for. This is the shaping term that gets the model moving early.
# 3. `answer_is_correct` is the real objective: does the number match the gold answer.
# 
# When both answers are correct, a small bonus favors the shorter solution. It is at most 0.1 points, compared with 4 points for correctness. Set `LENGTH_BONUS` to zero to turn it off.

# In[ ]:


import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

def _completion_text(ids):
    return _text_tokenizer.decode(ids, skip_special_tokens = False)

def channel_format(completion_ids, **kwargs):
    scores = []
    for completion in completion_ids:
        reasoning, answer = split_channels(_completion_text(completion))
        score = 0.0  # reward opening the reply channel, and thinking first
        if answer:            score += 1.0   # opened a reply channel and put something on it
        else:                 score -= 1.0   # never replied to the user
        if reasoning:         score += 0.5   # thought about it privately first
        scores.append(score)
    return scores

def answer_is_a_number(completion_ids, **kwargs):
    scores = []
    for completion in completion_ids:
        _, answer = split_channels(_completion_text(completion))
        found = NUMBER.findall(answer.replace(",", ""))
        if IS_NUMERIC.fullmatch(answer):
            scores.append(1.0)   # a bare number, exactly as asked
        elif len(found) >= 1:
            scores.append(0.25)  # a number, but wrapped in other text
        else:
            scores.append(-0.5)
    return scores

LENGTH_BONUS = 0.1
PRINT_EVERY = 5
_printed = 0

def answer_is_correct(completion_ids, answer, **kwargs):
    global _printed
    scores = []
    for completion, gold in zip(completion_ids, answer):
        text = _completion_text(completion)
        reasoning, reply = split_channels(text)
        got = reply.replace(",", "")
        correct = bool(IS_NUMERIC.fullmatch(reply)) and abs(float(got) - float(gold)) < 1e-6
        bonus = LENGTH_BONUS * (1 - len(completion) / max_completion_length)
        scores.append(4.0 + bonus if correct else -0.5)
        if _printed % PRINT_EVERY == 0:
            print("-" * 60)
            print("reasoning:", reasoning[:300])
            print("reply    :", repr(reply[:120]))
            print("got", got, "gold", gold, "->", "correct" if correct else "wrong")
        _printed += 1
    return scores


# In[ ]:


# quick check that the rewards behave before we spend any GPU time on them
_good = " to=self<|message|>48/2=24, 48+24=72.<|eom|>" + ANSWER_PREFIX + "72" + ANSWER_SUFFIX
_bad  = " to=self<|message|>I think it is about seventy.<|eom|>" + ANSWER_PREFIX + "about seventy" + ANSWER_SUFFIX
_none = " to=self<|message|>72<|eom|>"
for name, c in [("good", _good), ("bad", _bad), ("no reply", _none)]:
    ids = [_text_tokenizer.encode(c, add_special_tokens = False)]
    print(f"{name:9s}",
          channel_format(ids), answer_is_a_number(ids),
          answer_is_correct(ids, answer = ["72"]))


# <a name="Train"></a>
# ### Train the model
# 
# GRPO compares two replies per problem on dual T4s and four on an A100. Truncated replies are excluded from the loss.

# In[ ]:


from trl import GRPOConfig, GRPOTrainer


training_args = GRPOConfig(
    chat_template_kwargs = {"reasoning_strength": REASONING_STRENGTH},
    temperature   = 1.0,
    learning_rate = 5e-6,
    adam_beta1    = 0.9,
    adam_beta2    = 0.99,
    weight_decay  = 0.1,
    warmup_steps  = 10,
    lr_scheduler_type = "cosine",
    optim         = "adamw_8bit",
    max_grad_norm = 0.1,

    logging_steps  = 1,
    log_completions = False,
    per_device_train_batch_size = BATCH_SIZE,
    gradient_accumulation_steps = 1,   # Increase to 4 for smoother training
    num_generations = NUM_GENERATIONS,

    # TRL 1.9 dropped max_prompt_length: the dataset filter above caps the prompt
    max_completion_length = max_completion_length,
    mask_truncated_completions = True,

    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps  = 200,
    save_steps = 100,
    report_to  = "none",   # Can use Weights & Biases, TrackIO
    output_dir = "outputs",

    # Below enables GSPO:
    importance_sampling_level = "sequence",
    loss_type = "dr_grpo",
)


# Watch `frac_reward_zero_std`. When every reply to a problem gets the same reward, GRPO gets no learning signal from that group.

# In[ ]:


trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        channel_format,
        answer_is_a_number,
        answer_is_correct,
    ],
    args = training_args,
    train_dataset = dataset,
)
# Keep overlapping checkpoint replays from changing Dynamo's tracing state.
if on_kaggle:
    with torch.autograd.set_multithreading_enabled(False):
        trainer.train()
else:
    trainer.train()


# In[ ]:


for i in range(_n):
    peak = torch.cuda.max_memory_reserved(i) / 2**30
    total = torch.cuda.get_device_properties(i).total_memory / 2**30
    print(f"GPU {i} peak reserved VRAM {peak:.2f} GiB out of {total:.2f} GiB")


# <a name="Inference"></a>
# ### Muse Glimmer after training
# 
# Same question as before. The reply channel should now be a bare number.

# In[ ]:


from transformers import TextStreamer

example = dataset[7]
text = tokenizer.apply_chat_template(example["prompt"], tokenize = False,
                                     add_generation_prompt = True,
                                     reasoning_strength = REASONING_STRENGTH)
inputs = tokenizer(text = text, return_tensors = "pt", add_special_tokens = False).to("cuda")

out = model.generate(
    **inputs,
    max_new_tokens = max_completion_length,
    temperature    = 1.0,
    do_sample      = True,
    streamer       = TextStreamer(tokenizer, skip_prompt = True, skip_special_tokens = False),
)
completion = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens = False)
reasoning, reply = split_channels(completion)
print("\nparsed reply:", repr(reply))
print("gold answer :", example["answer"])


# <a name="Save"></a>
# ### Saving
# 
# Save the LoRA adapters. This saves the adapters only, not the full 28B model, so it is a few hundred
# megabytes rather than tens of gigabytes.

# In[ ]:


adapter_dir = "muse_glimmer_grpo_lora"
model.save_pretrained(adapter_dir)      # Local saving
tokenizer.save_pretrained(adapter_dir)
# model.push_to_hub("your_name/muse_glimmer_lora", private = True)
# tokenizer.push_to_hub("your_name/muse_glimmer_lora", private = True)


# Verify the LoRA actually trained rather than staying at its initialisation:

# In[ ]:


from safetensors import safe_open

with safe_open(f"{adapter_dir}/adapter_model.safetensors", framework = "pt") as f:
    matrices = [f.get_tensor(k) for k in f.keys() if ".lora_B." in k]
    assert matrices and all(torch.isfinite(t).all() for t in matrices)
    changed = sum(torch.count_nonzero(t).item() > 0 for t in matrices)
    assert changed, "No adapter updates. Check for tied or truncated completions."
    print(changed, "LoRA B matrices changed from zero")


# ### Merging to 16-bit
# 
# If you want a standalone checkpoint rather than adapters, merge back to 16-bit. The result is about
# 56 GB on disk, and loading it needs the pinned `transformers` release just like the base model does.
# 
# There is no GGUF export cell in this notebook on purpose. `save_pretrained_gguf` drives upstream
# llama.cpp, which has no `muse-glimmer` architecture, so it cannot convert this model and the cell would only
# fail after a long clone and build.

# In[ ]:


# Merge to 16bit
if False: model.save_pretrained_merged("muse_glimmer_finetune_16bit", tokenizer, save_method = "merged_16bit")
if False: model.push_to_hub_merged("your_name/muse_glimmer_finetune_16bit", tokenizer,
                                   save_method = "merged_16bit", private = True)

# Just LoRA adapters
if False:
    model.save_pretrained("muse_glimmer_lora")
    tokenizer.save_pretrained("muse_glimmer_lora")


# ### Notes on memory
# 
# Muse Glimmer in 4-bit is 20.68 GiB of weights before a single token is generated: 11.72 GB of nf4 text
# `Linear4bit` modules, 5.38 GB of 16-bit embeddings and `lm_head` at 202048 x 6656 each and untied,
# and 3.44 GB of 16-bit vision tower. The embedding offload moves 2.7 GB of that to CPU RAM.
# 
# The KV cache is small, which is unusual for a model this size and is worth knowing before you tune
# `num_generations`. Muse Glimmer has 52 layers but only 2 key value heads at head_dim 128, so one token of
# cache costs `2 (K and V) x 2 heads x 128 x 2 bytes = 1 KiB per layer`. On top of that, 39 of the 52
# layers are sliding window at 2048 tokens and only 13 are full attention, so the sliding layers stop
# growing once the sequence passes 2048 tokens.
# 
# | sequence | 13 full layers | 39 sliding layers | total per sequence |
# |---|---|---|---|
# | 1024 | 13 MiB | 39 MiB | 52 MiB |
# | 2048 | 26 MiB | 78 MiB | 104 MiB |
# | 8192 | 104 MiB | 78 MiB | 182 MiB |
# 
# At the settings in this notebook, four rollouts of at most 3072 tokens each, the entire KV cache is
# about 460 MiB. It is not what limits you.
# 
# What limits you is the vocabulary. At 202048 tokens, one 16-bit logit row is 395 KiB, and the log
# probability passes that GRPO runs over the completions materialise those rows for every position of
# every rollout. That is why `num_generations` and `max_completion_length` are the two knobs that
# matter here, and why they are set low.
# 
# Measured on one card at the settings above, 4-bit weights with the embedding offloaded, LoRA rank 8,
# `num_generations = 4` and `max_completion_length = 2688`: **peak reserved 28.19 GiB** over a full 10
# step run. Step time ranged from 40 to 396 seconds depending on how long the rollouts ran, so budget
# roughly 4 minutes a step for a run that is generating near the cap.
# 
# Two 16 GB T4s will not run this. The weights alone are 20.68 GiB, or about 18 GiB with the embedding
# offloaded, which does not fit on one 16 GB card, and there is nothing in this notebook that splits
# the model across two. T4s are also sm_75 and have no bf16, so you would additionally need `float16`
# throughout. Plan on a single card with at least 40 GB.

# ### And we're done
# 
# Some other resources:
# 
# 1. [Unsloth Reinforcement Learning docs](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) for GSPO, GAPO, Dr GRPO and the rest of the options
# 2. [Memory efficient RL](https://unsloth.ai/docs/basics/memory-efficient-rl)
# 3. [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks)
# 
# <div class="align-center">
#   <a href="https://unsloth.ai"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
#   <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord.png" width="145"></a>
#   <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
# </div>
# And we're done! If you have any questions on Unsloth, we have a [Discord](https://discord.gg/unsloth) channel! If you find any bugs or want to keep updated with the latest LLM stuff, or need help, join projects etc, feel free to join our Discord!
# 
# Some other resources:
# 1. Looking to use Unsloth locally? Read our [Installation Guide](https://unsloth.ai/docs/get-started/install) for details on installing Unsloth on Windows, Docker, AMD, Intel GPUs.
# 2. Learn how to do Reinforcement Learning with our [RL Guide and notebooks](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide).
# 3. Read our guides and notebooks for [Text-to-speech (TTS)](https://unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning) and [vision](https://unsloth.ai/docs/basics/vision-fine-tuning) model support.
# 4. Explore our [LLM Tutorials Directory](https://unsloth.ai/docs/models/tutorials-how-to-fine-tune-and-run-llms) to find dedicated guides for each model.
# 5. Need help with Inference? Read our [Inference & Deployment page](https://unsloth.ai/docs/basics/inference-and-deployment) for details on using vLLM, llama.cpp, Ollama etc.
# 
# <div class="align-center">
#   <a href="https://unsloth.ai"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
#   <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord.png" width="145"></a>
#   <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
# 
#   Join Discord if you need help + ⭐️ <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i> ⭐️
# 
#   <b>This notebook and all Unsloth notebooks are licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme)</b>
# </div>
