#!/usr/bin/env python
# coding: utf-8

# To run this, press "*Runtime*" and press "*Run all*" on your A100 Google Colab Pro instance!
# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord button.png" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a> Join Discord if you need help + <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i>
# </div>
# 
# To install Unsloth on your local device, follow [our guide](https://unsloth.ai/docs/get-started/install). This notebook is licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
# 
# You will learn how to do [data prep](#Data), how to [train with GRPO](#Train), how to [run the model](#Inference), & how to save it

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
# get_ipython().run_cell_magic('capture', '', 'import os\n\n!pip install --upgrade -qqq uv\ntry: import numpy, PIL; _numpy = f\'numpy=={numpy.__version__}\'; _pil = f\'pillow=={PIL.__version__}\'\nexcept: _numpy = "numpy"; _pil = "pillow"\n# Pin Kaggle\'s torch and torchvision: upgrading them pulls a CUDA 13.0 torch onto\n# Kaggle\'s CUDA 12.8 torchaudio, which then refuses to import. Pin the base version,\n# since the local +cu128 label does not exist on the index.\ntry:\n    import torch, torchvision\n    _torch = f\'torch=={torch.__version__.split("+")[0]}\'\n    _tv = f\'torchvision=={torchvision.__version__.split("+")[0]}\'\nexcept Exception:\n    _torch, _tv = "torch", "torchvision"\n!uv pip install -qqq {_numpy} {_pil} {_torch} {_tv} bitsandbytes xformers unsloth\n!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"\n!uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0"\n!uv pip install -qqq transformers==5.24.0\n!uv pip install -qqq --no-deps trl==1.15.0\n!uv pip install -qqq --no-deps --force-reinstall "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"\n')


# ### What you are about to load
# 
# Inkling-2-Mini is Thinking Machines' 26.4B parameter MoE (3.4B active): 24 layers, the middle 12 looped three
# times, 128 experts per layer and a vision tower. It needs transformers 5.24.0. Unsloth quantizes the released
# NVFP4 / MXFP8 experts to 4-bit while loading.
# 
# **Two Tesla T4s or one A100, not one T4.** The 4-bit weights are about 14.4 GB, so use Kaggle's GPU T4 x2 or a Colab A100. Do not pass
# `device_map`: Unsloth's `"sequential"` default fills one card, then the other.

# In[ ]:


import torch

# About 14.4 GB of 4-bit weights plus training: two 16 GB cards (Kaggle GPU T4 x2) or one 40 GB card (A100).
total_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 2**30
assert total_gb >= 28, (
    f"Inkling-2-Mini in 4-bit needs about 28 GB of GPU memory in total, this machine has {total_gb:.1f} GB. "
    "On Kaggle pick the T4 x2 accelerator (Settings -> Accelerator -> GPU T4 x2)."
)


# In[ ]:


from unsloth import FastModel

max_seq_length = 1024  # Inkling-2-Mini goes to 1M tokens. 2048 also fits two T4s; 1024 keeps steps short

model, tokenizer = FastModel.from_pretrained(
    model_name        = "unsloth/Inkling-2-Mini",
    max_seq_length    = max_seq_length,
    load_in_4bit      = True,
    full_finetuning   = False,
)
print(f"placed over {len(set(getattr(model, 'hf_device_map', {'': 0}).values()))} devices")


# On a T4 Unsloth trains in float16 and keeps the routers, short convolutions and loop gates in float32, so do
# not pass `dtype` or set `fp16` / `bf16` on the trainer.

# We now add LoRA adapters so we only need to update a small amount of parameters.
# 
# Unsloth maps the usual names onto Inkling's attention Linears (q, k, v, o and the output gate) and the 128 routed
# experts of every layer. The vision tower stays frozen: this is a text only task.

# In[ ]:


lora_rank = 8  # Larger rank = smarter, but slower

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False, # Text only task
    finetune_language_layers   = True,  # Should leave on!
    finetune_attention_modules = True,  # q, k, v, o and the output gate
    finetune_mlp_modules       = True,  # The routed experts

    r = lora_rank,
    lora_alpha = lora_rank * 2, # *2 speeds up training
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth", # Reduces memory usage
    random_state = 3407,
)


# <a name="Data"></a>
# ### Data Prep
# 
# We use [GSM8K](https://huggingface.co/datasets/openai/gsm8k), grade school maths word problems. Every answer ends
# with `#### <number>`, so the reward is **verifiable**: we compare the number the model replies with against it.
# 
# Inkling thinks before it answers. The thinking effort goes into the chat template through `reasoning_effort`, and
# TRL passes a `chat_template_kwargs` column straight to `apply_chat_template`, so we keep the thinking short with
# `"low"`. TRL also splits each completion into its thinking and its reply, so the reward functions below grade only
# the reply.

# In[ ]:


from datasets import load_dataset

reasoning_effort = "low"  # none, minimal, low, medium, high, xhigh, max, or 0.0 - 0.99

SYSTEM_PROMPT = "Solve the maths problem. Reply with the final answer as a bare number and nothing else."

def extract_hash_answer(text):
    return text.split("####")[1].strip().replace(",", "")

dataset = load_dataset("openai/gsm8k", "main", split = "train")
dataset = dataset.map(lambda x: {
    "prompt": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": x["question"]},
    ],
    "answer": extract_hash_answer(x["answer"]),
    "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
})
dataset[0]


# <a name="Inference"></a>
# ### Inkling before training
# 
# Let's see how the base model answers the first question. Thinking tokens count against `max_new_tokens`.

# In[ ]:


from transformers import TextStreamer

inputs = tokenizer.apply_chat_template(
    dataset[0]["prompt"],
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
    reasoning_effort = reasoning_effort,
).to("cuda")
_ = model.generate(
    **inputs,
    max_new_tokens = 256,
    temperature = 1.0,  # Inkling's generation_config
    streamer = TextStreamer(tokenizer, skip_prompt = True),
)
print("gold answer:", dataset[0]["answer"])


# ### Reward functions
# 
# Two cheap, verifiable rewards:
# 
# 1. `answer_is_a_number` rewards replying with exactly one number, as the system prompt asks.
# 2. `answer_is_correct` is the real objective: does that number match the gold answer.
# 
# Being correct is worth more than being tidy.

# In[ ]:


import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

def reply_text(completion):
    # TRL hands conversational completions over as [{"role": "assistant", "content": reply, ...}]
    if isinstance(completion, list):
        return (completion[0].get("content") or "") if completion else ""
    return completion or ""

def answer_is_a_number(completions, **kwargs):
    scores = []
    for completion in completions:
        reply = reply_text(completion).strip().replace(",", "")
        scores.append(0.5 if NUMBER.fullmatch(reply) else -0.5)
    return scores

def answer_is_correct(completions, answer, **kwargs):
    scores = []
    for completion, gold in zip(completions, answer):
        numbers = NUMBER.findall(reply_text(completion).replace(",", ""))
        if not numbers:
            scores.append(-1.0)
            continue
        try:
            scores.append(3.0 if float(numbers[-1]) == float(gold) else 0.0)
        except ValueError:
            scores.append(0.0)
    return scores

# quick check before spending GPU time
_c = [[{"role": "assistant", "content": "72"}], [{"role": "assistant", "content": "about 70"}]]
print(answer_is_a_number(_c), answer_is_correct(_c, ["72", "72"]))


# <a name="Train"></a>
# ### Train the model
# 
# Notes on the settings:
# 
# * `num_generations = 2` is the group size: GRPO compares the rollouts of one question. More generations give a
#   better baseline but every extra one is another sequence held in memory.
# * `max_completion_length` covers the short thinking plus the reply. A completion that runs out of room never
#   reaches its reply and scores as wrong.
# * Generation runs through Unsloth's own inference here. `fast_inference = True` (vLLM) needs vLLM 0.35 or newer
#   and a single large card, so it is not used on two T4s.
# 
# We do 20 steps to keep this quick; raise `max_steps` (or set `num_train_epochs = 1`) for a real run. Watch the
# `reward` column: it should go up. `frac_reward_zero_std` is the fraction of groups where every rollout scored
# the same, which teaches the model nothing.

# In[ ]:


from trl import GRPOConfig, GRPOTrainer

training_args = GRPOConfig(
    temperature = 1.0,
    learning_rate = 5e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_steps = 2,
    lr_scheduler_type = "cosine",
    optim = "adamw_8bit",
    max_grad_norm = 0.1,
    logging_steps = 1,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 1, # Increase to 4 for smoother training
    num_generations = 2, # Decrease if out of memory
    max_completion_length = 256,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = 20,
    save_steps = 100,
    report_to = "none", # Can use Weights & Biases, TrackIO
    output_dir = "outputs",
)


# In[ ]:


# @title Show current memory stats
# Both cards, not just cuda:0 - the model is sharded and the two are not symmetric.
start_gpu_memory = []
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    reserved = torch.cuda.max_memory_reserved(i) / 1024 / 1024 / 1024
    start_gpu_memory.append(reserved)
    print(f"cuda:{i} = {props.name}. Max memory = "
          f"{props.total_memory / 1024 / 1024 / 1024:.3f} GB. "
          f"{reserved:.3f} GB reserved.")


# # Let's train the model!

# In[ ]:


trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        answer_is_a_number,
        answer_is_correct,
    ],
    args = training_args,
    train_dataset = dataset,
)
trainer_stats = trainer.train()


# In[ ]:


# @title Show final memory and time stats
print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(f"{round(trainer_stats.metrics['train_runtime'] / 60, 2)} minutes used for training.")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    used = torch.cuda.max_memory_reserved(i) / 1024 / 1024 / 1024
    total = props.total_memory / 1024 / 1024 / 1024
    print(f"cuda:{i}: peak reserved {used:.3f} GB of {total:.3f} GB "
          f"({used / total * 100:.1f} %), {used - start_gpu_memory[i]:.3f} GB for training.")


# On Kaggle's two T4s the 20 steps take about 41 minutes (about 2 minutes per step, most of it generation) and peak at
# about 11.3 GB on each card. If you have memory to spare, raise `max_completion_length`: with `"low"` thinking about
# half of the completions still reach 256 tokens before they reply.

# <a name="Inference"></a>
# ### Inference
# 
# Same question after training. The reply should be a bare number.

# In[ ]:


inputs = tokenizer.apply_chat_template(
    dataset[0]["prompt"],
    add_generation_prompt = True,
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
    reasoning_effort = reasoning_effort,
).to("cuda")
_ = model.generate(
    **inputs,
    max_new_tokens = 256,
    temperature = 1.0,
    streamer = TextStreamer(tokenizer, skip_prompt = True),
)
print("gold answer:", dataset[0]["answer"])


# <a name="Save"></a>
# ### Saving
# 
# Save the LoRA adapters. This saves the adapters only, not the full model. For a merged 16-bit model or a GGUF,
# see the [Inkling 2 Mini conversational notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Inkling_2_Mini_(26B)-Conversational.ipynb).

# In[ ]:


model.save_pretrained("inkling_lora")  # Local saving
tokenizer.save_pretrained("inkling_lora")
# model.push_to_hub("HF_ACCOUNT/inkling_lora") # Online saving
# tokenizer.push_to_hub("HF_ACCOUNT/inkling_lora") # Online saving


# Verify the LoRA actually trained rather than staying at its initialisation:

# In[ ]:


from safetensors import safe_open

n_nonzero = 0
with safe_open("inkling_lora/adapter_model.safetensors", framework = "pt") as f:
    for key in f.keys():
        tensor = f.get_tensor(key)
        # lora_B starts at zero, so a non zero lora_B means GRPO moved it
        if "lora_B" in key and (tensor != 0).any(): n_nonzero += 1
print(n_nonzero, "lora_B tensors moved away from zero")
assert n_nonzero > 0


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
#   Join Discord if you need help + <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i>
# </div>
# 
#   This notebook and all Unsloth notebooks are licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
