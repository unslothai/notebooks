#!/usr/bin/env python
# coding: utf-8

# To run this, press "*Runtime*" and press "*Run all*" on a Kaggle notebook with the **GPU T4 x2** accelerator (both T4s are used)!
# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/raw/main/images/Discord button.png" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a> Join Discord if you need help + <i>Star us on <a href="https://github.com/unslothai/unsloth">Github</a> </i>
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
# get_ipython().run_cell_magic('capture', '', 'import os\n\n!pip install --upgrade -qqq uv\ntry: import numpy, PIL; _numpy = f\'numpy=={numpy.__version__}\'; _pil = f\'pillow=={PIL.__version__}\'\nexcept: _numpy = "numpy"; _pil = "pillow"\n# Pin Kaggle\'s torch and torchvision: upgrading them pulls a CUDA 13.0 torch onto\n# Kaggle\'s CUDA 12.8 torchaudio, which then refuses to import. Pin the base version,\n# since the local +cu128 label does not exist on the index.\ntry:\n    import torch, torchvision\n    _torch = f\'torch=={torch.__version__.split("+")[0]}\'\n    _tv = f\'torchvision=={torchvision.__version__.split("+")[0]}\'\nexcept Exception:\n    _torch, _tv = "torch", "torchvision"\n!uv pip install -qqq {_numpy} {_pil} {_torch} {_tv} bitsandbytes xformers unsloth\n!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"\ntry:\n    import importlib.metadata as _md; _torch_v = tuple(int(_p) for _p in _md.version("torch").split("+")[0].split(".")[:2])\nexcept Exception:\n    _torch_v = ()\n# torchao 0.18.0 imports torch.nn.functional.ScalingType, added in torch 2.10; peft >= 0.19 needs the 0.16.0 floor.\n_torchao = "torchao>=0.16.0" if _torch_v >= (2, 10) else "torchao>=0.16.0,<0.18.0"\n!uv pip install -qqq --no-deps --upgrade "{_torchao}"\n!uv pip install -qqq transformers==5.18.0\n!uv pip install -qqq --no-deps trl==1.15.0\n!uv pip install -qqq --no-deps --upgrade "unsloth @ git+https://github.com/unslothai/unsloth" "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo"\n!uv pip install -qqq "gguf>=0.17.0"\n')
# 
# 
# # ### Unsloth
# 
# `FastModel` supports loading nearly any model now! This includes Vision and Text models!

# ### Training a 35B MoE on a GGUF, on Kaggle's two T4s
# 
# Most fine-tuning starts from a 16-bit checkpoint. Here we train LoRA adapters directly on top of a **GGUF** file,
# the same `UD-Q3_K_XL` quant you would run in llama.cpp, of the 35B-parameter Qwen4 MoE
# (3B active parameters per token).
# 
# Pick the **GPU T4 x2** accelerator: two 15 GB T4s and about 31 GB of host RAM. Three things make it fit:
# 
# * `gguf_packed = True` keeps every quantized weight in its packed GGUF blocks and dequantizes it on the fly in each
#   forward and backward pass, so the model is never expanded to 16-bit (that would be 70 GB).
# * `offload_layers = "auto"` places as many decoder layers as fit over both T4s and streams the others from host RAM
#   in each step.
# * Qwen4's per-layer n-gram embedding table (the second `.gguf` file, 11.5 GB) is only ever read a few rows at a time,
#   so it stays on disk, memory mapped, and costs neither VRAM nor RAM.
# 
# Only the LoRA adapters train; the GGUF weights stay frozen.
# 
# **Which quant?** The layers that do not fit the GPU are held in host RAM, so the quant is limited by RAM:
# 
# | Runtime | RAM | Quants (each has its own notebook) |
# |---|---|---|
# | Free Colab T4 | 12.7 GB | `UD-IQ1_S`, `UD-IQ2_XXS` |
# | Kaggle GPU T4 x2 | 31 GB | `UD-Q3_K_XL`, `UD-Q4_K_XL` (both T4s) |
# | Colab T4 High-RAM | 51 GB | `UD-Q2_K_XL`, `UD-Q3_K_XL` |
# 
# `UD-Q2_K_XL` and larger do not fit a free Colab: they need 15 or more of the 40 layers plus the input embedding in
# host RAM (6.2 GiB for `UD-Q2_K_XL`), more than the 5.2 GiB a 12.7 GB runtime has left after the system's share.

# In[ ]:


import os
os.environ["UNSLOTH_FP16_INIT_SCALE"] = "8192" # fp16 GPUs (T4): start the loss scale lower so the first steps do not overflow

from unsloth import FastLanguageModel
import torch

max_seq_length = 2048 # Qwen4 goes to 1048576

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "unsloth/Qwen4-35B-A3B-GGUF",
    gguf_file      = "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", # The second file is fetched too
    gguf_packed    = True,   # Keep the GGUF blocks packed instead of dequantizing to 16-bit
    offload_layers = "auto", # Spread the layers over both T4s, stream the rest from host RAM
    max_seq_length = max_seq_length,
)
print(f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB of weights on the GPU")


# We now add LoRA adapters so we only need to update a small amount of parameters. They go on the attention and
# the gated delta net (`in_proj_qkv`, `in_proj_z`, `out_proj`) of every layer, about 14M trainable parameters.
# 
# We leave out `gate_proj`, `up_proj` and `down_proj`: on this MoE they would put adapters on all 256 experts of every
# layer (about 0.9B parameters), which does not fit one T4. On Kaggle's two T4s they do fit: add them to
# `target_modules` and `offload_layers = "auto"` moves more layers to host RAM to make room, so a step takes
# longer (about 34 s instead of 23 s for `UD-Q3_K_XL`, with host RAM peaking at about 25 GB).

# In[ ]:


model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "in_proj_qkv", "in_proj_z", "out_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
)


# <a name="Data"></a>
# ### Data Prep
# 
# We use [Maxime Labonne's FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k) dataset in
# ShareGPT style, and `standardize_sharegpt` to turn its `from` / `value` turns into `role` / `content` messages.

# In[ ]:


from datasets import load_dataset
from unsloth.chat_templates import standardize_sharegpt

dataset = load_dataset("mlabonne/FineTome-100k", split = "train[:3000]")
dataset = standardize_sharegpt(dataset)


# The GGUF carries Qwen4's own chat template, so we apply it directly. It renders ChatML:
# `<|im_start|>role\n ... <|im_end|>`.
# 
# The answers in this dataset have no reasoning, so we set `enable_thinking = False`, as in the inference cell below.
# Without it, the system message of every row asks for "high" reasoning effort, which the answers do not show. Leave it out
# if your data has a `reasoning_content` for each answer.

# In[ ]:


def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize = False, add_generation_prompt = False,
            enable_thinking = False, # These answers have no reasoning
        )
        for convo in convos
    ]
    return { "text" : texts, }

dataset = dataset.map(formatting_prompts_func, batched = True)
dataset[100]["text"]


# <a name="Train"></a>
# ### Train the model
# 
# We do 30 steps to keep this quick; set `num_train_epochs = 1` and `max_steps = -1` for a full run.

# In[ ]:


from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    eval_dataset = None, # Can set up evaluation!
    args = SFTConfig(
        dataset_text_field = "text",
        max_length = max_seq_length,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4, # Use GA to mimic batch size!
        warmup_steps = 5,
        # num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 30,
        learning_rate = 2e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none", # Use TrackIO/WandB etc
    ),
)


# We also use Unsloth's `train_on_responses_only` method to only train on the assistant outputs and ignore the loss
# on the user's inputs. This helps increase accuracy of finetunes.

# In[ ]:


from unsloth.chat_templates import train_on_responses_only
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n",
    response_part = "<|im_start|>assistant\n",
)


# In[ ]:


# @title Show current memory stats
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")


# # Let's train the model!
# 
# To resume a training run, set `trainer.train(resume_from_checkpoint = True)`

# In[ ]:


trainer_stats = trainer.train()


# In[ ]:


# @title Show final memory and time stats
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(
    f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training."
)
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
print(f"Peak reserved memory % of max memory = {used_percentage} %.")
print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")
import psutil, resource, shutil
peak_ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 3)
total_ram = round(psutil.virtual_memory().total / 1024**3, 3)
print(f"Peak host RAM = {peak_ram} GB of {total_ram} GB.")
print(f"Disk used = {round(shutil.disk_usage('/').used / 1024**3, 3)} GB.")


# On Kaggle's two T4s, `offload_layers = "auto"` spreads the 40 layers over the cards (about 9.5 GiB of weights on
# each T4) and keeps none in host RAM. Training peaks at about 11 GB reserved on each T4. After the first step
# (which compiles the kernels) a step takes about 23 s, and host RAM peaks at about 13 GB of Kaggle's 31 GB. On one
# T4 the same run keeps the input embedding and 20 layers in host RAM, takes about 31 s a step and peaks at about
# 22 GB of host RAM.

# <a name="Inference"></a>
# ### Inference
# Let's run the model via Unsloth native inference! We turn thinking off with `enable_thinking = False`.

# In[ ]:


messages = [
    {"role": "user", "content": "Continue the fibonacci sequence: 1, 1, 2, 3, 5, 8,"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must add for generation
    enable_thinking = False,
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
).to("cuda")

from transformers import TextStreamer
_ = model.generate(
    **inputs,
    max_new_tokens = 128,
    temperature = 0.7, top_p = 0.8, top_k = 20,
    streamer = TextStreamer(tokenizer, skip_prompt = True),
)


# <a name="Save"></a>
# ### Saving, loading finetuned models
# To save the final model as LoRA adapters, either use Hugging Face's `push_to_hub` for an online save or
# `save_pretrained` for a local save.
# 
# **[NOTE]** This ONLY saves the LoRA adapters, and not the full model. To save to 16bit or GGUF, scroll down.

# In[ ]:


model.save_pretrained("qwen_lora")  # Local saving
tokenizer.save_pretrained("qwen_lora")
# model.push_to_hub("HF_ACCOUNT/qwen_lora") # Online saving
# tokenizer.push_to_hub("HF_ACCOUNT/qwen_lora") # Online saving


# ### Saving to float16
# 
# Set `if False` to `if True` to merge the LoRA adapters into a 16-bit model. The packed GGUF weights are dequantized
# for the merge, so the result is about 70 GB on disk: this needs a machine with that much disk and RAM, not a free
# Colab.

# In[ ]:


if False: # Change to True to save finetune!
    model.save_pretrained_merged("qwen_finetune_16bit", tokenizer, save_method = "merged_16bit")

if False: # Change to True to upload finetune
    model.push_to_hub_merged(
        "HF_ACCOUNT/qwen_finetune_16bit", tokenizer,
        save_method = "merged_16bit", token = "YOUR_HF_TOKEN",
    )


# ### GGUF / llama.cpp Conversion
# 
# `save_method = "lora"` exports just the adapters as a small llama.cpp LoRA GGUF, which you load next to the same
# `UD-Q3_K_XL` file with llama.cpp's `--lora`. That works on a free Colab. A full re-quantized GGUF
# (`quantization_method = "q4_k_m"`) dequantizes all 35B weights first and needs a large machine.

# In[ ]:


if False: # Change to True to export the LoRA as a llama.cpp adapter GGUF
    model.save_pretrained_gguf("qwen_finetune", tokenizer, save_method = "lora")

if False: # Change to True to save a full GGUF (needs about 70 GB of RAM and disk)
    model.save_pretrained_gguf("qwen_finetune", tokenizer, quantization_method = "q4_k_m")

if False: # Change to True to upload the GGUF
    model.push_to_hub_gguf(
        "HF_ACCOUNT/qwen_finetune", tokenizer,
        quantization_method = "q4_k_m", token = "YOUR_HF_TOKEN",
    )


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
