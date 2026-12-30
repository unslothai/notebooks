#!/usr/bin/env python
# coding: utf-8

# To run this, press "*Runtime*" and press "*Run all*" on your L4 Google Colab Pro instance!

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
# get_ipython().run_cell_magic('capture', '', 'import os, re\nif "COLAB_" not in "".join(os.environ.keys()):\n    !pip install unsloth  # Do this in local & cloud setups\nelse:\n    !pip install "sentencepiece<0.2.3" protobuf "datasets>=4.7.0,<5.0.0" "huggingface_hub>=0.34.0" hf_transfer\n    !pip install --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth\n    !unsloth install-kernels\n    !pip install --no-deps --upgrade "torchao>=0.16.0"\n!pip install transformers==5.27.0\n!pip install --no-deps trl==1.15.0\n!pip install --no-deps --force-reinstall "unsloth @ git+https://github.com/unslothai/unsloth" "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo"\n')
# 
# 
# # ### Unsloth
# 
# `FastModel` supports loading nearly any model now! This includes Vision and Text models!

# ### Training a 35B MoE in FP8 on an L4
# 
# Here we train LoRA adapters on Qwen4-35B-A3B, a 35B-parameter MoE (3B active parameters per token), in FP8.
# 
# We load the prequantized `unsloth/Qwen4-35B-A3B-FP8` checkpoint with `load_in_4bit = False` (60 GB instead of 114 GB for 16-bit)
# and run the frozen weights' matrix multiplies in FP8. FP8 needs an Ada, Hopper or Blackwell GPU (L4, RTX 40 / 50 series,
# RTX PRO 6000, H100, B200); here we use a Colab **L4** (24 GB). `offload_layers = "auto"` keeps as many decoder layers on
# the GPU as fit and streams the rest from host RAM in each step, so the 60 GB of weights train on a 24 GB GPU.
# 
# Only the LoRA adapters train; the FP8 weights stay frozen.
# 
# Other ways to train Qwen4 (35B A3B), each with its own notebook:
# 
# | Runtime | Notebook |
# |---|---|
# | Colab L4 (24 GB) | this one, FP8; also NF4 |
# | Colab G4 (RTX PRO 6000, 96 GB) or A100 80 GB High-RAM | BF16 |
# | Free Colab T4 / Kaggle T4 | GGUF `UD-IQ1_S`, `UD-IQ2_XXS`, `UD-Q2_K_XL` |
# | Colab T4 High-RAM / Kaggle T4 | GGUF `UD-Q3_K_XL`, `UD-Q4_K_XL` |

# In[ ]:


import os
os.environ["UNSLOTH_FP16_INIT_SCALE"] = "8192" # fp16 GPUs (T4): start the loss scale lower so the first steps do not overflow
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # offload_layers streams the layers on one GPU

from unsloth import FastLanguageModel
import torch

max_seq_length = 2048 # Qwen4 goes to 1048576

# offload_layers = "auto" (off by default outside GGUF loads) keeps the layers that fit on the GPU and streams the rest
# from host RAM, or from disk when RAM is short; Qwen4's n-gram embedding table goes to the GPU, RAM or disk the same way.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "unsloth/Qwen4-35B-A3B-FP8", # Prequantized block FP8 checkpoint
    load_in_4bit   = False,  # Keep the FP8 weights (no 4-bit quantization)
    offload_layers = "auto", # Stream the layers that do not fit the GPU from host RAM
    max_seq_length = max_seq_length,
)
print(f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB of weights on the GPU")


# We now add LoRA adapters so we only need to update a small amount of parameters. They go on the attention and
# the gated delta net (`in_proj_qkv`, `in_proj_z`, `out_proj`) of every layer, about 14M trainable parameters.
# 
# We leave out `gate_proj`, `up_proj` and `down_proj`: on this MoE they would put adapters on all 256 experts of every
# layer (about 0.9B parameters). Add them for more capacity if you have the memory.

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


# The tokenizer carries Qwen4's own chat template, so we apply it directly. It renders ChatML:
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


# The memory stats above show the peak GPU memory and host RAM of the run. Training only the attention and gated
# delta net adapters keeps the activations small; adding the expert adapters raises the peak by several GB.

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
# Set `if False` to `if True` to merge the LoRA adapters into a 16-bit model. The result is about 70 GB on disk.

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
# `save_method = "lora"` exports just the adapters as a small llama.cpp LoRA GGUF, which you load next to a Qwen4 GGUF
# with llama.cpp's `--lora`. A full GGUF (`quantization_method = "q4_k_m"`) merges all 35B weights first and needs about
# 70 GB of RAM and disk.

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
