#!/usr/bin/env python
# coding: utf-8

# To run this notebook, select **GPU T4 x2** on Kaggle or an **A100** on Colab and run all cells.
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
# get_ipython().run_cell_magic('capture', '', 'import os\n\n!pip install --upgrade -qqq uv\ntry: import numpy, PIL; _numpy = f\'numpy=={numpy.__version__}\'; _pil = f\'pillow=={PIL.__version__}\'\nexcept: _numpy = "numpy"; _pil = "pillow"\n# Pin Kaggle\'s torch and torchvision: upgrading them pulls a CUDA 13.0 torch onto\n# Kaggle\'s CUDA 12.8 torchaudio, which then refuses to import. Pin the base version,\n# since the local +cu128 label does not exist on the index.\ntry:\n    import torch, torchvision\n    _torch = f\'torch=={torch.__version__.split("+")[0]}\'\n    _tv = f\'torchvision=={torchvision.__version__.split("+")[0]}\'\nexcept Exception:\n    _torch, _tv = "torch", "torchvision"\n!uv pip install -qqq {_numpy} {_pil} {_torch} {_tv} bitsandbytes xformers unsloth\n!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"\n!uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0"\n!uv pip install -qqq transformers==5.15.0\n!uv pip install -qqq --no-deps trl==1.9.2\n!uv pip install -qqq --no-deps --force-reinstall "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"\n')
# 
# 
# # ### Which repo to load
# # 
# # We use [Muse Glimmer 1.5 30B in 4-bit](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit) for QLoRA. The [BF16 checkpoint](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B) is available for higher-memory machines.
# 
# # ### Unsloth
# 
# Train a conversational adapter on FineTome while keeping the vision tower frozen.
# 
# The quantized model is about 21 GiB. A single T4 cannot hold it. On Kaggle, Unsloth splits one model across both GPUs. Enable Internet access so the notebook can download the model and data.

# In[ ]:


import os
from unsloth import FastModel
import torch

on_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working")
if on_kaggle and torch.cuda.device_count() != 2:
    raise RuntimeError("Select GPU T4 x2 in Kaggle settings and restart the session.")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))

max_seq_length = 1024

model, tokenizer = FastModel.from_pretrained(
    model_name     = "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit",
    max_seq_length = max_seq_length,
)

decoder_devices = {
    p.device for name, p in model.named_parameters() if "language_model.layers." in name
}
print("Decoder devices", decoder_devices)
if on_kaggle and decoder_devices != {torch.device("cuda:0"), torch.device("cuda:1")}:
    raise RuntimeError("Expected the decoder to be split across both Kaggle GPUs.")
reasoning_effort = "low"


# We now add LoRA adapters so we only need to update a small amount of parameters!
# 
# Muse Glimmer has a vision tower, but this notebook is a text conversational finetune, so we leave the
# vision layers frozen.

# In[ ]:


model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False, # Turn off for just text!
    finetune_language_layers   = True,  # Should leave on!
    finetune_attention_modules = True,  # Attention good for GRPO
    finetune_mlp_modules       = True,  # Should leave on always!

    r = 8,           # Larger = higher accuracy, but might overfit
    lora_alpha = 8,  # Recommended alpha == r at least
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth", # 30% less VRAM, fits 2x larger batch sizes
    random_state = 3407,
)


# <a name="Data"></a>
# ### Data Prep
# 
# We use [FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k) and render each conversation with Muse Glimmer 1.5's ATEM template. The final reply starts with `<|start|>assistant to=user<|message|>` and ends with `<|eot|>`.

# In[ ]:


from datasets import load_dataset
dataset = load_dataset("mlabonne/FineTome-100k", split = "train[:3000]")


# We now use `standardize_sharegpt` to convert ShareGPT style datasets into HuggingFace's generic
# format. This changes the dataset from looking like:
# ```
# {"from": "system", "value": "You are an assistant"}
# {"from": "human", "value": "What is 2+2?"}
# {"from": "gpt", "value": "It's 4."}
# ```
# to
# ```
# {"role": "system", "content": "You are an assistant"}
# {"role": "user", "content": "What is 2+2?"}
# {"role": "assistant", "content": "It's 4."}
# ```

# In[ ]:


from unsloth.chat_templates import standardize_sharegpt
dataset = standardize_sharegpt(dataset)


# Let's see how row 100 looks like!

# In[ ]:


dataset[100]["conversations"]


# Muse Glimmer ships its own ATEM chat template, so we apply the tokenizer's template directly instead of
# calling `get_chat_template`. We strip the leading `<|begin_of_text|>` with `removeprefix`, because
# the tokenizer adds one itself at tokenization time and the model expects exactly one.

# In[ ]:


text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

def formatting_prompts_func(examples):
    texts = [
        text_tokenizer.apply_chat_template(
            convo, tokenize = False, add_generation_prompt = False,
            reasoning_effort = reasoning_effort,
        ).removeprefix(text_tokenizer.bos_token)
        for convo in examples["conversations"]
    ]
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched = True, remove_columns = dataset.column_names)
# Keep the complete assistant response when truncation would cut it off.
dataset = dataset.filter(lambda row: len(text_tokenizer(row["text"])["input_ids"]) <= max_seq_length)


# Inspect a rendered conversation before training.

# In[ ]:


dataset[100]["text"]


# <a name="Train"></a>
# ### Train the model
# 
# We train for 60 steps with gradient accumulation and `loss_type = "nll"`. To train for one epoch instead, set `num_train_epochs = 1` and `max_steps = -1`.

# ### Reasoning effort
# 
# Muse Glimmer 1.5 accepts `low`, `medium`, `high` and `xhigh`. We use `low` here. The template converts this setting to a number in the system message.

# In[ ]:


messages = [{"role": "user", "content": "What is 2 + 2? Reply with just the number."}]
text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True,
    tokenize = False,
    reasoning_effort = reasoning_effort,
)
print([line for line in text.splitlines() if "Reasoning strength" in line])


# In[ ]:


from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model = model,
    processing_class = text_tokenizer,
    train_dataset = dataset,
    eval_dataset = None, # Can set up evaluation!
    args = SFTConfig(
        dataset_text_field = "text",
        eos_token = "<|eot|>",
        max_length = max_seq_length,
        loss_type = "nll", # Gradient accumulation invariant, see the note above
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4, # Use GA to mimic batch size!
        warmup_steps = 5,
        # num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 60,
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


# We use `train_on_responses_only` with the ATEM markers. FineTome contains assistant replies, so we supervise only the text after the `to=user` marker and the end of the reply.

# In[ ]:


from unsloth.chat_templates import train_on_responses_only

muse_glimmer_atem_kwargs = dict(
    instruction_part = "<|start|>user<|message|>",
    response_part    = "<|start|>assistant to=user<|message|>",
)

trainer = train_on_responses_only(trainer, **muse_glimmer_atem_kwargs)


# Let's verify masking the instruction part is done! Let's print the 100th row again.

# In[ ]:


tokenizer.decode(trainer.train_dataset[100]["input_ids"])


# Now let's print the masked out example - you should see only the answer is present.
# 
# Muse Glimmer is a vision capable model, so `FastModel` hands back a `MuseGlimmerProcessor` rather than a bare
# tokenizer. Calling it with a single positional argument would be read as an image, so reach for the
# inner text tokenizer when you want to tokenize a plain string.

# In[ ]:


text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
space = text_tokenizer(" ", add_special_tokens = False).input_ids[0]
assert any(label != -100 for label in trainer.train_dataset[100]["labels"])
text_tokenizer.decode([space if x == -100 else x for x in trainer.train_dataset[100]["labels"]])


# On a single GPU, Unsloth may offload the input embedding to CPU memory. The callback preserves that choice when training starts and leaves multi-GPU placement alone.

# In[ ]:


from transformers import TrainerCallback

class KeepEmbeddingOffloaded(TrainerCallback):
    # The trainer places the model on the accelerator at train() time, which undoes
    # offload_embedding. Put the input embedding back on the CPU once, after that has happened.
    def on_train_begin(self, args, state, control, **kwargs):
        embed_tokens = kwargs["model"].get_input_embeddings()
        # Skip when accelerate owns placement: the embedding then carries a dispatch
        # hook, which is why the loader declined the offload. hf_device_map cannot be
        # the test, since a single-GPU load is device_map = "sequential" -> {"": 0}.
        hook = getattr(embed_tokens, "_hf_hook", None)
        if getattr(hook, "execution_device", None) is not None:
            return control
        # Only when Unsloth offloaded it: the loader keeps the embedding on the GPU when memory
        # allows, and then installs no hooks, so moving it would split the forward across devices.
        model = kwargs["model"]
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if not getattr(base, "_unsloth_embedding_offloaded", False):
            return control
        if embed_tokens.weight.device.type != "cpu":
            embed_tokens.to("cpu")
            torch.cuda.empty_cache()
        return control

trainer.add_callback(KeepEmbeddingOffloaded())


# In[ ]:


for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
    print(f"GPU {i} before training: {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB allocated")


# # Let's train the model!
# 
# To resume a training run, set `trainer.train(resume_from_checkpoint = True)`

# In[ ]:


trainer_stats = trainer.train()
assert torch.isfinite(torch.tensor(trainer_stats.training_loss)), "Non-finite training loss"
b_matrices = [p for name, p in model.named_parameters() if "lora_B." in name]
assert b_matrices and all(torch.isfinite(p).all() for p in b_matrices)
assert any(torch.count_nonzero(p).item() for p in b_matrices), "No adapter updates"


# In[ ]:


print(f"Training time: {trainer_stats.metrics['train_runtime']:.1f} s")
for i in range(torch.cuda.device_count()):
    allocated = torch.cuda.max_memory_allocated(i) / 2**30
    reserved = torch.cuda.max_memory_reserved(i) / 2**30
    print(f"GPU {i} peak: {allocated:.2f} GiB allocated, {reserved:.2f} GiB reserved")


# Check the peak memory on each GPU before increasing the batch size or sequence length.

# <a name="Inference"></a>
# ### Inference
# 
# Use the same reasoning effort as in training. The user-facing answer follows the `to=user` marker.

# In[ ]:


messages = [
    {"role": "user", "content": "Continue the fibonacci sequence: 1, 1, 2, 3, 5, 8,"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
    reasoning_effort = reasoning_effort,
).to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens = 512, # Muse Glimmer thinks at length, so give it room to reach the answer
    temperature = 1.0, top_p = 0.95, top_k = 64,
)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens = False))


# You can also use a `TextStreamer` for continuous inference - so you can see the generation token by
# token, instead of waiting the whole time!

# In[ ]:


messages = [
    {"role": "user", "content": "Why is the sky blue?"},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
    reasoning_effort = reasoning_effort,
).to("cuda")

from transformers import TextStreamer
_ = model.generate(
    **inputs,
    max_new_tokens = 512, # Muse Glimmer thinks at length, so give it room to reach the answer
    temperature = 1.0, top_p = 0.95, top_k = 64,
    streamer = TextStreamer(tokenizer, skip_prompt = True, skip_special_tokens = False),
)


# <a name="Save"></a>
# ### Saving, loading finetuned models
# To save the final model as LoRA adapters, either use Hugging Face's `push_to_hub` for an online
# save or `save_pretrained` for a local save.
# 
# **[NOTE]** This ONLY saves the LoRA adapters, and not the full model. To save to 16bit, scroll
# down!

# In[ ]:


adapter_dir = "muse_glimmer_1_5_conversational_lora"
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
# model.push_to_hub("HF_ACCOUNT/muse_glimmer_lora") # Online saving
# tokenizer.push_to_hub("HF_ACCOUNT/muse_glimmer_lora") # Online saving


# To test the saved adapter without loading a second copy of the base model, set `reload_adapter` to `True` once. The adapter loads under a new name on the existing model.

# In[ ]:


reload_adapter = False
if reload_adapter:
    model.load_adapter(adapter_dir, adapter_name = "reloaded")
    model.set_adapter("reloaded")

messages = [
    {"role": "user", "content": "Describe a tall tower in the capital of France."},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must add for generation
    return_tensors = "pt",
    tokenize = True,
    return_dict = True,
    reasoning_effort = reasoning_effort,
).to("cuda")

from transformers import TextStreamer
_ = model.generate(
    **inputs,
    max_new_tokens = 512, # Muse Glimmer thinks at length, so give it room to reach the answer
    temperature = 1.0, top_p = 0.95, top_k = 64,
    streamer = TextStreamer(tokenizer, skip_prompt = True, skip_special_tokens = False),
)


# ### Saving to 16-bit
# 
# Merging the adapter needs the BF16 base weights and about 60 GB for the merged checkpoint. Leave this disabled on Kaggle.

# In[ ]:


if False: # Change to True to save finetune!
    model.config._name_or_path = "unsloth/Muse-Glimmer-1.5-30B"
    model.save_pretrained_merged("muse-glimmer-finetune", tokenizer)


# If you want to upload / push to your Hugging Face account, set `if False` to `if True` and add your
# upload location. Keep the repository private if the weights are not yours to share.

# In[ ]:


if False: # Change to True to upload finetune
    model.config._name_or_path = "unsloth/Muse-Glimmer-1.5-30B"
    model.push_to_hub_merged(
        "HF_ACCOUNT/muse-glimmer-finetune", tokenizer,
        private = True,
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
