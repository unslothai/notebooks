#!/usr/bin/env python
# coding: utf-8

# To run this notebook, select **GPU T4 x2** on Kaggle or an **A100** on Colab and run all cells.
# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/blob/main/images/Discord button.png?raw=true" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a> Join Discord if you need help + star us on <a href="https://github.com/unslothai/unsloth">Github</a>
# </div>
# 
# To install Unsloth on your local device, follow [our guide](https://unsloth.ai/docs/get-started/install). This notebook is licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
# 
# You will learn how to do [data prep](#Data), how to [train](#Train), how to [run the model](#Inference), and how to save it.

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
# get_ipython().run_cell_magic('capture', '', 'import os\n\n!pip install --upgrade -qqq uv\ntry: import numpy, PIL; _numpy = f\'numpy=={numpy.__version__}\'; _pil = f\'pillow=={PIL.__version__}\'\nexcept: _numpy = "numpy"; _pil = "pillow"\n# Pin Kaggle\'s torch and torchvision: upgrading them pulls a CUDA 13.0 torch onto\n# Kaggle\'s CUDA 12.8 torchaudio, which then refuses to import. Pin the base version,\n# since the local +cu128 label does not exist on the index.\ntry:\n    import torch, torchvision\n    _torch = f\'torch=={torch.__version__.split("+")[0]}\'\n    _tv = f\'torchvision=={torchvision.__version__.split("+")[0]}\'\nexcept Exception:\n    _torch, _tv = "torch", "torchvision"\n!uv pip install -qqq {_numpy} {_pil} {_torch} {_tv} bitsandbytes xformers unsloth\n!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"\n!uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0"\n!uv pip install -qqq https://github.com/huggingface/transformers/archive/db29288bb61f29535a855fa8611cf7c6d4b2c74e.zip\n!uv pip install -qqq --no-deps trl==1.9.2\n!uv pip install -qqq --no-deps --force-reinstall "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"\nimport importlib.metadata as _md\ntry: _tv = tuple(int(x) for x in _md.version("torch").split("+")[0].split(".")[:2])\nexcept Exception: _tv = (2, 11)\n_torchcodec = {(2, 11): "torchcodec>=0.11.0", (2, 10): "torchcodec==0.10.*", (2, 9): "torchcodec==0.9.*", (2, 8): "torchcodec==0.7.*", (2, 7): "torchcodec==0.5.*"}.get(_tv, "torchcodec>=0.12.0" if _tv >= (2, 12) else "torchcodec")\n!pip install "{_torchcodec}"\n')
# 
# 
# # ### Which repo to load
# # 
# # We use [Muse Glimmer 1.5 30B in 4-bit](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit) for QLoRA. The [BF16 checkpoint](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B) is available for higher-memory machines.
# 
# # ### Unsloth
# 
# Train an adapter to describe short videos and still images in the same run.
# 
# The quantized model is about 21 GiB. A single T4 cannot hold it. On Kaggle, Unsloth splits one model across both GPUs. Enable Internet access so the notebook can download the model and data.

# In[ ]:


import os
# T4 vision gradients can overflow the default FP16 loss scale on the first steps.
os.environ.setdefault("UNSLOTH_FP16_INIT_SCALE", "1024")
from unsloth import FastModel
import torch

on_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working")
if on_kaggle and torch.cuda.device_count() != 2:
    raise RuntimeError("Select GPU T4 x2 in Kaggle settings and restart the session.")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))

max_seq_length = 2048

model, processor = FastModel.from_pretrained(
    model_name     = "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit",
    max_seq_length = max_seq_length,
)
print(type(model).__name__, type(processor).__name__)

decoder_devices = {
    p.device for name, p in model.named_parameters() if "language_model.layers." in name
}
print("Decoder devices", decoder_devices)
if on_kaggle and decoder_devices != {torch.device("cuda:0"), torch.device("cuda:1")}:
    raise RuntimeError("Expected the decoder to be split across both Kaggle GPUs.")
reasoning_effort = "low"
processor.image_processor.max_image_tokens = 512


# The processor handles images and video. Muse Glimmer 1.5 uses IJ position encoding and compresses video features by a factor of four. We cap image tokens at 512 to leave space for the prompt and caption.

# In[ ]:


print("image token", processor.image_token, processor.image_token_id)
print("video token", processor.video_token, processor.video_token_id)
if not getattr(model.model.vision_tower.patch_embedder, "use_ij_pos_encoding", False):
    raise RuntimeError("Run the pinned Transformers install and restart the kernel for Muse 1.5 image positions.")

video_processor = processor.video_processor
assert video_processor.video_compression_ratio == 4
video_processor.num_frames = 8
video_processor.fps = 1.0
video_processor.max_video_frame_tokens = 128


# We now add LoRA adapters. Both the vision tower and the language model are trained, since the
# video path runs through the same tower as still images.

# In[ ]:


vision_tower = model.model.vision_tower
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = True,  # The video frames go through this tower too
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,

    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)
model.print_trainable_parameters()

# The final vision MLP exceeds FP16 range before the post-layer norm.
def protect_vision_output(tower):
    projection = tower.layers[-1].mlp.fc2
    if projection.weight.dtype != torch.float16:
        return
    project = projection.float().forward

    def project_fp32(x):
        with torch.autocast("cuda", enabled = False):
            return project(x.float())

    projection.forward = project_fp32
    tower.ln_post.float().register_forward_hook(lambda module, args, output: output.half())

protect_vision_output(vision_tower)


# <a name="Data"></a>
# ### Data Prep
# 
# We use 64 clips from the [MSR-VTT training split](https://huggingface.co/datasets/VLM2Vec/MSR-VTT) ([Xu et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Xu_MSR-VTT_A_Large_CVPR_2016_paper.html)). Each clip has several English captions. We download only the MP4s in our sample and reserve the last clip for evaluation.

# In[ ]:


import json
from huggingface_hub import hf_hub_download
from pathlib import Path

def download(filename):
    return hf_hub_download(
        "VLM2Vec/MSR-VTT", filename, repo_type = "dataset",
        revision = "947b139d0c591235a3f311e45a31a88461bad0d2",
    )

annotations = Path(download("msrvtt_train_7k.json"))
dataset = json.loads(annotations.read_text(encoding = "utf-8"))[:64]
for row in dataset:
    row["path"] = download("raw_videos/" + row["video"])


# In[ ]:


print(dataset[0]["video"])
print(dataset[0]["caption"][:3])


# We use the first caption for each clip and ask for a short description. For half the clips we also use the middle frame as an image with the same caption.

# In[ ]:


from torchcodec.decoders import VideoDecoder
from PIL import Image

VIDEO_INSTRUCTION = "Describe what happens in this video."
IMAGE_INSTRUCTION = "Describe what you see in this image."

def caption_of(row):
    return row["caption"][0]

def middle_frame(path):
    decoder = VideoDecoder(path)
    frame = decoder[len(decoder) // 2]           # uint8, channels first
    return Image.fromarray(frame.permute(1, 2, 0).numpy())

def video_example(row):
    return {"messages": [
        {"role": "user", "content": [
            {"type": "video", "video": row["path"]},
            {"type": "text",  "text": VIDEO_INSTRUCTION},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": caption_of(row)}]},
    ]}

def image_example(row):
    return {"messages": [
        {"role": "user", "content": [
            {"type": "image", "image": middle_frame(row["path"])},
            {"type": "text",  "text": IMAGE_INSTRUCTION},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": caption_of(row)}]},
    ]}


# In[ ]:


import random

# Hold one clip back so the inference cells run on something the model has not seen.
test_row = dataset[len(dataset) - 1]
train_rows = [dataset[i] for i in range(len(dataset) - 1)]

train_dataset = [{**r, "use_frame": False} for r in train_rows]
train_dataset += [{**r, "use_frame": True} for r in train_rows[:len(train_rows) // 2]]
random.Random(3407).shuffle(train_dataset)

# The collator calls this on each batch during training, so no decoded frame stays in memory.
def convert_to_conversation(row):
    return image_example(row) if row["use_frame"] else video_example(row)

print(len(train_dataset), "examples")
print(caption_of(test_row))


# Muse Glimmer uses ATEM, not ChatML and not the Llama format. Turns render as
# `<|start|>{role}<|message|>...<|eot|>`, and the assistant addresses a recipient: `to=self` for its
# private reasoning, closed with `<|eom|>`, then `to=user` for the answer.
# 
# Media is a single placeholder in the template, and `MuseGlimmerProcessor` expands it once it sees the
# real pixels. A video expands into `<|vid_start|>`, then per frame group a `Time: Xs` stamp
# followed by `<|video|>` tokens, separated by `<|vid_frame_separator|>` and closed with
# `<|vid_end|>`. Let us look at both.

# In[ ]:


video_text = processor.apply_chat_template(
    convert_to_conversation(train_dataset[0])["messages"], tokenize = False, reasoning_effort = reasoning_effort, add_generation_prompt = False,
)
print(video_text)


# ### Preserve video timestamps
# 
# Pass the file paths to the Muse processor so it can read the original frame rate and sample up to eight frames per clip. The collator handles image resizing and masks the user prompt.

# In[ ]:


from unsloth.trainer import UnslothVisionDataCollator
from unsloth_zoo.vision_utils import fetch_image

class MuseGlimmerVisionDataCollator(UnslothVisionDataCollator):
    def _extract_images_videos_for_example(self, example, messages):
        images, videos = [], []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, (list, tuple)):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image" and part.get("image") is not None:
                    images.append(fetch_image(part, size_factor = self.patch_size * 2))
                elif part.get("type") == "video" and part.get("video") is not None:
                    videos.append(part["video"])   # decoded by MuseGlimmerVideoProcessor
        return images, videos, {"fps": []}


# <a name="Train"></a>
# ### Train the model
# 
# We train for 30 steps with gradient accumulation and `loss_type = "nll"`. To train for one epoch instead, set `num_train_epochs = 1` and `max_steps = -1`.

# ### Reasoning effort
# 
# Muse Glimmer 1.5 accepts `low`, `medium`, `high` and `xhigh`. We use `low` here. The template converts this setting to a number in the system message.

# In[ ]:


messages = [{"role": "user", "content": "What is 2 + 2? Reply with just the number."}]
text = processor.tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True,
    tokenize = False,
    reasoning_effort = reasoning_effort,
)
print([line for line in text.splitlines() if "Reasoning strength" in line])


# In[ ]:


from trl import SFTTrainer, SFTConfig

instruction_part = "<|start|>user<|message|>"
response_part    = "<|start|>assistant to=user<|message|>"

collator = MuseGlimmerVisionDataCollator(
    model, processor,
    formatting_func = convert_to_conversation,
    max_seq_length = max_seq_length,
    chat_template_kwargs = {"reasoning_effort": reasoning_effort},
    train_on_responses_only = True,
    instruction_part = instruction_part,
    response_part    = response_part,
)

trainer = SFTTrainer(
    model = model,
    train_dataset = train_dataset,
    processing_class = processor.tokenizer,
    data_collator = collator,
    args = SFTConfig(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 30,
        # num_train_epochs = 1, # Set this instead of max_steps for a full run
        learning_rate = 2e-4,
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",

        # Keeps the loss invariant to gradient accumulation on this model class.
        loss_type = "nll",

        # You MUST put the below items for vision finetuning:
        remove_unused_columns = False,
        dataset_text_field = "",
        dataset_kwargs = {"skip_prepare_dataset": True},
        max_length = max_seq_length,
    ),
)


# Check that the video expands with real timestamps and that only the answer is trained on:

# In[ ]:


import re

video_batch = collator([{**train_rows[0], "use_frame": False}])
image_batch = collator([{**train_rows[0], "use_frame": True}])

for name, batch in (("video", video_batch), ("image", image_batch)):
    ids = batch["input_ids"][0].tolist()
    print(name, "sequence length", len(ids),
          "| video tokens", ids.count(processor.video_token_id),
          "| image tokens", ids.count(processor.image_token_id))
    print("  grid:", batch.get("video_grid_thw", batch.get("image_grid_thw")).tolist())
    print("  timestamps:", re.findall(r"Time: [\d.]+s", processor.tokenizer.decode(ids)))
    labels = batch["labels"][0]
    print("  trained tokens:", int((labels != -100).sum()), "of", labels.numel())
    print("  trained text:",
          processor.tokenizer.decode([t for t in labels.tolist() if t != -100])[:160])
    tokens = processor.video_token_id if name == "video" else processor.image_token_id
    grid = batch[name + "_grid_thw"][0]
    compression = video_processor.video_compression_ratio if name == "video" else 1
    assert ids.count(tokens) == int(grid.prod()) // (processor.image_processor.merge_size ** 2 * compression)
    assert len(ids) <= max_seq_length and (labels != -100).any()


# In[ ]:


for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
    print(f"GPU {i} before training: {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB allocated")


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


# <a name="Inference"></a>
# ### Inference on a video
# 
# `add_generation_prompt = True` ends the prompt at `<|start|>assistant`, which leaves the recipient
# open, so the model usually opens its private `to=self` reasoning channel first. Appending
# ` to=user<|message|>` pins it to the answer channel, which is what we trained.

# In[ ]:


from transformers import DynamicCache, TextStreamer

def muse_glimmer_prompt(messages, answer_directly = True):
    text = processor.apply_chat_template(
        messages, add_generation_prompt = True, tokenize = False, reasoning_effort = reasoning_effort,
    )
    return text + " to=user<|message|>" if answer_directly else text

messages = [
    {"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": VIDEO_INSTRUCTION},
    ]},
]
inputs = processor(
    text = [muse_glimmer_prompt(messages)],
    videos = [[test_row["path"]]],
    add_special_tokens = False,
    return_tensors = "pt",
).to("cuda")

streamer = TextStreamer(processor.tokenizer, skip_prompt = True)
_ = model.generate(**inputs, streamer = streamer, max_new_tokens = 256,
                   use_cache = True, cache = DynamicCache(config = model.config.get_text_config()), do_sample = False)

print("\nReference caption:", caption_of(test_row))


# ### Inference on a still image

# In[ ]:


from IPython.display import display

test_frame = middle_frame(test_row["path"])
display(test_frame)

messages = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": IMAGE_INSTRUCTION},
    ]},
]
inputs = processor(
    text = [muse_glimmer_prompt(messages)],
    images = [[test_frame]],
    add_special_tokens = False,
    return_tensors = "pt",
).to("cuda")

streamer = TextStreamer(processor.tokenizer, skip_prompt = True)
_ = model.generate(**inputs, streamer = streamer, max_new_tokens = 256,
                   use_cache = True, cache = DynamicCache(config = model.config.get_text_config()), do_sample = False)


# <a name="Save"></a>
# ### Saving, loading finetuned models
# To save the adapters, use `save_pretrained` for a local save or `push_to_hub` for an online save.
# 
# **Note:** this saves only the LoRA adapters, not the full model. For the merged 16-bit model,
# scroll down.

# In[ ]:


adapter_dir = "muse_glimmer_1_5_multimodal_lora"
model.save_pretrained(adapter_dir)
processor.save_pretrained(adapter_dir)
# model.push_to_hub("your_name/muse_glimmer_lora", private = True)
# processor.push_to_hub("your_name/muse_glimmer_lora", private = True)


# To test the saved adapter without loading a second copy of the base model, set `reload_adapter` to `True` once. The adapter loads under a new name on the existing model.

# In[ ]:


reload_adapter = False
if reload_adapter:
    model.load_adapter(adapter_dir, adapter_name = "reloaded")
    model.set_adapter("reloaded")


# ### Saving to 16-bit
# 
# The optional merge requires the BF16 base model and about 60 GB of disk space for the merged weights. Leave it disabled on Kaggle.

# In[ ]:


if False:
    model.config._name_or_path = "unsloth/Muse-Glimmer-1.5-30B"
    model.save_pretrained_merged("muse_glimmer_1_5_multimodal_finetune", processor)

if False:
    model.config._name_or_path = "unsloth/Muse-Glimmer-1.5-30B"
    model.push_to_hub_merged("your_name/muse_glimmer_1_5_multimodal_finetune", processor, private = True)


# And we are done. If you have any questions on Unsloth, we have a
# [Discord](https://discord.gg/unsloth) channel.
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
#   Join Discord if you need help + star us on <a href="https://github.com/unslothai/unsloth">Github</a>
# </div>
# 
#   This notebook and all Unsloth notebooks are licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme).
