#!/usr/bin/env python
# coding: utf-8

# <div class="align-center">
# <a href="https://unsloth.ai/"><img src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="115"></a>
# <a href="https://discord.gg/unsloth"><img src="https://github.com/unslothai/unsloth/blob/main/images/Discord button.png?raw=true" width="145"></a>
# <a href="https://unsloth.ai/docs/"><img src="https://github.com/unslothai/unsloth/blob/main/images/documentation%20green%20button.png?raw=true" width="125"></a>
# </div>
# 
# You will learn how to do [data prep](#Data), how to [train](#Train), how to [run the model](#Inference), and how to save it.

# ## Train Muse Glimmer 1.5 (30B) to solve Sudoku with GRPO
# 
# On Kaggle, enable Internet and choose **GPU T4 ×2**. The two cards hold one copy of the [4-bit model](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit). You can also use a single A100 with at least 40 GB.
# 
# We'll generate puzzles, check the answer against the original clues and all 27 Sudoku constraints, then compare held-out predictions before and after training. To try the original DeepScaleR math task instead, change `TASK` below.

# # ### Installation
# 
# # In[ ]:
# 
# 
# get_ipython().run_cell_magic('capture', '', 'import os\n\n!pip install --upgrade -qqq uv\ntry: import numpy, PIL; _numpy = f\'numpy=={numpy.__version__}\'; _pil = f\'pillow=={PIL.__version__}\'\nexcept: _numpy = "numpy"; _pil = "pillow"\n# Pin Kaggle\'s torch and torchvision: upgrading them pulls a CUDA 13.0 torch onto\n# Kaggle\'s CUDA 12.8 torchaudio, which then refuses to import. Pin the base version,\n# since the local +cu128 label does not exist on the index.\ntry:\n    import torch, torchvision\n    _torch = f\'torch=={torch.__version__.split("+")[0]}\'\n    _tv = f\'torchvision=={torchvision.__version__.split("+")[0]}\'\nexcept Exception:\n    _torch, _tv = "torch", "torchvision"\n!uv pip install -qqq {_numpy} {_pil} {_torch} {_tv} bitsandbytes xformers unsloth\n!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"\n!uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0"\n!uv pip install -qqq transformers==5.15.0\n!uv pip install -qqq --no-deps trl==1.9.2\n!uv pip install -qqq --no-deps --force-reinstall "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"\n')


# ### Load Muse Glimmer 1.5
# 
# The output head scores 202,048 tokens. On two T4s we limit each log-softmax chunk to 128 rows and reserve space on the head's GPU for both completions during backward. Set the chunk size before importing Unsloth.

# In[ ]:


import os
os.environ["UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK"] = "128"

from unsloth import FastModel
import torch

TASK = "sudoku"  # or "math"
MODEL_NAME = "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit"
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working")
n_gpus = torch.cuda.device_count()
if not n_gpus or (KAGGLE and n_gpus != 2):
    raise RuntimeError("Select GPU T4 x2 on Kaggle or use a large CUDA GPU elsewhere.")
for i in range(n_gpus):
    print(i, torch.cuda.get_device_name(i))

large = min(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)) >= 39 * 2**30
num_generations = 4 if large else 2
max_seq_length = 3072 if large else 1536
max_prompt_length = 384
max_completion_length = 192 if TASK == "sudoku" else max_seq_length - max_prompt_length

model, processor = FastModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = max_seq_length,
    device_map_planner_kwargs = {"retained_rows": num_generations * max_seq_length},
)
devices = {p.device for name, p in model.named_parameters() if "language_model.layers." in name}
print("Decoder placement:", devices)
if KAGGLE and devices != {torch.device("cuda:0"), torch.device("cuda:1")}:
    raise RuntimeError("Expected decoder layers split across both T4s. Restart with GPU T4 x2.")


# The tokenizer's default end-of-text token differs from the end of an assistant turn. Stop GRPO at `<|eot|>` so the model doesn't start another turn. Keep both stopping tokens for standalone generation.

# In[ ]:


tokenizer = getattr(processor, "tokenizer", processor)
model.generation_config.max_length = None  # Set only max_new_tokens for generation.
tokenizer.eos_token = "<|eot|>"
model.generation_config.eos_token_id = sorted({
    tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|end_of_text|>"),
})
print("Stop IDs:", model.generation_config.eos_token_id)


# ### Add LoRA adapters to the language layers
# 
# The puzzles contain text only, so we freeze the vision tower.

# In[ ]:


model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False,  # text only task, leave the vision tower frozen
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,

    r            = 8,
    lora_alpha   = 16,
    lora_dropout = 0,
    bias         = "none",
    use_gradient_checkpointing = "unsloth",  # Reduces memory usage
    random_state = 3407,
)


# <a name="Data"></a>
# ### Prepare the data
# 
# Shuffle the digits, rows and columns of a valid Sudoku solution, preserving the 3 × 3 boxes. Hide 16 to 32 cells. Some puzzles may admit multiple solutions, so we'll accept any valid completion. The reference grid is kept out of the prompt.

# In[ ]:


import random
import re
from datasets import Dataset, load_dataset

def sudoku(rng):
    def shuffled_groups():
        return [3 * g + i for g in rng.sample(range(3), 3) for i in rng.sample(range(3), 3)]

    rows, cols = shuffled_groups(), shuffled_groups()
    digits = rng.sample("123456789", 9)
    solution = "".join(digits[(3*r + r//3 + c) % 9] for r in rows for c in cols)
    blanks = rng.sample(range(81), rng.randint(16, 32))
    puzzle = "".join("0" if i in blanks else d for i, d in enumerate(solution))
    return {"problem": puzzle, "answer": solution}

number_pattern = re.compile(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
if TASK == "sudoku":
    instruction = (
        "Solve this Sudoku. Zeros are blanks. Preserve all clues. Use 1-9 once per row, "
        "column and 3x3 box. Replace every zero. Reply with the nine solved rows, digits only."
    )
    rng = random.Random(3407)
    data = Dataset.from_list([sudoku(rng) for _ in range(1024)])
else:
    assert TASK == "math"
    instruction = "Solve the math problem. Reply with a bare number without units or explanation."
    data = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split = "train")
    data = data.filter(lambda x: bool(number_pattern.fullmatch(str(x["answer"]).strip())))

def prepare(row):
    question = row["problem"]
    if TASK == "sudoku":
        question = "\n".join(" ".join(question[i:i+9]) for i in range(0, 81, 9))
    return {
        "prompt": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": question},
        ],
        "problem": row["problem"],
        "answer": str(row["answer"]).strip().replace(",", ""),
    }

data = data.map(prepare, remove_columns = data.column_names)
print(data[0]["prompt"][-1]["content"])


# Muse Glimmer 1.5 defaults to `xhigh` reasoning effort. Use `low` for both rendering and training to leave room for a complete answer. For Sudoku, start the reply channel in the prompt so the model can spend its 192 tokens on the grid. Math keeps the reasoning channel available. Filter long prompts before splitting off the evaluation set.

# In[ ]:


chat_kwargs = {"reasoning_effort": "low"}

reply_start = " to=user<|message|>" if TASK == "sudoku" else ""
chat_template = processor.chat_template
if reply_start:
    chat_template += "{%- if add_generation_prompt -%}{{- ' to=user<|message|>' -}}{%- endif -%}"

def render(messages):
    return processor.apply_chat_template(
        messages, chat_template = chat_template, tokenize = False, add_generation_prompt = True, **chat_kwargs,
    )

def prompt_length(messages):
    return len(tokenizer.encode(render(messages), add_special_tokens = False))

assert "Reasoning strength: 8." in render(data[0]["prompt"])
data = data.filter(lambda x: prompt_length(x["prompt"]) <= max_prompt_length)
split = data.train_test_split(test_size = 2, seed = 3407)
dataset, held_out = split["train"], split["test"]
print(len(dataset), "training examples,", max(map(prompt_length, held_out["prompt"])), "max held-out prompt tokens")
print(max_completion_length, "tokens per completion")


# ### Score the final answer
# 
# Decode the raw completion IDs with special tokens intact. A final answer starts on the `to=user` channel, either immediately after the prompt or following an intermediate message. Reject incomplete turns and multiple answers.
# 
# For Sudoku, changing a clue incurs a penalty. A grid that preserves every clue earns partial credit for each valid row, column and box, minus the fraction of blanks left unfilled. A complete solution earns 4 points.
# 
# For math, correct answers earn 4 points and up to 0.1 extra for a shorter solution. This helps when both rollouts solve the problem. Set `LENGTH_BONUS` to zero to turn it off. We track the solve rate before adding the bonus.

# In[ ]:


def final_answer(ids):
    text = tokenizer.decode(ids, skip_special_tokens = False)
    turns = ("<|start|>assistant" + reply_start + text).strip().split("<|eom|>")
    prefix = "<|start|>assistant to=user<|message|>"
    if any(prefix in part for part in turns[:-1]):
        return ""
    last = turns[-1].strip()
    if not last.startswith(prefix) or not last.endswith("<|eot|>"):
        return ""
    reply = last[len(prefix):-len("<|eot|>")].strip()
    return "" if "<|" in reply else reply

def sudoku_score(reply, puzzle):
    grid = "".join(reply.split())
    if not re.fullmatch(r"[0-9]{81}", grid):
        return -1.0
    changed = sum(p != "0" and p != d for p, d in zip(puzzle, grid))
    if changed:
        return -1.0 - changed / (81 - puzzle.count("0"))
    rows = [grid[i:i+9] for i in range(0, 81, 9)]
    cols = [grid[i::9] for i in range(9)]
    boxes = ["".join(row[c:c+3] for row in rows[r:r+3])
             for r in range(0, 9, 3) for c in range(0, 9, 3)]
    valid = sum("0" not in unit and len(set(unit)) == 9 for unit in rows + cols + boxes)
    return 4.0 if valid == 27 else valid / 27 - grid.count("0") / puzzle.count("0")

def score(reply, problem, answer):
    if TASK == "sudoku":
        return sudoku_score(reply, problem)
    if not number_pattern.fullmatch(reply):
        return -1.0
    return 4.0 if abs(float(reply.replace(",", "")) - float(answer)) < 1e-6 else -0.5

LENGTH_BONUS = 0.1

def reward(completion_ids, problem, answer, log_metric, **kwargs):
    replies = [final_answer(ids) for ids in completion_ids]
    scores = [score(*row) for row in zip(replies, problem, answer)]
    log_metric("reply_rate", sum(map(bool, replies)) / len(replies))
    log_metric("solved", scores.count(4.0) / len(scores))
    if TASK == "math":
        for i, ids in enumerate(completion_ids):
            if scores[i] == 4.0:
                scores[i] += LENGTH_BONUS * (1 - len(ids) / max_completion_length)
    return scores


# In[ ]:


example = dataset[0]
good = " to=user<|message|>" + example["answer"] + "<|eot|>"
ids = tokenizer.encode(good.removeprefix(reply_start), add_special_tokens = False)
assert score(final_answer(ids), example["problem"], example["answer"]) == 4.0
assert final_answer(ids[:-1]) == ""
if TASK == "sudoku":
    puzzle = example["problem"]
    i = puzzle.index("0")
    partial = puzzle[:i] + example["answer"][i] + puzzle[i+1:]
    assert sudoku_score(puzzle, puzzle) < 0
    assert sudoku_score(puzzle, puzzle) < sudoku_score(partial, puzzle) < 4
    assert sudoku_score("1" * 81, example["problem"]) < 0


# <a name="Inference"></a>
# ### Evaluate before training
# 
# Use greedy decoding for a repeatable comparison. The small held-out set is a quick check and won't establish a statistically meaningful accuracy improvement.

# In[ ]:


@torch.inference_mode()
def evaluate():
    solved = 0
    for row in held_out:
        inputs = tokenizer(render(row["prompt"]), add_special_tokens = False, return_tensors = "pt").to("cuda")
        output = model.generate(**inputs, max_new_tokens = max_completion_length, do_sample = False)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        reply = final_answer(ids)
        solved += score(reply, row["problem"], row["answer"]) == 4.0
        print("Reply:", reply or "[no complete answer]", "tokens:", len(ids))
    print("Solved", solved, "of", len(held_out))
    return solved / len(held_out)

before = evaluate()


# <a name="Train"></a>
# ### Train with GRPO
# 
# Each batch compares multiple answers for the same prompt. Watch `frac_reward_zero_std` and `completions/clipped_ratio`. Tied scores give zero advantage, and we mask truncated replies. If most groups tie, adjust the number of blanks or try another task.

# In[ ]:


from trl import GRPOConfig, GRPOTrainer


training_args = GRPOConfig(
    temperature   = 1.0,
    chat_template_kwargs = chat_kwargs,
    seed = 3407,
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
    per_device_train_batch_size = num_generations,
    gradient_accumulation_steps = 1,   # Increase to 4 for smoother training
    num_generations = num_generations,

    # TRL 1.9 dropped max_prompt_length: the dataset filter above caps the prompt
    max_completion_length = max_completion_length,
    mask_truncated_completions = True,

    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps  = 200,
    save_strategy = "no",
    report_to  = "none",   # Can use Weights & Biases, TrackIO
    output_dir = "outputs",

    importance_sampling_level = "sequence",
    loss_type = "dr_grpo",
)


# In[ ]:


trainer = GRPOTrainer(
    model = model,
    processing_class = processor,
    reward_funcs = [reward],
    args = training_args,
    train_dataset = dataset,
)

trainer.chat_template = chat_template
prompt = dataset[0]["prompt"]
prompt_ids, _, _ = trainer._tokenize_prompts([prompt])
assert list(prompt_ids[0]) == tokenizer.encode(render(prompt), add_special_tokens = False)
# Keep overlapping checkpoint replays from changing Dynamo's tracing state.
if KAGGLE:
    with torch.autograd.set_multithreading_enabled(False):
        trainer.train()
else:
    trainer.train()


# In[ ]:


from unsloth.models._block_compile import get_block_compile_stats

print("Decoder compilation:", get_block_compile_stats().get("MuseGlimmerTextDecoderLayer"))
for i in range(n_gpus):
    print(f"GPU {i} peak allocated {torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB, "
          f"reserved {torch.cuda.max_memory_reserved(i) / 2**30:.2f} GiB")


# ### Check the same held-out examples after training

# In[ ]:


after = evaluate()
print(f"Held-out accuracy: {before:.1%} → {after:.1%}")


# <a name="Save"></a>
# ### Save the adapters
# 
# LoRA B matrices start at zero. Verify that training changed at least one of them before saving.

# In[ ]:


b_matrices = [p for name, p in model.named_parameters() if "lora_B." in name]
assert b_matrices and all(torch.isfinite(p).all() for p in b_matrices)
assert any(torch.count_nonzero(p).item() for p in b_matrices), "No adapter updates"
adapter_dir = "muse_glimmer_1_5_grpo_lora"
model.save_pretrained(adapter_dir)
processor.save_pretrained(adapter_dir)


# ### Optional 16-bit merge
# 
# A merged checkpoint needs about 60 GB of disk space plus room for temporary files. Leave this disabled on Kaggle.

# In[ ]:


if False:
    model.config._name_or_path = "unsloth/Muse-Glimmer-1.5-30B"
    model.save_pretrained_merged("muse_glimmer_finetune_16bit", processor, save_method = "merged_16bit")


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
#   This notebook and all Unsloth notebooks are licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme)
# </div>
