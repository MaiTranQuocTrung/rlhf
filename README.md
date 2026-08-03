# rlhf

Train a causal LLM with **Proximal Policy Optimization (PPO)** against a programmatic reward for Python code generation.

The policy is a small instruction model (`SmolLM-135M-Instruct`) with a value head and LoRA adapters. A frozen reference copy keeps the policy from drifting too far from the pretrained prior.

---

## Algorithm

Each call to `train_model` runs one PPO outer step:

```text
for each prompt
  1. Sample a completion from the current policy  π_θ  (token-level MDP)
  2. Score the completion with reward_model()      → sparse terminal reward r
  3. For every generated token t:
       - store state prefix, action a_t, log π_θ(a_t|s_t), V(s_t)
       - subtract KL penalty:  r_t = r·1[last] − β · KL(π_θ(·|s_t) ‖ π_ref(·|s_t))
  4. Compute GAE advantages Â_t and returns R_t
normalize advantages over the collected batch
for n_epochs
  minibatch PPO update on policy + value head
```

### Design choices

| Piece | Behavior |
| --- | --- |
| **State** | Prompt + tokens generated so far (prefix) |
| **Action** | Next token |
| **Reward** | Sparse: full score on the last token only; intermediate tokens get `0` minus KL |
| **KL penalty** | Analytic per-token `KL(π ‖ π_ref)`, always ≥ 0 |
| **Advantage** | GAE(λ) with advantage whitening before the update |
| **Policy loss** | Clipped PPO surrogate − entropy bonus |
| **Value loss** | Clipped MSE, weighted by `vf_coef` |
| **Rollouts** | Collected in `eval()` so dropout cannot desync sampling from old log-probs |

### Reward model

`helper_functions.reward_model` scores generated text in `[-1, 1]`:

- prefers fenced ` ```python ` blocks
- rewards successful `ast.parse`
- small bonus for longer substantive code
- runs the code with a timeout; success / hang / error adjust the score

---

## Project layout

| File | Role |
| --- | --- |
| `main.py` | Loads model, dataset, optimizers; outer training loop |
| `PPO.py` | `train_model(...)` — rollout, GAE, PPO update |
| `helper_functions.py` | `reward_model`, `format_prompt` |

---

## API: `train_model`

```python
from PPO import train_model

train_model(
    prompts,
    model,
    ref_model,
    tokenizer,
    optim_policy_network,
    optim_value_network,
    # optional hyperparameters below
)
```

### Required arguments

| Argument | Type | Description |
| --- | --- | --- |
| `prompts` | `list[str]` | Batch of already-formatted prompt strings (use `format_prompt`) |
| `model` | `AutoModelForCausalLMWithValueHead` | Trainable policy + value head (e.g. LoRA) |
| `ref_model` | same architecture | Frozen copy of the initial policy for KL |
| `tokenizer` | `PreTrainedTokenizer` | Must have `pad_token` set |
| `optim_policy_network` | `torch.optim.Optimizer` | Optimizer over non-`v_head` trainable params |
| `optim_value_network` | `torch.optim.Optimizer` | Optimizer over `v_head` params |

`train_model` mutates `model` in place and returns `None`.

### Hyperparameters

| Name | Default | Used in `main.py` | Meaning |
| --- | --- | --- | --- |
| `max_token` | `100` | `256` | Max new tokens to generate per prompt |
| `n_epochs` | `10` | `1` | PPO epochs over the collected rollout batch |
| `mini_batch_size` | `8` | `2` | Minibatch size for the update loop |
| `clip_coef` | `0.2` | `0.2` | PPO clip ε for policy ratio and value clipping |
| `gamma` | `1.0` | `1.0` | Discount. Keep at `1.0` for token-level LLM PPO — values `< 1` erase a sparse terminal reward over long sequences |
| `lamda` | `0.95` | *(default)* | GAE λ (bias–variance tradeoff) |
| `kl_coef` | `0.1` | `0.05` | Weight β on per-token KL penalty in the reward |
| `entropy_coef` | `0.0` | `0.0` | Entropy bonus. Leave at `0` unless you need extra exploration |
| `vf_coef` | `0.1` | *(default)* | Value-loss weight in `loss = L_policy + vf_coef · L_value` |
| `verbose` | `True` | *(default)* | Print prompts, generations, rewards, and KL sums |

### Optimizer / model settings (outside `train_model`)

These live in `main.py` but strongly affect training:

| Setting | Value | Notes |
| --- | --- | --- |
| Policy / value LR | `1e-5` | Adam on LoRA + value head |
| `torch_dtype` | `bfloat16` | Prefer over `float16` for stable Adam updates |
| `lora_dropout` | `0.0` | Nonzero dropout breaks old-logprob consistency |
| Outer batch size | `3` | Number of prompts passed into each `train_model` call |

### Minimal call example

```python
import copy
import torch
from peft import LoraConfig
from transformers import AutoTokenizer
from trl.experimental.ppo import AutoModelForCausalLMWithValueHead

from helper_functions import format_prompt
from PPO import train_model

model_id = "HuggingFaceTB/SmolLM-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
)

model = AutoModelForCausalLMWithValueHead.from_pretrained(
    model_id, peft_config=lora_config, device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.v_head.to(next(model.pretrained_model.parameters()).device)

ref_model = copy.deepcopy(model)
ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad = False

policy_params = [p for n, p in model.named_parameters() if "v_head" not in n and p.requires_grad]
value_params = [p for n, p in model.named_parameters() if "v_head" in n and p.requires_grad]
optim_policy = torch.optim.Adam(policy_params, lr=1e-5)
optim_value = torch.optim.Adam(value_params, lr=1e-5)

system_prompt = "You are an expert Python programmer. ..."
prompts = [format_prompt("Write a function that adds two numbers.", tokenizer, system_prompt)]

train_model(
    prompts=prompts,
    model=model,
    ref_model=ref_model,
    tokenizer=tokenizer,
    optim_policy_network=optim_policy,
    optim_value_network=optim_value,
    n_epochs=1,
    max_token=256,
    kl_coef=0.05,
    gamma=1.0,
    mini_batch_size=2,
    clip_coef=0.2,
    entropy_coef=0.0,
)
```

### Calling tips

1. **Format prompts first** with `format_prompt` so the chat template and system prompt are applied.
2. **Freeze `ref_model` once** at init (deepcopy before any PPO steps). Do not update it during training.
3. **Split optimizers** — policy optimizer owns LoRA/backbone grads; value optimizer owns `v_head` only.
4. **Keep `gamma=1.0`** for long completions; otherwise the terminal code reward vanishes.
5. **Start conservative** — `kl_coef` around `0.05`, `entropy_coef=0`, `n_epochs=1`, LR `1e-5`.
6. **Watch logs** — rising KL with falling reward usually means the policy is drifting; increase `kl_coef` or lower LR.

---

## Run training

```bash
python main.py
```

`main.py` loads a short-prompt subset of [`iamtarun/python_code_instructions_18k_alpaca`](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca) and repeatedly calls `train_model` on batches of 3 prompts.

### Suggested stack

- Python 3.10+
- PyTorch with CUDA (bf16-capable GPU recommended)
- `transformers`, `peft`, `trl`, `datasets`
