# Python generation with PPO

Train [SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct)
to produce short, compilable Python answers. The trainer updates LoRA adapters and a
value head using clipped Proximal Policy Optimization (PPO). A frozen copy of the
initial model supplies the KL penalty.

## Run

Use a virtual environment with PyTorch for your CPU or GPU. The code was tested
with Python 3.14, PyTorch 2.13, Transformers 5.15, TRL 1.10, PEFT 0.20 and Datasets 5.0.
TRL's value-head wrapper lives under `trl.experimental.ppo`.

```bash
python -m pip install torch transformers peft trl datasets
python -m unittest -v
python main.py --num-prompts 48 --eval-prompts 32 --max-tokens 96
```

The tests run offline. The first training run downloads the model and the
[Python instruction dataset](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca).
The loader keeps instructions under 20 words, includes their input when present
(up to 300 characters), removes duplicate tasks, and shuffles with a fixed seed.
It holds out the evaluation prompts before taking the training subset.

`python main.py` uses 1,000 training prompts, 16 evaluation prompts, 8 prompts per
rollout batch and up to 128 new tokens per answer. Set `--verbose` to inspect
answers, `--eval-prompts 0` to skip evaluation, or `--help` for all options.
Reduce `--mini-batch-size` to save memory during updates and `--batch-size` to
save memory during sampling. CPU uses float32. CUDA uses bfloat16 when supported.

## Evaluate and reuse the policy

Before and after training, the trainer samples answers to the same held-out
prompts with the same seed and generation settings. **Valid** counts answers
containing substantive Python that compiles. **Code only** counts answers with
one valid Python block and no surrounding text. A small run checks the pipeline.
Use more held-out prompts and several seeds to estimate how well it generalizes.

Each training line reports the mean terminal reward, valid fraction, mean KL per
generated token and mean response length for the rollouts collected **before**
that update. Increasing KL alongside falling validation scores can indicate
excessive policy drift.

The output directory (default `outputs/python-ppo`) contains the inference adapter
and tokenizer. The value head and optimizer state are omitted. Load the adapter
on its original base model and use the same assistant prefix as training.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from helper_functions import PYTHON_PREFIX, format_prompt
from main import MODEL_ID, SYSTEM_PROMPT
from PPO import sample_responses

path = "outputs/python-ppo"
tokenizer = AutoTokenizer.from_pretrained(path)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = PeftModel.from_pretrained(base, path).eval()
task = "Write a function to reverse a string."
prompt = format_prompt(task, tokenizer, SYSTEM_PROMPT) + PYTHON_PREFIX
_, _, _, answers = sample_responses([prompt], model, tokenizer, 128, 0.7)
print(answers[0])
```

## Syntax reward

The assistant prompt ends with an opening Python fence so the model can start
writing code immediately. The scorer includes that fence when checking the
answer. Only newly generated tokens receive policy gradients.

`helper_functions.score_python` parses and compiles the first Python or
unlabelled code block, or raw Python if there are no fences. It never executes
generated code. Compilation catches scope errors such as a top-level return.
The scorer requires a substantive operation such as assignment, a call or a
return. A comment, isolated name, docstring or pass-only definition fails.

| Answer | Terminal reward |
| --- | ---: |
| One valid Python block, no extra text | 1.0 |
| One valid unlabelled or py block | 0.9 |
| Valid raw Python | 0.8 |
| A valid block with extra text | 0.5 |
| Empty, trivial, malformed, unclosed or invalid | −1.0 to −0.6 |

This is a syntax signal. A valid answer can still be irrelevant, unsafe to run,
or incorrect for the task. Review generated code before using it.

## PPO implementation

`PPO.train_model(prompts, model, ref_model, tokenizer, optim_policy_network,
optim_value_network, ...)` updates the policy and critic in place and returns
the rollout metrics. Pass formatted chat prompts, a TRL causal LM with a value
head, its frozen reference, and separate optimizers for LoRA and the value head.
The tokenizer must define pad and EOS tokens.

1. Sample a left-padded batch with dropout off. Disable top-k and top-p filtering
   and use the same temperature for sampling, old and updated policies, and KL.
2. Score all generated tokens with shifted causal logits. Use attention masks
   and explicit positions to preserve real EOS tokens in prompts even when
   EOS is also the padding ID. Include the first sampled EOS and exclude padding.
3. Subtract the analytic KL divergence from the reference at each step and add
   the Python reward at the last action. Compute generalized advantage estimates
   (GAE) separately for each response. Normalize over active tokens when the
   batch has variance.
4. Shuffle sequences each epoch. Optimize the clipped policy surrogate and
   clipped value MSE on generated positions. Dropout stays off during gradient
   updates. The critic starts at zero and each optimizer clips gradient norm at 0.5.

| Parameter | Default | Purpose |
| --- | ---: | --- |
| `max_token` | 128 | Maximum generated tokens per response |
| `temperature` | 0.7 | Sampling and scoring temperature |
| `n_epochs` | 2 | Passes over each rollout batch |
| `mini_batch_size` | 2 | Sequences per optimizer step |
| `clip_coef` | 0.2 | Policy ratio and value clipping |
| `gamma`, `lamda` | 1.0 each | Propagate terminal reward to the earliest tokens without decay |
| `kl_coef` | 0.05 | Per-token KL penalty weight |
| `entropy_coef` | 0.0 | Optional entropy bonus weight |
| `vf_coef` | 0.1 | Value loss weight |
| `verbose` | False | Print prompts, responses and scores |

`main.py` uses Adam at 2e-4 for the rank-16 query and value projection adapters
and 1e-4 for the value head.
