import argparse
import copy
import random
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl.experimental.ppo import AutoModelForCausalLMWithValueHead

from helper_functions import PYTHON_PREFIX, format_prompt, score_python
from PPO import sample_responses, train_model


MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"
SYSTEM_PROMPT = (
    "Write a short, complete Python solution. Answer only with one "
    "```python code block. Do not explain the code."
)


def load_prompts(tokenizer, count, seed):
    dataset = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    tasks = []
    for row in dataset:
        instruction = row["instruction"].strip()
        context = (row["input"] or "").strip()
        if instruction and len(instruction.split()) < 20 and len(context) <= 300:
            tasks.append(f"{instruction}\n{context}" if context else instruction)

    tasks = list(dict.fromkeys(tasks))
    random.Random(seed).shuffle(tasks)
    if len(tasks) < count:
        raise ValueError(f"Requested {count} prompts but only {len(tasks)} are available")
    return [format_prompt(task, tokenizer, SYSTEM_PROMPT) + PYTHON_PREFIX for task in tasks[:count]]


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        MODEL_ID, peft_config=config, dtype=dtype, summary_dropout_prob=0.0,
        attn_implementation="sdpa",
    ).to(device)
    # Start with zero baseline rather than random token-dependent advantages.
    torch.nn.init.zeros_(model.v_head.summary.weight)
    torch.nn.init.zeros_(model.v_head.summary.bias)
    return model.eval()


def evaluate(model, tokenizer, prompts, args):
    scores = []
    # Reuse identical random draws without altering the training RNG stream.
    with torch.random.fork_rng():
        torch.manual_seed(args.seed)
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start:start + args.batch_size]
            _, _, _, texts = sample_responses(
                batch, model, tokenizer, args.max_tokens, args.temperature
            )
            scores.extend(score_python(text) for text in texts)
            if args.verbose:
                for prompt, text in zip(batch, texts):
                    print(f"{prompt.removesuffix(PYTHON_PREFIX)}{text}")
    valid = sum(s.valid for s in scores)
    reward = sum(s.reward for s in scores) / len(scores)
    clean = sum(s.reward == 1.0 for s in scores)
    print(f"Held out: {valid}/{len(scores)} valid, {clean} code only, mean reward {reward:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Train SmolLM to generate Python using PPO")
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--eval-prompts", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mini-batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/python-ppo"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if min(args.num_prompts, args.batch_size, args.mini_batch_size,
           args.max_tokens, args.temperature) <= 0 or args.eval_prompts < 0:
        parser.error("Use positive settings and a nonnegative evaluation count")

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    prompts = load_prompts(tokenizer, args.num_prompts + args.eval_prompts, args.seed)
    held_out, training = prompts[:args.eval_prompts], prompts[args.eval_prompts:]

    model = load_model()
    reference = copy.deepcopy(model).requires_grad_(False)
    policy = [p for p in model.pretrained_model.parameters() if p.requires_grad]
    optim_policy = torch.optim.Adam(policy, lr=2e-4)
    optim_value = torch.optim.Adam(model.v_head.parameters(), lr=1e-4)

    if held_out:
        evaluate(model, tokenizer, held_out, args)
    for start in range(0, len(training), args.batch_size):
        batch = training[start:start + args.batch_size]
        metrics = train_model(
            batch, model, reference, tokenizer, optim_policy, optim_value,
            mini_batch_size=args.mini_batch_size, max_token=args.max_tokens,
            temperature=args.temperature, verbose=args.verbose,
        )
        stats = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        print(f"Trained on {start + len(batch)}/{len(training)} prompts | {stats}", flush=True)

    model.pretrained_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved policy adapter and tokenizer to {args.output_dir}")
    if held_out:
        evaluate(model, tokenizer, held_out, args)


if __name__ == "__main__":
    main()
