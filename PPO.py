import torch
import torch.nn.functional as F

from helper_functions import PYTHON_PREFIX, score_python


@torch.no_grad()
def sample_responses(prompts, model, tokenizer, max_token, temperature):
    """Sample a left-padded batch. Keep the first EOS action, exclude later padding."""
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, padding_side="left",
        add_special_tokens=False,
    ).to(next(model.parameters()).device)
    prompt_mask = inputs.attention_mask
    ids = model.generate(
        input_ids=inputs.input_ids, attention_mask=prompt_mask,
        max_new_tokens=max_token, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id, do_sample=True,
        temperature=temperature, top_k=0, top_p=1.0,
    )
    actions = ids[:, prompt_mask.size(1):]
    eos = actions.eq(tokenizer.eos_token_id)
    mask = (eos.cumsum(dim=1) - eos.long()) == 0
    responses = tokenizer.batch_decode(actions, skip_special_tokens=True)
    # A prefilled opening fence belongs to the answer, but is never a PPO action.
    texts = [
        PYTHON_PREFIX + response if prompt.endswith(PYTHON_PREFIX) else response
        for prompt, response in zip(prompts, responses)
    ]
    return ids, torch.cat([prompt_mask, mask], dim=1), mask, texts


def _predictions(model, ids, attention, mask, temperature):
    # Generation uses positions relative to each prompt's first non-padding token.
    positions = (attention.cumsum(1) - 1).clamp_min(0)
    logits, _, values = model(
        input_ids=ids[:, :-1], attention_mask=attention[:, :-1],
        position_ids=positions[:, :-1], use_cache=False,
    )
    # The last prompt token predicts the first action. Never train on prompts.
    width = mask.size(1)
    logits = logits[:, -width:][mask].float() / temperature
    values = values.reshape(ids.size(0), -1)[:, -width:][mask].float()
    return F.log_softmax(logits, dim=-1), values


def _chosen(log_probs, ids, mask):
    actions = ids[:, -mask.size(1):][mask]
    return log_probs.gather(1, actions[:, None]).squeeze(1)


@torch.no_grad()
def _rollout_stats(model, ref_model, ids, attention, mask, temperature):
    log_p, values = _predictions(model, ids, attention, mask, temperature)
    log_ref, _ = _predictions(ref_model, ids, attention, mask, temperature)
    kl = (log_p.exp() * (log_p - log_ref)).sum(-1).clamp_min(0)
    return _chosen(log_p, ids, mask), values, kl


def _gae(rewards, values, mask, gamma, lamda):
    """Compute independent terminal returns, including for early EOS."""
    advantages = torch.zeros_like(rewards)
    next_value = next_advantage = 0.0
    for t in reversed(range(rewards.size(1))):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        next_advantage = (delta + gamma * lamda * next_advantage) * mask[:, t]
        advantages[:, t] = next_advantage
        next_value = values[:, t] * mask[:, t]
    return advantages, advantages + values


def train_model(
    prompts, model, ref_model, tokenizer, optim_policy_network, optim_value_network,
    max_token: int = 128, n_epochs: int = 2, mini_batch_size: int = 2,
    clip_coef: float = 0.2, gamma: float = 1.0, lamda: float = 1.0,
    kl_coef: float = 0.05, entropy_coef: float = 0.0, vf_coef: float = 0.1,
    verbose: bool = False, temperature: float = 0.7,
):
    """Collect one on-policy batch, then run clipped PPO on sequence minibatches."""
    if not prompts:
        return {}
    if min(max_token, n_epochs, mini_batch_size, temperature) <= 0:
        raise ValueError("Token limit, epochs, minibatch size and temperature must be positive")

    was_training = model.training
    # eval disables dropout but still permits backpropagation during PPO.
    model.eval()
    ref_model.eval()
    try:
        ids, attention, mask, texts = sample_responses(
            prompts, model, tokenizer, max_token, temperature
        )
        scores = [score_python(text) for text in texts]
        if verbose:
            for prompt, text, score in zip(prompts, texts, scores):
                print(f"{prompt.removesuffix(PYTHON_PREFIX)}{text}\nReward: {score.reward:.3f}")

        device = ids.device
        old_logp = torch.zeros_like(mask, dtype=torch.float32)
        old_values = torch.zeros_like(old_logp)
        kl = torch.zeros_like(old_logp)
        rows = torch.arange(len(prompts), device=device)
        for start in range(0, len(prompts), mini_batch_size):
            batch = slice(start, start + mini_batch_size)
            active = mask[batch]
            logp, values, divergence = _rollout_stats(
                model, ref_model, ids[batch], attention[batch], active, temperature
            )
            old_logp[batch][active] = logp
            old_values[batch][active] = values
            kl[batch][active] = divergence

        terminal = torch.tensor([s.reward for s in scores], device=device)
        rewards = -kl_coef * kl
        rewards[rows, mask.sum(1) - 1] += terminal
        advantages, returns = _gae(rewards, old_values, mask, gamma, lamda)
        std, mean = torch.std_mean(advantages[mask], unbiased=False)
        if std > 1e-6:
            advantages = (advantages - mean) / std

        optimizers = (optim_policy_network, optim_value_network)
        for _ in range(n_epochs):
            for batch in torch.randperm(len(prompts), device=device).split(mini_batch_size):
                active = mask[batch]
                log_probs, values = _predictions(
                    model, ids[batch], attention[batch], active, temperature
                )
                logp = _chosen(log_probs, ids[batch], active)
                ratio = (logp - old_logp[batch][active]).clamp(-20, 20).exp()
                advantage = advantages[batch][active]
                clipped = ratio.clamp(1 - clip_coef, 1 + clip_coef)
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                if entropy_coef:
                    entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
                    policy_loss = policy_loss - entropy_coef * entropy

                baseline = old_values[batch][active]
                target = returns[batch][active]
                bounded = baseline + (values - baseline).clamp(-clip_coef, clip_coef)
                value_loss = torch.maximum(
                    (values - target).square(), (bounded - target).square()
                ).mean()

                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                (policy_loss + vf_coef * value_loss).backward()
                for optimizer in optimizers:
                    params = [p for group in optimizer.param_groups for p in group["params"]]
                    torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
                for optimizer in optimizers:
                    optimizer.step()

        return {
            "reward": terminal.mean().item(),
            "valid_rate": sum(s.valid for s in scores) / len(scores),
            "kl_per_token": kl[mask].mean().item(),
            "mean_tokens": mask.sum(1).float().mean().item(),
        }
    finally:
        model.train(was_training)
