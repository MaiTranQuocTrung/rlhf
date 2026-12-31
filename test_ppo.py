import copy
import unittest
from unittest.mock import patch

import torch
from transformers import BatchEncoding

from helper_functions import PYTHON_PREFIX, reward_model, score_python
from PPO import _chosen, _gae, _predictions, sample_responses, train_model


class RewardTests(unittest.TestCase):
    def test_valid_code_and_format(self):
        code = "def double(x):\n    return 2 * x"
        fenced = f"```python\n{code}\n```"
        self.assertEqual(reward_model(fenced), 1)
        self.assertGreater(reward_model(code), 0)
        self.assertGreater(reward_model(fenced), reward_model("Example:\n" + fenced))
        self.assertTrue(score_python("```Python\r\nx = 1\r\n```").valid)

    def test_invalid_or_vacuous(self):
        for text in [
            "", "Hello", "pass", "# comment", "'just text'", "def f():\n    pass",
            "return 42", "    x = 1", "```python\nx = 1", "```python\nx =\n```",
            "```javascript\nalert(1)\n```", "x = \x00",
        ]:
            with self.subTest(text=text):
                score = score_python(text)
                self.assertFalse(score.valid)
                self.assertLess(score.reward, 0)
                self.assertGreaterEqual(score.reward, -1)

    def test_does_not_execute_code(self):
        with patch("builtins.print") as output:
            self.assertGreater(reward_model("print('side effect')"), 0)
            output.assert_not_called()


class Tokenizer:
    pad_token_id = eos_token_id = 0

    def __call__(self, prompts, **kwargs):
        assert kwargs["padding_side"] == "left" and not kwargs["add_special_tokens"]
        # The first 0 is padding, the second is a real turn boundary.
        return BatchEncoding({
            "input_ids": torch.tensor([[0, 1, 0, 1], [1, 1, 0, 1]])[:len(prompts)],
            "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])[:len(prompts)],
        })

    def batch_decode(self, actions, **kwargs):
        return ["x = 1" if row[0] == 2 else "x =" for row in actions]


class TinyPolicy(torch.nn.Module):
    """Deterministic rollout fixtures with differentiable next-token probabilities."""

    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(4, 4))
        self.values = torch.nn.Parameter(torch.zeros(4))
        self.actions = torch.tensor([[2, 0, 0], [3, 3, 0]])

    def generate(self, input_ids, **kwargs):
        assert not self.training and not torch.is_grad_enabled()
        assert kwargs["top_k"] == 0 and kwargs["top_p"] == 1.0
        assert kwargs["temperature"] == 0.7
        return torch.cat((input_ids, self.actions), dim=1)

    def forward(self, input_ids, attention_mask, position_ids, use_cache):
        assert not self.training
        self.positions = position_ids
        return self.logits[input_ids], None, self.values[input_ids]


class PPOTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyPolicy()
        self.ref = copy.deepcopy(self.model).requires_grad_(False)

    def train_batch(self, prompts):
        return train_model(
            prompts, self.model, self.ref, Tokenizer(),
            torch.optim.SGD([self.model.logits], lr=0.1),
            torch.optim.SGD([self.model.values], lr=0.1),
            mini_batch_size=2, n_epochs=2,
        )

    def test_mask_and_action_alignment(self):
        self.model.eval()
        with torch.no_grad():
            self.model.values.copy_(torch.arange(4))
            self.model.logits[1, 2] = 0.7
        ids, attention, mask, _ = sample_responses(["a", "b"], self.model, Tokenizer(), 3, 0.7)
        self.assertEqual(attention[0].tolist(), [0, 1, 1, 1, 1, 1, 0])
        self.assertEqual(mask.tolist(), [[True, True, False], [True, True, True]])
        logp, values = _predictions(self.model, ids, attention, mask, 0.7)
        self.assertEqual(self.model.positions[0].tolist(), [0, 0, 1, 2, 3, 4])
        self.assertEqual(values.tolist(), [1, 2, 1, 3, 3])
        self.assertAlmostEqual((logp[0, 2] - logp[0, 3]).item(), 1.0, places=5)

    def test_prefill_is_scored_but_not_optimized(self):
        tokenizer = Tokenizer()
        self.model.eval()
        self.model.actions = torch.tensor([[2, 2, 2]])
        with patch.object(tokenizer, "batch_decode", return_value=["x = 1\n```"]):
            _, _, mask, texts = sample_responses(
                ["task" + PYTHON_PREFIX], self.model, tokenizer, 3, 0.7
            )
        self.assertEqual(texts, [PYTHON_PREFIX + "x = 1\n```"])
        self.assertEqual(reward_model(texts[0]), 1.0)
        self.assertEqual(mask.sum(), 3)

    @torch.no_grad()
    def test_replayed_log_probs_match_transformers_sampler(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(7)
        config = LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            eos_token_id=0, pad_token_id=0,
        )
        lm = LlamaForCausalLM(config).eval()
        lm.generation_config.do_sample = True
        lm.generation_config.temperature = 0.2
        lm.generation_config.top_p = 0.9
        sampled = []

        def generate(**kwargs):
            out = lm.generate(**kwargs, return_dict_in_generate=True, output_scores=True)
            sampled.extend(out.scores)
            return out.sequences

        def forward(**kwargs):
            logits = lm(**kwargs).logits
            return logits, None, torch.zeros_like(kwargs["input_ids"])

        with patch.object(self.model, "generate", generate), patch.object(self.model, "forward", forward):
            ids, attention, mask, _ = sample_responses(["a", "b"], self.model, Tokenizer(), 6, 0.7)
            replay, _ = _predictions(self.model, ids, attention, mask, 0.7)
        actual = torch.stack(sampled, dim=1)[mask].log_softmax(-1)
        torch.testing.assert_close(_chosen(replay, ids, mask), _chosen(actual, ids, mask))

    def test_long_range_credit_and_early_eos(self):
        rewards = torch.zeros(2, 256)
        rewards[0, -1], rewards[1, 0] = 1, -1
        mask = torch.ones_like(rewards, dtype=torch.bool)
        mask[1, 1:] = False
        advantages, returns = _gae(rewards, mask.float() * 0.25, mask, 1, 1)
        self.assertTrue(torch.all(advantages[0] == 0.75))
        self.assertEqual(returns[1, 0].item(), -1)
        self.assertTrue(torch.all(returns[1, 1:] == 0))

    def test_policy_prefers_valid_response_and_critic_learns(self):
        metrics = self.train_batch(["a", "b"])
        self.assertEqual(metrics["valid_rate"], 0.5)
        self.assertEqual(metrics["kl_per_token"], 0)
        self.assertGreater(self.model.logits[1, 2], self.model.logits[1, 3])
        self.assertGreater(self.model.values[2], 0)
        self.assertLess(self.model.values[3], 0)
        self.assertTrue(self.model.training)
        self.assertFalse(self.ref.training)
        self.assertTrue(torch.all(self.ref.logits == 0))
        self.assertGreater(self.train_batch(["a", "b"])["kl_per_token"], 0)

    def test_immediate_eos_and_single_sample(self):
        self.model.eval()
        self.model.actions = torch.tensor([[0]])
        self.assertEqual(self.train_batch(["a"])["mean_tokens"], 1)
        self.assertTrue(torch.isfinite(self.model.logits).all())
        self.assertLess(self.model.logits[1, 0], 0)
        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()
