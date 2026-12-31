import ast
import re
import warnings
from typing import NamedTuple


class PythonScore(NamedTuple):
    reward: float
    valid: bool


PYTHON_PREFIX = "```python\n"
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)


def score_python(generated_text: str) -> PythonScore:
    """Check one Python answer without importing or running generated code."""
    text = generated_text.strip()
    block = _FENCE.search(text)
    if block:
        source = block[1].strip("\r\n")
    elif "```" in text:
        return PythonScore(-0.8, False)
    else:
        # Keep leading indentation so an unexpected indent remains an error.
        source = generated_text.strip("\r\n")

    if not source.strip():
        return PythonScore(-1.0, False)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
            # Parsing alone accepts e.g. 'return' outside a function.
            compile(tree, "<response>", "exec", dont_inherit=True)
    except SyntaxError as error:
        progress = ((error.lineno or 1) - 1) / max(1, len(source.splitlines()))
        return PythonScore(-0.9 + 0.3 * min(progress, 1.0), False)
    except (ValueError, OverflowError, RecursionError):
        return PythonScore(-1.0, False)

    # Reject empty suites, prose parsed as identifiers/strings and pass-only stubs.
    useful = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Call, ast.Return,
              ast.Yield, ast.YieldFrom, ast.Raise, ast.Assert, ast.Delete)
    if not any(isinstance(node, useful) for node in ast.walk(tree)):
        return PythonScore(-0.7, False)

    if block is None:
        return PythonScore(0.8, True)
    if block.span() != (0, len(text)):
        return PythonScore(0.5, True)
    return PythonScore(1.0 if text.lower().startswith("```python") else 0.9, True)


def reward_model(generated_text: str) -> float:
    return score_python(generated_text).reward


def format_prompt(text, tokenizer, system_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
