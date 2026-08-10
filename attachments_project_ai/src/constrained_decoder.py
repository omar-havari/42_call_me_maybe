"""Generic constrained-decoding loop: generate text one token at a time,
using a grammar to reject any token that would break the target structure.
"""

import math
from typing import Protocol

from src.vocab import Vocabulary


class Grammar(Protocol):
    """Anything with a validate(text) -> (is_valid_prefix, is_complete) method."""

    def validate(self, text: str) -> tuple[bool, bool]: ...


class LLMProtocol(Protocol):
    """The subset of Small_LLM_Model this decoder relies on."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]: ...


class GenerationError(Exception):
    """Raised when constrained generation cannot complete."""


def generate_constrained(
    llm: LLMProtocol,
    vocab: Vocabulary,
    prompt_ids: list[int],
    grammar: Grammar,
    max_steps: int = 200,
) -> str:
    """Generate text token-by-token, masking out any token that would
    violate *grammar*, until the grammar reports completion.

    Parameters
    ----------
    llm: object exposing get_logits_from_input_ids
    vocab: Vocabulary, for token id -> real string lookups
    prompt_ids: the initial input token ids (will be extended in place... actually copied)
    grammar: object exposing validate(text) -> (is_valid_prefix, is_complete)
    max_steps: safety cap on generation length

    Returns
    -------
    The generated text (not including the prompt).
    """
    ids = list(prompt_ids)
    generated = ""

    for _ in range(max_steps):
        _, complete = grammar.validate(generated)
        if complete:
            return generated

        logits = llm.get_logits_from_input_ids(ids)

        best_id: int | None = None
        best_logit = -math.inf
        for token_id, logit in enumerate(logits):
            token_str = vocab.string_for(token_id)
            if not token_str:
                continue
            is_valid, _ = grammar.validate(generated + token_str)
            if is_valid and logit > best_logit:
                best_logit = logit
                best_id = token_id

        if best_id is None:
            raise GenerationError(
                f"No valid token found to extend {generated!r}; "
                "grammar may be unsatisfiable from this state."
            )

        ids.append(best_id)
        generated += vocab.string_for(best_id)

    raise GenerationError(
        f"Exceeded max_steps={max_steps} without completing generation. "
        f"Partial output: {generated!r}"
    )