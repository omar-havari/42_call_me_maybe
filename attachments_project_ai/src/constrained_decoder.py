"""Generic constrained-decoding loop: generate text one token at a time,
using a grammar to reject any token that would break the target structure.

Performance note
-----------------
Most of a JSON-schema template (braces, quotes, key names, commas, ...) is
completely deterministic: at a given position there is exactly one
character that keeps the grammar valid. For those positions we skip the
(expensive) model forward pass and vocabulary scan entirely and just append
the forced character directly. The model is only consulted when more than
one continuation is grammatically valid (e.g. picking a function name among
several candidates, or generating the digits of a number / characters of a
string) -- which is exactly where the model's judgement is actually needed.
"""

import math
from typing import Any, Protocol

from src.vocab import Vocabulary

#: Printable ASCII range used to probe whether the next character is
#: uniquely determined by the grammar. Every literal template character
#: used by this project's grammars (JSON punctuation, quotes, digits,
#: letters in keys/booleans) falls within this range. Value slots (which
#: legitimately allow many different next characters, e.g. string content)
#: will simply fail to narrow to a single candidate and fall through to the
#: model-driven path below, so restricting the probe to ASCII never causes
#: incorrect output -- at worst it misses an optimization opportunity.
_PROBE_CHARS = [chr(c) for c in range(0x20, 0x7F)]


class Grammar(Protocol):
    """Anything with a validate(text) -> (is_valid_prefix, is_complete) method."""

    def validate(self, text: str) -> tuple[bool, bool]: ...


class LLMProtocol(Protocol):
    """The subset of Small_LLM_Model this decoder relies on."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]: ...

    def encode(self, text: str) -> Any: ...


class GenerationError(Exception):
    """Raised when constrained generation cannot complete."""


def _to_id_list(ids: Any) -> list[int]:
    """Normalize whatever ``LLMProtocol.encode`` returns into a flat list[int]."""
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def _forced_next_char(grammar: Grammar, generated: str) -> str | None:
    """Return the single character that must come next, or None if the
    grammar allows more than one valid continuation (model must decide)."""
    candidates = [c for c in _PROBE_CHARS if grammar.validate(generated + c)[0]]
    if len(candidates) == 1:
        return candidates[0]
    return None


def generate_constrained(
    llm: LLMProtocol,
    vocab: Vocabulary,
    prompt: str,
    grammar: Grammar,
    max_steps: int = 2000,
) -> str:
    """Generate text under *grammar*, appending to *prompt*, until complete.

    Parameters
    ----------
    llm: object exposing get_logits_from_input_ids and encode
    vocab: Vocabulary, for token id -> real string lookups
    prompt: the natural-language prompt/context the model conditions on
    grammar: object exposing validate(text) -> (is_valid_prefix, is_complete)
    max_steps: safety cap on the number of characters/tokens generated

    Returns
    -------
    str
        The generated text (not including the prompt).
    """
    generated = ""

    for _ in range(max_steps):
        _, complete = grammar.validate(generated)
        if complete:
            return generated

        forced_char = _forced_next_char(grammar, generated)
        if forced_char is not None:
            generated += forced_char
            continue

        input_ids = _to_id_list(llm.encode(prompt + generated))
        logits = llm.get_logits_from_input_ids(input_ids)

        best_id: int | None = None
        best_logit = -math.inf
        for token_id in range(min(len(logits), vocab.vocab_size)):
            token_str = vocab.string_for(token_id)
            if not token_str:
                continue
            is_valid, _ = grammar.validate(generated + token_str)
            if is_valid and logits[token_id] > best_logit:
                best_logit = logits[token_id]
                best_id = token_id

        if best_id is None:
            raise GenerationError(
                f"No valid token found to extend {generated!r}; "
                "grammar may be unsatisfiable from this state."
            )

        generated += vocab.string_for(best_id)

    raise GenerationError(
        f"Exceeded max_steps={max_steps} without completing generation. "
        f"Partial output: {generated!r}"
    )
