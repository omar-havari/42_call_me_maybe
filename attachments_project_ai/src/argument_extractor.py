"""Extract structured arguments for a chosen function from a natural-language
prompt, using constrained decoding to guarantee schema-valid JSON.
"""

import json
from typing import Any

from src.constrained_decoder import GenerationError, LLMProtocol, generate_constrained
from src.grammar import JSONObjectGrammar
from src.models import FunctionDefinition
from src.prompting import build_chat_prompt
from src.vocab import Vocabulary


class ArgumentExtractionError(Exception):
    """Raised when arguments could not be extracted for a function."""


def _build_extraction_prompt(prompt: str, function: FunctionDefinition) -> str:
    """Build the chat prompt the model sees to fill in arguments."""
    param_lines = [
        f"- {name} ({spec.type})" for name, spec in function.parameters.items()
    ]
    lines = [
        "You are a function-calling assistant.",
        f"Function: {function.name}",
        f"Description: {function.description}",
        "Parameters:",
        *param_lines,
        "",
        "Respond with a single JSON object giving the value of every "
        "parameter above, correctly typed, extracted from the user "
        "request.",
    ]
    system = "\n".join(lines)
    return build_chat_prompt(system, prompt)


def extract_arguments(
    llm: LLMProtocol,
    vocab: Vocabulary,
    prompt: str,
    function: FunctionDefinition,
) -> dict[str, Any]:
    """Extract the argument values *function* needs to answer *prompt*.

    Parameters
    ----------
    llm: the LLM SDK wrapper used to drive generation.
    vocab: tokenizer vocabulary matching *llm*.
    prompt: the natural-language request to satisfy.
    function: the function whose parameters must be filled in.

    Returns
    -------
    dict[str, Any]
        Mapping of parameter name to its correctly-typed value.

    Raises
    ------
    ArgumentExtractionError
        If generation fails, or the generated text is not valid JSON.
    """
    if not function.parameters:
        return {}

    extraction_prompt = _build_extraction_prompt(prompt, function)
    param_types = {name: spec.type for name, spec in function.parameters.items()}
    grammar = JSONObjectGrammar(param_types)

    try:
        raw = generate_constrained(llm, vocab, extraction_prompt, grammar)
    except GenerationError as exc:
        raise ArgumentExtractionError(
            f"Could not extract arguments for {function.name!r} "
            f"from prompt {prompt!r}: {exc}"
        ) from exc

    try:
        parsed: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ArgumentExtractionError(
            f"Generated arguments were not valid JSON: {raw!r}"
        ) from exc

    missing = set(param_types) - set(parsed)
    if missing:
        raise ArgumentExtractionError(
            f"Generated arguments for {function.name!r} are missing "
            f"required parameter(s): {sorted(missing)}"
        )

    return parsed
