"""Select which function to call for a natural-language prompt.

The choice is made by the LLM itself, constrained via :mod:`src.grammar` /
:mod:`src.constrained_decoder` to always land on one of the known function
names -- never a heuristic (keyword matching, regex, etc.) and never an
out-of-vocabulary string.
"""

from src.constrained_decoder import GenerationError, LLMProtocol, generate_constrained
from src.grammar import ChoiceGrammar
from src.models import FunctionDefinition
from src.prompting import build_chat_prompt
from src.vocab import Vocabulary


class FunctionSelectionError(Exception):
    """Raised when no function could be confidently selected for a prompt."""


def _build_selection_prompt(
    prompt: str, functions: list[FunctionDefinition]
) -> str:
    """Build the chat prompt the model sees to pick a function.

    A single generic worked example is included: on a 0.6B model, a bare
    list of functions plus the request was measurably prone to picking a
    plausible-looking neighbour (e.g. routing "Greet john" to a function
    whose name happens to share a common token prefix) instead of the
    semantically correct one. Demonstrating the input/output pattern once,
    with functions unrelated to the real choices (so it teaches the format
    rather than a specific answer), consistently fixed that in testing.
    """
    lines = [
        "You are a function-calling assistant. Given a user request and a "
        "list of functions, respond with ONLY the name of the single best "
        "matching function -- no punctuation, no explanation.",
        "",
        "Example:",
        "Functions: fn_uppercase_text(text) -- Convert text to uppercase.; "
        "fn_lowercase_text(text) -- Convert text to lowercase.",
        'Request: "Make this text uppercase"',
        "Answer: fn_uppercase_text",
        "",
        "Now do the same for these functions:",
    ]
    for fn in functions:
        params = ", ".join(fn.parameters.keys())
        lines.append(f"- {fn.name}({params}): {fn.description}")
    system = "\n".join(lines)
    user = f'Request: "{prompt}"\nAnswer:'
    return build_chat_prompt(system, user)


def select_function(
    llm: LLMProtocol,
    vocab: Vocabulary,
    prompt: str,
    functions: list[FunctionDefinition],
) -> FunctionDefinition:
    """Pick the :class:`FunctionDefinition` the model chooses for *prompt*.

    Parameters
    ----------
    llm: the LLM SDK wrapper used to drive generation.
    vocab: tokenizer vocabulary matching *llm*.
    prompt: the natural-language request to satisfy.
    functions: the closed set of callable functions to choose from.

    Returns
    -------
    FunctionDefinition
        The selected function.

    Raises
    ------
    FunctionSelectionError
        If *functions* is empty or generation fails to converge on one of
        the known names.
    """
    if not functions:
        raise FunctionSelectionError("No functions available to choose from.")

    selection_prompt = _build_selection_prompt(prompt, functions)
    grammar = ChoiceGrammar([fn.name for fn in functions])

    try:
        name = generate_constrained(llm, vocab, selection_prompt, grammar)
    except GenerationError as exc:
        raise FunctionSelectionError(
            f"Could not select a function for prompt {prompt!r}: {exc}"
        ) from exc

    for fn in functions:
        if fn.name == name:
            return fn

    raise FunctionSelectionError(
        f"Constrained decoding returned an unknown function name: {name!r}"
    )
