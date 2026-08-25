import argparse
import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]

from src.argument_extractor import ArgumentExtractionError, extract_arguments
from src.constrained_decoder import LLMProtocol
from src.function_selector import FunctionSelectionError, select_function
from src.io_utils import (
    DataLoadError,
    load_functions_definition,
    load_prompts,
    save_results,
)
from src.models import FunctionCallResult, FunctionDefinition
from src.vocab import Vocabulary

DEFAULT_FUNCTIONS_DEFINITION = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="src",
        description="Translate natural language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_DEFINITION,
        help="Path to the functions_definition.json file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the input prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write the output JSON file.",
    )
    return parser.parse_args(argv)


def process_prompt(
    llm: LLMProtocol,
    vocab: Vocabulary,
    prompt: str,
    functions: list[FunctionDefinition],
) -> FunctionCallResult:
    """Produce a function call result for a single prompt.

    The function to call is chosen by the LLM (via constrained decoding
    over the closed set of function names); its arguments are then
    extracted from the prompt by the LLM as schema-constrained JSON.
    """
    function = select_function(llm, vocab, prompt, functions)
    parameters = extract_arguments(llm, vocab, prompt, function)
    return FunctionCallResult(
        prompt=prompt,
        name=function.name,
        parameters=parameters,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the function-calling pipeline end to end."""
    args = parse_args(argv)

    try:
        functions = load_functions_definition(args.functions_definition)
        prompts = load_prompts(args.input)
    except DataLoadError as exc:
        print(f"Error loading input data: {exc}", file=sys.stderr)
        return 1

    try:
        llm = Small_LLM_Model()
        vocab = Vocabulary(llm.get_path_to_vocab_file())
    except Exception as exc:
        print(f"Error loading the LLM: {exc}", file=sys.stderr)
        return 1

    results: list[FunctionCallResult] = []
    for entry in prompts:
        try:
            result = process_prompt(llm, vocab, entry.prompt, functions)
        except (FunctionSelectionError, ArgumentExtractionError) as exc:
            print(
                f"Warning: failed to process prompt {entry.prompt!r}: {exc}",
                file=sys.stderr,
            )
            continue
        except Exception as exc:
            print(
                f"Warning: unexpected error on prompt {entry.prompt!r}: {exc}",
                file=sys.stderr,
            )
            continue
        results.append(result)

    try:
        save_results(args.output, results)
    except OSError as exc:
        print(f"Error writing output: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(results)} result(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
