import argparse
import sys
from pathlib import Path

from src.io_utils import (
    DataLoadError,
    load_functions_definition,
    load_prompts,
    save_results,
)
from src.models import FunctionCallResult, FunctionDefinition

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
    prompt: str,
    functions: list[FunctionDefinition],
) -> FunctionCallResult:
    """Produce a function call result for a single prompt.

    Placeholder implementation: always picks the first available function
    with empty parameters. Will be replaced by the constrained-decoding
    pipeline (function_selector + argument_extractor).
    """
    chosen = functions[0] if functions else None
    return FunctionCallResult(
        prompt=prompt,
        name=chosen.name if chosen else "unknown",
        parameters={},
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

    results: list[FunctionCallResult] = []
    for entry in prompts:
        try:
            result = process_prompt(entry.prompt, functions)
        except Exception as exc:
            print(
                    "Warning: failed to process prompt"
                    f"{entry.prompt!r}: {exc}",
                    file=sys.stderr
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
