"""Loading and saving JSON input/output files with graceful error handling."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCallResult, FunctionDefinition, PromptEntry


class DataLoadError(Exception):
    pass


def _read_json_array(path: Path) -> list[Any]:
    if not path.exists():
        raise DataLoadError(f"Input file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise DataLoadError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, list):
        raise DataLoadError(
            f"Expected a JSON array in {path},"
            f"got {type(data).__name__}"
        )
    return data


def load_functions_definition(path: Path) -> list[FunctionDefinition]:
    """Load and validate the list of callable function definitions."""
    raw = _read_json_array(path)
    try:
        return [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise DataLoadError(
            f"Invalid function definition in {path}: {exc}"
        ) from exc


def load_prompts(path: Path) -> list[PromptEntry]:
    """Load and validate the list of natural-language prompts."""
    raw = _read_json_array(path)
    try:
        return [PromptEntry.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise DataLoadError(f"Invalid prompt entry in {path}: {exc}") from exc


def save_results(path: Path, results: list[FunctionCallResult]) -> None:
    """Write the list of function call results as a JSON array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.model_dump() for r in results]
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
