"""Pydantic models for function definitions, prompts, and results."""

from typing import Any

from pydantic import BaseModel, Field


class ParameterSpec(BaseModel):
    """Type specification for a single function parameter or return value."""

    type: str = Field(
        ...,
        description="JSON-ish type name, e.g. 'number', 'string'."
    )


class FunctionDefinition(BaseModel):

    name: str
    description: str
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: ParameterSpec | None = None


class PromptEntry(BaseModel):
    """A single natural-language prompt to process."""

    prompt: str


class FunctionCallResult(BaseModel):
    """The structured function call produced for one prompt."""

    prompt: str
    name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
