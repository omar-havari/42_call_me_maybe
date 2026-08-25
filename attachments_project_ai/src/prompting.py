"""Shared prompt formatting for the LLM stages.

Qwen3 is an instruction-tuned chat model: its tokenizer config ships a
ChatML template (``<|im_start|>role\\n...<|im_end|>``) and it behaves far
more reliably when its input follows that structure than when fed raw,
unstructured text. ``Small_LLM_Model`` only exposes plain-text ``encode()``
though, so this module builds the ChatML string by hand from public
information (Qwen's well-known special tokens) rather than relying on any
private tokenizer internals.
"""


def build_chat_prompt(system: str, user: str) -> str:
    """Format a system/user exchange using Qwen's ChatML markers.

    The returned string ends exactly where the assistant's turn begins, so
    generation continuing from it produces the assistant's reply.
    """
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
