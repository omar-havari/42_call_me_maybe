"""Vocabulary loading and byte-level decoding for the LLM's tokenizer.

Qwen (like GPT-2) uses byte-level BPE: vocab.json maps token *strings* to
ids, but those strings are not literal UTF-8 text — every byte has been
remapped through a fixed 256-symbol table so that whitespace/control bytes
become printable characters (e.g. a leading space becomes 'Ġ'). This module
undoes that remapping so we can do plain string comparisons against real
text when building the constrained-decoding grammar.
"""

import json
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    """Build the fixed GPT-2 byte<->unicode mapping.

    Returns a dict mapping every possible byte value (0-255) to a printable
    unicode character. This is the same table used internally by GPT-2/BPE
    tokenizers (Qwen included) to represent arbitrary bytes as vocab
    entries. See: https://github.com/openai/gpt-2/blob/master/src/encoder.py
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs.copy()
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class Vocabulary:
    """Maps token ids to their real (decoded) string form, with fast prefix lookup."""

    def __init__(self, vocab_path: str | Path) -> None:
        """Load vocab.json and build id -> real string mappings.

        Parameters
        ----------
        vocab_path: str | Path
            Path to the tokenizer's vocab.json, as returned by
            ``Small_LLM_Model.get_path_to_vocab_file()``.
        """
        self._byte_decoder: dict[str, int] = {
            v: k for k, v in _bytes_to_unicode().items()
        }

        with Path(vocab_path).open("r", encoding="utf-8") as f:
            raw_vocab: dict[str, int] = json.load(f)

        self.id_to_string: dict[int, str] = {}
        for token_str, token_id in raw_vocab.items():
            self.id_to_string[token_id] = self._decode_token(token_str)

        self.vocab_size = len(self.id_to_string)

    def _decode_token(self, token_str: str) -> str:
        """Convert a raw byte-level vocab entry into its real string form."""
        try:
            byte_values = bytes(self._byte_decoder[c] for c in token_str)
            return byte_values.decode("utf-8", errors="replace")
        except KeyError:
            # Special tokens (e.g. <|endoftext|>) aren't byte-encoded; keep as-is.
            return token_str

    def string_for(self, token_id: int) -> str:
        """Return the real string form of a token id, or '' if unknown."""
        return self.id_to_string.get(token_id, "")

class _TrieNode:
    """A single node in the token-string trie."""

    __slots__ = ("children", "token_ids")

    def __init__(self) -> None:
        self.children: dict[str, "_TrieNode"] = {}
        self.token_ids: list[int] = []  # ids whose string ends exactly here

     
