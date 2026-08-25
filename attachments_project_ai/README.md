*This activity has been created as part of the 42 curriculum by ohavari.*

# call me maybe — Function Calling with Constrained Decoding

## Description

This project turns natural-language requests into structured, machine-executable
function calls — e.g. turning *"What is the sum of 40 and 2?"* into
`{"name": "fn_add_numbers", "parameters": {"a": 40, "b": 2}}` instead of just
answering "42" in prose.

The interesting constraint: the model doing the work is **Qwen/Qwen3-0.6B**, a
0.6B-parameter model that is notoriously unreliable at spontaneously producing
valid JSON. Rather than prompting it and hoping, this project implements
**constrained decoding** from scratch: at every generation step, the raw logits
produced by the model are masked so that only tokens which keep the output a
valid, schema-compliant function call are ever selectable. The result is a
pipeline that is **100% guaranteed** to produce parseable, schema-correct JSON,
regardless of how small or unreliable the underlying model is.

The pipeline has two constrained-decoding stages per prompt:

1. **Function selection** — the model picks one function name out of the
   closed set defined in `functions_definition.json` (never a heuristic, never
   an out-of-vocabulary string).
2. **Argument extraction** — the model fills in a JSON object whose keys,
   key order and value types are dictated by the chosen function's parameter
   schema.

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- The `llm_sdk/` package (already vendored in this repository)

### Installation

```bash
make install
```

This runs `uv sync`, which creates a virtual environment and installs
`pydantic`, `numpy`, and the local `llm_sdk` package (and its own
dependencies: `torch`, `transformers`, `huggingface-hub`, `accelerate`).

The first run downloads `Qwen/Qwen3-0.6B` from the Hugging Face Hub
(a few hundred MB); it is cached locally afterwards.

### Running

```bash
uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]
```

By default, the program reads `data/input/functions_definition.json` and
`data/input/function_calling_tests.json`, and writes
`data/output/function_calling_results.json`. Example with explicit paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Or simply:

```bash
make run
```

Other Makefile targets:

- `make debug` — run under `pdb`.
- `make lint` — `flake8` + `mypy` (mandatory flags).
- `make lint-strict` — same, with `mypy --strict`.
- `make clean` — remove caches/virtual environment artifacts.

## Algorithm explanation

Constrained decoding intervenes in the token-by-token generation loop
*before* a token is chosen:

1. The model produces logits for every token in its ~150k-token vocabulary.
2. For every candidate token, we check whether appending its (decoded) string
   to the text generated so far would still be a valid **prefix** of the
   target grammar (either a closed set of function names, or a JSON object
   matching the chosen function's parameter schema).
3. Among the tokens that pass that check, the one with the highest logit is
   selected (greedy decoding) — invalid tokens are effectively masked to
   `-inf` and can never be produced.
4. This repeats until the grammar reports the generated text is *complete*.

This project implements two grammars (`src/grammar.py`):

- **`ChoiceGrammar`**: constrains generation to one of a fixed set of literal
  strings — used to pick the function name.
- **`JSONObjectGrammar`**: built from a function's `parameters` schema, it
  encodes the JSON object as a sequence of segments — literal template
  pieces (`{`, `"key": `, `, `, `}`) interleaved with typed value slots
  (`_NumberValue`, `_StringValue`, `_BooleanValue`). Only the value slots are
  actually "chosen" by the model; the surrounding punctuation is fixed by
  the schema, guaranteeing both syntactic JSON validity *and* schema
  compliance (right keys, right key order, right types) simultaneously.

Because the vocabulary is stored in Qwen's byte-level BPE encoding (spaces
and control characters are remapped to printable placeholder characters,
e.g. a leading space becomes `Ġ`), `src/vocab.py` first decodes every vocab
entry back into its real string form, so grammar validation can work with
plain, human-readable text instead of BPE-internal representations.

### Performance optimization: skipping the model when the answer is forced

A naive implementation calls the model and scans the entire ~150k-token
vocabulary at *every single character* of output — including the parts of
the JSON template that are 100% deterministic (braces, quotes, commas, key
names). That is wasteful: most of a JSON object's characters aren't really
"chosen" by the model at all.

`src/constrained_decoder.py` exploits this: before consulting the model, it
probes the printable-ASCII range against the grammar's `validate()` method.
If **exactly one** character keeps the output valid, that character is
forced — it's appended directly, with no model call and no vocabulary scan.
The (comparatively expensive) full forward pass + vocabulary scan only
happens when more than one continuation is grammatically valid — i.e.
exactly where the model's judgement is actually needed: choosing between
several function names, or generating the digits of a number / characters of
a string. This cuts the number of model forward passes per prompt roughly
in half to a third for typical schemas, since a large fraction of any JSON
object's characters are template punctuation rather than model-chosen
values.

## Design decisions

- **Prompt-based decoder interface**: `generate_constrained()` takes the
  natural-language prompt as a plain string and re-encodes
  `prompt + generated_so_far` via the SDK's `encode()` on every model call,
  rather than manually maintaining a token-id list. `Small_LLM_Model` is
  stateless (no exposed KV-cache), so this is no more expensive than
  incremental bookkeeping, and it avoids subtle bugs from re-implementing
  the tokenizer's own merge rules by hand.
- **Grammar-agnostic decoder**: the forced-character optimization lives
  entirely in `constrained_decoder.py` and only depends on the generic
  `validate(text) -> (is_valid_prefix, is_complete)` contract. Neither
  `ChoiceGrammar` nor `JSONObjectGrammar` needs any special-casing to
  benefit from it.
- **Pydantic everywhere for validation**: `FunctionDefinition`,
  `PromptEntry`, and `FunctionCallResult` (in `src/models.py`) are all
  `pydantic.BaseModel`s, so malformed input JSON is rejected with a clear
  validation error instead of failing deep inside the pipeline.
- **No heuristics**: function selection and argument extraction are both
  driven exclusively by constrained decoding over the LLM's own logits —
  never by keyword matching, regexes, or other "medieval magic".
- **Only the SDK's public surface is used**: `encode`, `get_logits_from_input_ids`,
  and `get_path_to_vocab_file` — no private attributes or methods of
  `llm_sdk` are touched.
- **Bounded value grammars**: `_NumberValue` and `_StringValue` cap how many
  digits/characters they will accept (see Challenges below) so constrained
  decoding is guaranteed to terminate quickly even when the model has no
  good signal for a value, instead of relying solely on the global
  `max_steps` safety net.
- **ChatML-formatted prompts, built by hand**: `src/prompting.py` wraps
  every prompt in Qwen's `<|im_start|>role ... <|im_end|>` turn markers
  (`Small_LLM_Model` only exposes plain-text `encode()`, not a chat-template
  helper). This is plain string construction using Qwen's publicly
  documented special tokens — not a private SDK method — and measurably
  improved instruction-following over raw unstructured text.

## Performance analysis

Measured end to end on this machine (CPU inference, no GPU) with the
provided sample data (5 functions, 11 prompts), via `time uv run python -m src`:

```
Wrote 11 result(s) to data/output/function_calling_results.json
real    0m30.551s
user    0m31.539s
sys     0m1.207s
```

- **Speed**: ~30s for all 11 prompts (including model load) — comfortably
  within the 5-minute budget, with roughly 4.5 minutes of headroom to spare.
- **100% valid JSON**: every output entry parses and matches the target
  function's schema exactly (right keys, right types) — by construction,
  since constrained decoding can never select a token that would break the
  grammar.
- **Accuracy**: 11/11 prompts route to the correct function in the sample
  set. Argument extraction is correct for all prompts with a single,
  unambiguous field per parameter (sums, greetings, string reversal, square
  roots). It is occasionally imperfect on the hardest prompts — e.g. for
  *"Replace all numbers in ... with NUMBERS"* the model produced a regex
  matching only the first number rather than a general `\d+`-style pattern.
  The output is still a valid, correctly-typed function call in every case;
  the imprecision is in the *semantic* quality of one argument value, not in
  structural validity, which is what constrained decoding guarantees.
- The forced-character fast path (see above) is the main lever that keeps
  runtime this low on a 0.6B CPU model with no exposed KV-cache — without
  it, the full vocab scan + forward pass on every single character of every
  JSON template would push runtime much higher.

## Challenges faced

- **A genuine runaway-generation bug, caught by testing, not by inspection.**
  The first end-to-end run didn't just fail slowly — a 2-prompt smoke test
  didn't finish inside a 9.5-minute timeout. Instrumenting the decoder
  (counting model calls, timing each one) showed why: when the model has no
  strong signal for a value (e.g. it picked the wrong function, so the
  prompt has no matching number), an *unbounded* number/string grammar lets
  "one more digit" or "one more character" always be a grammatically valid
  choice, so the model can keep extending it for the full `max_steps=2000`
  budget while the context — and so the cost of every subsequent forward
  pass — keeps growing. The fix was to give `_NumberValue` and
  `_StringValue` (`src/grammar.py`) hard length caps: past the cap, only
  the terminating character stays valid, so a confused model is forced to
  stop instead of stalling. This turned a run that never finished into one
  that completes in seconds even for a misrouted prompt.
- **Function-selection accuracy on a 0.6B model.** Early testing routed
  *"Greet shrek"* **and** the far more ordinary *"Greet john"* to
  `fn_get_square_root` instead of `fn_greet` — a systematic bias, not a
  one-off. Tracing the decoder step by step showed the cause: right after
  `"fn_"`, the single highest-logit *valid token* across the whole
  vocabulary was `"ge"` (a very common BPE token), which happens to
  uniquely complete to `fn_get_square_root` before generation ever reaches
  a state where "greet" and "get" would visibly diverge. Two changes fixed
  it: formatting prompts with Qwen's ChatML turn markers (`src/prompting.py`)
  instead of raw text, and adding one generic worked example to the
  selection prompt to demonstrate the expected input/output pattern. Both
  were validated empirically (A/B tested against the failing cases) before
  being kept — the worked example is what actually closed the gap, taking
  the sample set from 9/11 to 11/11 correct.
- **Byte-level BPE decoding**: Qwen's vocabulary file maps token *strings*
  (not raw UTF-8 text) to ids — every byte is remapped through GPT-2's fixed
  byte-to-unicode table. Building `Vocabulary` in `src/vocab.py` to undo that
  mapping was required before any plain-text grammar validation could work.
- **Unfinished/broken scaffolding**: the initial grammar module contained an
  abstract method with no body (an actual Python `SyntaxError`, so the
  module couldn't even be imported) and an incomplete, unused trie class;
  the initial `__main__.py` used a placeholder `process_prompt` that always
  returned the first function with empty arguments; `function_selector.py`
  and `argument_extractor.py` were empty files; the `.gitignore` and
  `README.md` were empty; `output/` and stray `__pycache__/*.pyc` files were
  committed to git. All of this had to be fixed/completed/untracked before
  the pipeline could run at all.
- **Only scalar parameter types are modeled**: `JSONObjectGrammar` currently
  supports `number`/`float`/`integer`/`int`/`boolean`/`bool`/`string` (all
  types used in the provided `functions_definition.json`). An unrecognized
  type falls back to treating the value as a string rather than crashing,
  but nested `array`/`object` parameter types are not specially handled.

## Testing strategy

- **Static checks**: `make lint` (flake8 + mypy with the mandatory flags)
  and `make lint-strict` (`mypy --strict`) both run clean.
- **End-to-end run** against the provided `data/input/` sample files,
  followed by manual inspection of `data/output/function_calling_results.json`
  for JSON validity, correct function names, correct parameter keys, and
  correctly-typed values.
- **Edge cases exercised via the sample prompts**: multi-digit numbers
  (`"What is the sum of 265 and 345?"`), multiple functions with the same
  argument shape (`fn_add_numbers` vs. `fn_get_square_root`), string
  arguments containing quotes and punctuation
  (`Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS`), and
  functions with three parameters of the same type
  (`fn_substitute_string_with_regex`).
- **Graceful error handling**: `src/io_utils.py` raises a `DataLoadError`
  with a clear message on missing files or invalid JSON, instead of
  crashing; `src/__main__.py` catches `FunctionSelectionError` /
  `ArgumentExtractionError` per-prompt so one bad prompt doesn't abort the
  whole run.

## Example usage

```bash
$ make install
$ uv run python -m src
Wrote 11 result(s) to data/output/function_calling_results.json
```

Example entry from the output file, for the prompt
`"What is the sum of 2 and 3?"`:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": { "a": 2, "b": 3 }
}
```

## Resources

- [Function calling — OpenAI docs](https://platform.openai.com/docs/guides/function-calling) — the
  general concept this project reimplements from first principles.
- [Guiding Text Generation with Constrained Decoding (Hugging Face blog)](https://huggingface.co/blog/constrained-beam-search) —
  background on logit masking during generation.
- [GPT-2 `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py) —
  source of the byte-to-unicode table used to decode Qwen's byte-level BPE
  vocabulary in `src/vocab.py`.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).
- [Pydantic docs](https://docs.pydantic.dev/) — used throughout `src/models.py`
  for input/output validation.

**AI usage**: An AI coding assistant (Claude Code) was used to review the
provided project subject, audit the existing scaffolding for bugs (it found
and fixed a `SyntaxError` in `src/grammar.py` and an incomplete/dead trie
class in `src/vocab.py`), implement the missing `function_selector.py` and
`argument_extractor.py` modules, wire the real generation pipeline into
`__main__.py` (replacing a placeholder that always returned the first
function with empty arguments), add the forced-character performance
optimization to `constrained_decoder.py`, fix the project's dependency list
(`accelerate` is required by the current `transformers` version for model
loading), and write this README. It also ran the pipeline end to end, found
(via instrumentation, not guessing) that unbounded number/string grammars
let a confused model stall for the full generation budget, added the
length caps in `src/grammar.py` that fix it, found that raw-text prompts
caused a systematic function-selection error, and fixed it by adding
ChatML formatting and a worked example (`src/prompting.py`,
`src/function_selector.py`) — validating each fix by re-running against the
sample data before keeping it. All generated code was reviewed, run
end-to-end against the sample data, and lint/type-checked before being
committed.
