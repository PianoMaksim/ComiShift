# Local translation backends

## Ownership

| Concern | Owner |
| --- | --- |
| Prompts, message order, response schema, and parsing | [`llm_translation_contract.py`](../../ballontranslator/modules/translators/llm_translation_contract.py) |
| Request snapshots, retries, history, and compaction | [`trans_llm.py`](../../ballontranslator/modules/translators/trans_llm.py) |
| Qwen local endpoint validation, Chat Completions client, and cancellation | [`llm_chat.py`](../../ballontranslator/modules/llm_chat.py) |
| Profiles and defaults | [`llm_profiles.py`](../../ballontranslator/utils/llm_profiles.py), [`config.py`](../../ballontranslator/utils/config.py) |
| Sakura and GalTransl templates, line validation, and native Ollama requests | [`trans_local_novel.py`](../../ballontranslator/modules/translators/trans_local_novel.py) |
| Same-page comparison snapshots and name-table retranslation | [`portable_compare.py`](../../ballontranslator/modules/translators/portable_compare.py) |
| Bundled model identifiers, service address, and unload confirmation | [`portable_models.py`](../../ballontranslator/utils/portable_models.py) |
| History selection, glossary, and context budgeting | [`context/`](../../ballontranslator/modules/context) |
| Workers and request validity | [`module_manager.py`](../../ballontranslator/ui/module_manager.py) |
| Project completion and saved context | [`proj_imgtrans.py`](../../ballontranslator/utils/proj_imgtrans.py) |
| Context editing | [`llm_context_editor.py`](../../ballontranslator/ui/llm_context_editor.py) |

GUI and headless page translation share the same lifecycle. Workers preprocess
blocks, validate and assign translations, mark completion, and save pending
context. `ProjImgTrans` owns the saved page state. A comparison works on copies
of the page's blocks and releases each model after its column. A name-table
retranslation uses the selected model and a temporary glossary for that box.

## Profiles and backends

All three built-in translators use the bundled Ollama at
`http://127.0.0.1:18434`. `LLMTranslator` sends Qwen requests through
`/v1/chat/completions`. Before creating or reusing the client, the transport
validates the `local-manga` profile, its OpenAI-compatible backend, local base
URL, model ID, per-request model overrides, and proxy setting. The client uses
a dummy key, a direct connection, and disables redirects. Earlier provider
profiles and throttle values remain readable for settings compatibility.

`LocalSakura` and `LocalGalTransl` each build their own raw prompt and call
`/api/generate`. Each response must supply one nonempty translation per
nonempty source line, in order. The translator can split a group and retry on
a length or line-count failure, or when Ollama reports its token repeat limit.
It returns the page's translations after all groups pass validation and
restores the original block and line boundaries. A final single-line length,
format or repetition failure raises `PageTranslationError`. The block
wrapper maps its position back to the page for review. Service, endpoint and
configuration failures still require attention before proceeding.

For Japanese to Simplified Chinese, punctuation-only inputs bypass inference
after source substitutions. Sakura and GalTransl omit individual physical lines,
Qwen omits whole punctuation blocks while preserving joined dialogue groups.
All three pass the restored text through the existing substitutions and
`manga_punctuation()` settings, including ellipsis and comma handling.
Even a single kana such as ッ still needs translation. If Sakura returns
empty or multiple lines for an isolated short utterance with prior context,
it retries once without the preceding dialogue, keeping the active glossary.

## Qwen request contract

Nonempty source units receive IDs `1..N`. The prompt requests a JSON object
with numeric string keys and the parser checks that the IDs cover all units.
Keep the prompts, response schema, history examples, and parser in agreement.
The accepted response shapes are defined in `parse_translation_response()`.

Blocks in joined speech bubbles (`dialogue_groups()`, the same test that evens their
font sizes) share one ID at their first block's position: the source is an array of
parts and the answer must be an array of exactly as many strings. Splitting a page
for the output limit never separates parts. Translations return in block order;
history examples stay one ID per block. History restores the original order after
grouping or splitting and fills skipped punctuation slots with their source text.
A split request contributes a page only when every part has succeeded.

After parsing, `misaligned_translations()` compares each item's length with the
page's typical translated-to-source ratio. An item that gained length while a
neighbour within two items lost it suggests one line's meaning landed in another
box. Flagged items and their neighbours are translated once more with the rest of
the page as read-only context; the retry is kept only when fewer items are flagged.
It never advances history. The chapter's layout review (`排版复核.json`) applies the
same check to every translator's result, so what remains marks the page for review.

An optional `page_summary` is generated before translations, but parsing accepts
either field order. A malformed summary does not discard valid translations.
Full-page Vision/Summary requests for textless pages require only a usable summary.

Messages keep stable context before current-page material:

```text
system: translation contract + profile instructions
system: complete glossary, then compact memory       # when enabled
user/assistant: completed-page example pairs          # +history
user: saved summaries + current input + matching glossary + image
```

The contract owns language, IDs, and response shape; profile instructions control
style and wording. Vision uses the Translator model and current page image while
preserving block IDs. Ordinary retries reuse frozen inputs.

## Qwen history and saved context

`page` mode sends no prior-page examples. `+history` adds chronological,
glossary-free pairs with page-local IDs. Eligible pages precede the current page,
are marked translated, and have translations for every source block. Explicit
target-language metadata must match; older projects without it remain compatible.
Project filenames are not sent.

History advances sequentially after successful full-page translation, including
selections covering every source block. Partial selections may read history but
cannot advance it or save generated summaries. Completion follows postprocessing
and assignment; full-page retries clear prior completion first. Page jumps,
project reloads, or relevant source, summary, and setting changes rebuild history.

Pages completed in the active run contribute their original response translations;
postprocessing and translation edits do not rewrite those examples. New runs use
saved translations. Page eligibility, source, language, and summaries remain
subject to validation.

Summary is independent of history mode. Saved summaries through the current page,
including incomplete or textless pages, can guide translation. Existing summaries
are retained unless overwrite is enabled; generated replacements remain pending
until page completion. Context already represented by history or compact memory
is omitted from requests without deleting project records.

Compact memory is a separate project record rendered before history. Compaction
uses the Translator model to merge uncovered summaries before budget eviction and
after the final page. Coverage metadata prevents repeated compaction. Successful
pre-translation compaction is saved before the next request; exhausted failure
stops the run.

In-flight summary and memory writes must preserve concurrent user edits or clears.
These records are independently owned: editing one does not regenerate or
invalidate the other.

## Budget, caching, and glossary

The context budget covers saved summaries and bilingual history. The current
summary is reserved; older summaries and whole history pages share the remainder.
Memory, current input, glossary, image, instructions, and output are outside this
budget, but still subject to the provider's complete-request context limit.

Qwen translation logs include token usage and cache diagnostics when Ollama
supplies them. History selection and eviction use the project state and
configured budgets regardless of cache hits.

[`glossary.py`](../../ballontranslator/modules/context/glossary.py) owns UTF-8
JSON/TSV/TXT parsing. `Matching` uses case-insensitive literal source matches.
The chapter glossary also checks person names at each occurrence. The shared
[`name_spans`](../../ballontranslator/utils/japanese_names.py) checks kana
boundaries before suppressing a shorter name. Thus あいから matches あい even
when あいか is known. A title can establish the end of そうた in そうたくん,
except when the dictionary treats the entire expression as one word (たくさん).
ASCII names match independently of case and adjacent Japanese text, but Alice
does not match MALICE. `All` keeps multi-character entries in the stable system
message. In both modes a single character needs name evidence at its own
position outside a longer name, even inside grouped OCR items.
An empty path disables the glossary;
unreadable or malformed files and conflicting targets fail explicitly. See the
[parser tests](../../tests/test_translator_glossary.py) for formats and ordering.

## Failures and extension points

In a chapter queue or when Ollama's context size is known, the text-only path
with summary memory disabled can halve a page at translation-unit boundaries
after an output or context limit. Optional summaries and whole history pages
can be dropped during context recovery. Required current context is preserved.

The queue also splits a passage when Ollama returns HTTP 500 with
`token repeat limit reached` in the error message. An unsplittable request
over any of these limits leaves a page warning and allows later pages to run.
Only a single source block gets a box number. Output and repetition limits
during an optional alignment recheck preserve the complete first reply.
Connection failures and other HTTP errors stop the worker. Its exit code
tells the parent queue to pause pending chapters and run the normal model
release check. The user can requeue chapters after restoring the service.

`LLMChatRequester` checks the run's cancellation token before and after client
setup and again when the request returns or raises. This prevents a stale reply
from reaching the parser or a replacement run. Length-limited replies raise
`LLMOutputLimitError`. Diagnostics for malformed replies can contain project
text.

Keep request contracts in the builders and parsers, history and glossary policy
in the translator and `context/`, and persistence in the project.

| Boundary | Focused tests |
| --- | --- |
| Profiles and persistence | `test_llm_profiles.py`, `test_proj_imgtrans_translation_context.py` |
| Contracts, context, and retries | `test_llm_translation_*.py`, `test_llm_translator.py`, `test_llm_chat.py` |
| Glossary | `test_translator_glossary.py` |
| Local address, proxy, model overrides, redirects, and cancellation | `test_portable_requests.py`, `test_portable_policy.py` |
| Sakura and GalTransl templates, history, and page rollback | `test_local_novel_translator.py` |
| Postprocessing in the editor, name table, and comparison | `test_manga_punctuation.py` |

From the `app` directory, run the affected modules with the bundled interpreter.
For example, `python -m tests.run_suite -j 4 test_portable_requests test_local_novel_translator test_llm_translator`
uses the repository's isolated test runner.
