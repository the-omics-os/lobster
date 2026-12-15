# Testing Plugins and Scientific Outputs — Lobster AI 1.3

Passing a structural check is not scientific qualification. Test the actual tool,
data transformation, refusal and saved-file outcome using representative inputs.
Run only the scope approved for the task; keep provider calls and external network
out of unit/contract tests.

## Focused Commands

```bash
uv run pytest packages/lobster-domain/tests/ -m contract -v
uv run pytest tests/unit/test_my_feature.py -v
uv run pytest tests/unit/test_my_feature.py::test_specific_case -v
lobster validate-plugin ./packages/lobster-domain/
```

The domain/test paths are placeholders for your package. External plugin authors
run the generated package's `tests/` from its directory with the shared
interpreter: `cd lobster-domain && ../.venv/bin/python -m pytest tests/ -m contract -v`,
or `python -m pytest ...` with that venv active. Do not use `uv run` (with or
without `--active`) there: it treats the plugin folder as its own project, writes
a `uv.lock` and syncs dependencies. Use the same environment for the engine,
installed editable plugin and test runner. Do not start with
unbounded parallelism or the full suite when a small focused check is sufficient.

## Static Validator vs Executed Tests

`lobster validate-plugin` runs ten checks. Nine read source without importing it:
package structure, entry points, config position, factory signatures,
metadata/provenance declarations, imports and figure-contract declarations. Check
10 (prompt size) imports the package and builds each agent with an inert model,
so it runs the package's code: validate only code you trust. It measures only a
package installed from that folder; otherwise it warns. It never executes tools. Both it and `AgentContractTestMixin`
fail hollow provenance (`ir=None`); the mixin also rejects unreadable tool source.

The bundled skill `scripts/validate_plugin.py` runs the installed engine's
`lobster validate-plugin`, so both give the same checks and exit code.
Neither command produces an assurance about scientific correctness.

The validator reads test declarations without running them. It recognizes
`FigureToolCase`, `ToolCase`, `RecordedResponseCase`, `ChainStep`, package-local
recipe helpers that the tests call, and kit skip declarations. A declaration it
cannot read as a literal is a warning, not a pass. Passing these presence checks
does not mean the cases ran. In one narrow case it defers to the kit: when a
`ToolContractTestMixin` class has a nonliteral case or skip, the literal names in
that class's `expected_tools` pass with a warning that names
`test_tool_contract_coverage`, which enforces coverage when the tests run.
All-literal mismatches and `FigureContractTestMixin` checks are unchanged.

Metadata assigned to `enable_sync_fallback(tool)` (the core identity helper) is
read as the original tool's metadata; other wrappers the reader does not know
stay subject to its limits. A tool that a dependency flag or a failed import
leaves unbound fails the guard check: keep the tool bound and refuse with an
install hint. A service availability flag that only changes behavior inside a
bound tool is not a missing tool. The command validates agent plugins: a
package needs `lobster.agents` entry points, so a provider-only or TUI-only
distribution is not an agent plugin.

## Agent/AQUADIF Contract

Use the current attribute names:

```python
import pytest
from lobster.testing.contract_mixins import AgentContractTestMixin


@pytest.mark.contract
class TestDomainContract(AgentContractTestMixin):
    agent_module = "lobster.agents.domain.domain_expert"
    factory_name = "domain_expert"
    is_parent_agent = False
    tools_required = True
```

`agent_module` contains AGENT_CONFIG; optional `factory_module` is used when the
factory lives elsewhere. `factory_name` is the actual function name.
Do not substitute `agent_name` or `factory_function` as test configuration.

The mixin checks factory parameters, AGENT_CONFIG, tool metadata/categories,
provenance calls, independent metadata objects and collection schemas. It rejects
deprecated `handoff_tools`; factories use `delegation_tools`. When
`is_parent_agent=True`, the minimum is IMPORT + QUALITY + (ANALYZE or DELEGATE).
Do not label a missing scientific tool tested by disabling a gate. The scaffold
generates `tools_required = True`; working plugins keep it.

Mock inference construction through the real factory's source path when needed.
A MagicMock graph or manually fabricated tool list does not demonstrate what the
real factory exposes.

## Executed Figure Contract

Use `FigureContractTestMixin` and `FigureToolCase` from
`lobster.testing.contract_mixins`. The test kit creates a fresh real DataManagerV2,
builds the actual factory, invokes the tool as a tool call and observes figure/
filesystem behavior. A case has:

```python
FigureToolCase(
    tool_name="analyze_domain",
    args={"modality_name": "example"},
    setup=store_small_real_input,
    assert_success=assert_expected_scientific_output,
    label="representative domain input",
)
```

This describes the case shape, not a runnable test: implement both fixture
functions and use an exposed tool's real argument schema.

- `setup(dm, monkeypatch)` runs before factory construction. Store a small real
  modality and patch external services/inference here; patches survive through
  invocation and assertions.
- `assert_success(reply, dm)` must reject returned error strings and verify actual
  expected values, metadata, new modalities or IR. A reply substring alone is a
  scaffold smoke check, not a scientific test.
- `figure_tool_cases()` supplies representative valid invocations. Coverage is
  over tools observed in those setups, not every possible factory configuration.
- Every ordinary tool with a provenance-required primary category needs a case
  or a nonempty reason in `figure_contract_skips`.
- Transitional figure producers cannot be skipped and need a **saving** case.
  `args={"save_plot": False, ...}` is a preview and does not count as that case.
- Preview/ordinary-tool cases must not stage/save/write a figure. Producers also
  must not alter the analysis dataset while drawing.
- `suggests_templates` entries must resolve in the installed template catalog.
  Coverage reports distinguish cases, skips, uncovered categories and excluded
  trusted submitters; a reported skip is not tested behavior.

Use the generated `test_contract.py` as the structural starting point. Replace
its placeholder input and reply checks with domain fixtures and assertions.

For a native visualization tool such as `create_qc_plots`, direct invocation
requires a full ToolCall, not bare `tool.invoke(args)`:

```python
reply = tool.invoke({"name": tool.name, "args": {"modality_name": "qc_assessed"},
                     "id": "draw_qc_1", "type": "tool_call"})
```

Here `tool` is the selected tool from the real factory; the envelope injects the
call ID, not an invented scientific argument. An underlying service callable is
a different interface.

## The Tool Error Reply (stable protocol)

Every tool that cannot do its work ends in one error reply, inside a
`ToolMessage` whose `status` is `"error"`:

```text
Tool error (refused): cannot cluster modality 'pbmc_x'
Why: no modality named 'pbmc_x' is loaded.
Next step: Call the tool again with one of the loaded modalities.
Valid values: pbmc_raw, pbmc_filtered
```

`refused` means a guard said no; `failed` means something broke, and its next
step is always "Do not repeat the same call. Tell the user what failed, or use a
different tool or different arguments." `Valid values` is optional and lists at
most 20 values, then "and N more". Each field is one line; a failure's `Why` is
`<ExceptionType>: <first line>`, never a traceback.

The protocol is public and stable. `lobster.core.tool_contract.protocol` (standard
library only) holds the prefixes (`REFUSED_PREFIX`, `FAILED_PREFIX`, `WHY_LABEL`,
`NEXT_STEP_LABEL`, `VALID_VALUES_LABEL`), `render_tool_error_text` and
`parse_tool_error`, which returns a `ToolErrorReply` or `None`.

```python
from lobster.core.tool_contract.errors import ToolRefusal, require_modality

adata = require_modality(data_manager, modality_name)  # refuses, lists loaded names
if group_column not in adata.obs:
    raise ToolRefusal(
        f"cannot compare groups in '{modality_name}'",
        f"obs has no column '{group_column}'.",
        "Call the tool again with one of the obs columns.",
        valid_values=sorted(adata.obs.columns),
    )
```

The rule for tool bodies: **never return error text from a blanket
`except Exception`.** A guard raises `ToolRefusal(what, why, next_step,
valid_values)`; anything else is left to rise. The graph wraps every tool with
`apply_tool_contract` (`lobster.core.tool_contract.apply`), which logs the
traceback and turns the exception into a `ToolFailure` reply, turns bad
arguments into a refusal that names the fields, and lets interrupts, inference
refusals and a retired model pass.

## Executed Tool Contract (contract kit)

`ToolContractTestMixin` (`lobster.testing`) runs every tool of one agent and
checks what the tool does, not what it declares. It replaces the agent's
`FigureContractTestMixin` class and runs the figure checks too.

```python
import pytest

from lobster.testing import ToolCase, ToolContractTestMixin, stores


@pytest.mark.contract
class TestDomainExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.domain.domain_expert"
    factory_name = "domain_expert"
    expected_tools = {"assess_domain_quality", "cluster_domain", "list_domain_data"}

    def tool_cases(self):
        return [
            ToolCase("cluster_domain", {"modality_name": "cells"},
                     stores("cells", small_adata()), assert_clusters,
                     writes=("obs:leiden", "uns:leiden")),
            ...
        ]
```

Mark every contract class with `@pytest.mark.contract`: the kit does not apply
the marker, and `-m contract` selects only marked classes.

Each call runs the real factory on a fresh `DataManagerV2`, with the tool
wrapped by `apply_tool_contract`, inside three doubles:

- **No network.** Any IP connection (localhost included) or name lookup is
  refused and fails the case.
- **A fake model.** `LLMFactory.create_llm` returns a model that answers only
  from the case's `model_replies`. The count must be exact: a tool that calls
  the model without replies, or leaves replies unused, fails.
- **Recorded replies.** `requests`, `httpx` and `urllib` answer from a
  `RecordedResponseCase`; any other request fails the case.

Class attributes:

| Attribute | Meaning |
|---|---|
| `expected_tools` | every tool the factory binds, Utility tools included (not the handoff tools or the shared code tool) |
| `optional_tools` | `{tool: module}`: the tool may be absent only while the module does not import |
| `tool_contract_skips` | `{tool: Skip(reason, why, ...)}`, the only way a bound tool goes without a case |
| `prompt_allowed_names` | `{name: reason}` for tool-like names the prompt may use that are not bound |
| `parent_minimum_waiver` | reason a parent has no IMPORT or QUALITY tool; printed in the report |

Cases: `ToolCase` (a `FigureToolCase` plus `writes`, `model_replies` and
`new_feature_axis`), `ChainCase` of `ChainStep`s, `ParamEffectCase` and
`RecordedResponseCase` with `RecordedResponse` bodies (at most 64 KB, kept under
`tests/fixtures/recorded/`). `stores(name, adata)` is a ready setup.

`ToolCase.removes=("name", ...)` declares exact Utility removals; every other modality must stay unchanged, and the coverage report lists the declaration and case label.
`ToolCase.new_row_axis="why"` declares a Preprocess row union; inputs stay unchanged, X/counts are compared on unambiguously matched row/column labels, and the coverage report lists the reason.
`ToolCase.row_aggregation="why"` (also on `ChainStep`) declares Preprocess count-sum groups with new row labels, not a row union. The reason must be a non-empty string, cannot combine with either other axis declaration, and requires a callable `assert_success`. That assertion must independently check every group's exact count vector and any retained count representation against the actual selected input source, including its feature labels and order; shape-only assertions do not establish correct sums. The kit still requires a new nonempty output, the ordered feature axis of an input (or its recorded count source), and unchanged inputs. Provenance, figure and isolation checks remain. Tool and chain labels/reasons appear separately in coverage. Without this declaration, ordinary Preprocess and row-union value checks are unchanged.
`RecordedResponseCase.failure_writes=("status/*.json", ...)` permits only declared workspace-relative recovery files on bad replies, is listed in coverage, and never permits modality changes, logged steps, links or file deletion; good replies keep the usual checks.
`RecordedResponseCase.new_feature_axis="why"` applies the existing Preprocess feature-axis declaration to the successful recorded body. The success assertion must check the actual mapped feature labels/order and exact count values, including merged columns and retained counts; input immutability and preserved rows remain checked. Coverage lists the recorded-success label and reason. HTML, truncated-body and 429 variants keep every no-side-effect check; this declaration never applies to them.
For tools with `provenance=True`, only validated DataManager-internal records may omit IR: `import_anchor` needs a truthy `parameters.loaded_file.anchored` and a modality name; `save_dataset` needs a confirmed anchor for that same name in the same call. Both also require the immediate caller's code to be the corresponding DataManager method; coverage lists these two names. Other steps of an obligated tool still need IR, and internal records alone do not satisfy that duty. Tools with `provenance=False` have no IR check.

| Test | What fails it |
|---|---|
| `test_figure_tool_cases_hold` | a ToolCase errors, its `assert_success` fails, a figure check fails, the category rule fails, a logged step does not render to code that parses, or the case reaches the network or the model unexpectedly |
| `test_tool_contract_coverage` | a bound tool has no ToolCase, no recorded case and no valid Skip |
| `test_tool_inventory` | the bound tools differ from `expected_tools` |
| `test_error_shape` | a call with an unknown modality (one probe modality loaded) does not return the refused reply naming the loaded modality, or stores data, logs a step or writes a file |
| `test_prompt_names_bound_tools` | the prompt names a tool-like word that is not bound and not allowed |
| `test_parent_and_handoffs` | `is_parent_agent` disagrees with `child_agents`, a child is not registered, a handoff name differs from the graph's `handoff_to_<child>`, or a parent lacks IMPORT + QUALITY + (ANALYZE or DELEGATE) without a waiver |
| `test_chain_cases` | a parent has no chain, a step fails, or a later step passes an optional argument |
| `test_param_effect_cases` | a Filter tool has no case, both values give the same `observe(dm, reply)`, or a `reply_numbers` value is missing from the reply |
| `test_recorded_response_cases` | the recorded body fails, or an HTML page, a body cut in half or a 429 does not end in the error reply, or leaves a modality, a step or a file |

The category rule is the one of the tool's primary category:

| Category | Rule |
|---|---|
| Import | creates a modality (or refuses) |
| Quality | `X` of every modality unchanged; a new modality has an input's `X` |
| Filter | the result's rows and columns are a non-empty subset of the input; kept rows and columns keep their `X` values; the counts before and after are in the reply |
| Preprocess | a new modality; inputs unchanged; counts kept (below) |
| Analyze | writes the keys in `writes` (`"obs:leiden"`, trailing `*` allowed); an undeclared new key fails; `X` and existing keys unchanged |
| Annotate | only new obs or var columns; a new uns key, or an input's uns key with a new value, only when declared in `writes` |
| Utility | no modality added, removed or changed; a call that adds a non-empty workspace file, changes or removes one (queues included), or changes `metadata_store` logs one step for its own tool name with an IR that is not None |

`uns["lineage"]` and `uns["provenance"]` are bookkeeping and not compared.

Counts kept, exactly: the input has counts when it has `layers["counts"]` or
`raw`, or when its `X` is non-negative, finite and integer-valued. The output's
`layers["counts"]` (else its `raw`) must then equal those counts by value on the
shared rows and columns. Float intensities and already normalised data are not
counts; nothing must be kept, because the input stays unchanged. A tool that
aggregates features (peptides to proteins) sets `new_feature_axis="why"` on its
case: the output must keep the input's rows, the counts are not compared, and
the case is listed in the report.

Skip reasons (`SkipReason`), and no others:

- `NETWORK`: valid only with a `RecordedResponseCase` for the same tool.
- `OPTIONAL_DEPENDENCY`: `dependency` names a module or an executable. While it
  is missing, the kit calls the tool once (`args`, `setup`) and expects the
  refused reply naming it, so the tool needs a guard that raises `ToolRefusal`
  with the install step (a failed `ModuleNotFoundError` reply does not pass);
  once installed, the skip fails as stale.

For clients the HTTP patches do not reach (ftplib, GEOparse, Entrez), set
`replace_function` to the dotted path of the function that fetches the body.
For embedding search, `use_fake_vector_service(monkeypatch, terms)` from
`lobster.testing.contract_doubles` installs a word-overlap ranker; call it in
`setup`. The kit never calls `pytest.skip`, and a factory that cannot be
imported fails. Every test lists all problems, one line each:
`agent · tool · rule: what was seen`.

## Scientific and IR Tests

For every service/tool, check:

1. The return tuple contains the expected data, statistics and real AnalysisStep.
2. Input data is unchanged unless mutation is an explicit contract.
3. Values, identifiers, layers and relevant metadata match expected outputs.
4. Parameters in IR correspond to the operation actually executed.
5. Replaying executable IR on a copy produces the same relevant transformation;
   record-only `replayable=False` steps are treated as records, not transformations.
6. Invalid/empty/nonfinite data and missing biological metadata are refused.
7. Randomness is seeded or outcomes retained, and output files are discovered by
   returned paths rather than assumed current-directory globs.

`AnalysisStep` uses `operation` and `parameters`, not `activity_type`/`params`.
Do not invent a `+` operator for composing IR. The helper
`lobster.testing.provenance_replay.replay_ir` executes a recorded template for
comparison; inspect the helper's source/signature before using it in a new test.

### Counts and GEO

Test both valid raw-count input and normalized/log input that must refuse.
When `layers['counts']` exists but is invalid, DESeq2 must refuse rather than use
`X`. Include sparse/dense forms and sample identity preservation where relevant.
Numeric count validity alone does not prove upstream raw-count origin.

For `data_requirement="gene_counts"`, cover no candidate, ambiguous selection,
incomplete/sample-mismatched data and value fidelity. Do not mark a handled
refusal as a successful download.

### Saved Figures and Templates

Assert actual save outcomes and saved revision identity, not object existence.
Check explicit submission, failed-code no-save, preview no-save, edit parent
preservation, source/config behavior and unsubmitted-figure warnings. Include
pending confirmation: it is uncertainty, not a definitive no-save or confirmed
save. Export tests should distinguish view-package contents from omitted lifecycle
artifacts and unsupported legacy files.
Template fixtures should cover Plotly validity, input immutability, declared
parameters, stable IDs where applicable and house style. Drawing must not rerun
an upstream scientific model merely to produce a chart.

## Privacy and Inference Refusals

Test propagation of typed `InferenceRefused` through broad recovery handlers.
Do not log raw SDK bodies or leak credentials when failures are wrapped.
Privacy tests need assertions against their approved outward fields, not a claim
that all system logs are sanitized. Provider requests are never made implicitly
as part of a documentation or contract inspection task.

## Report What Actually Ran

Record commands and outcomes, including skips, warnings and limits. Keep these
categories separate: source inspection, plugin validation, executed contract,
scientific fixture comparison, notebook execution and live integration. A pass
in one category does not establish another.
