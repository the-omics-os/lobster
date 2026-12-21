# Scaffold and Validation — Lobster AI 1.3

Generate new agent packages with the installed engine's scaffold command. Do not
manually construct namespace boundaries, entry points or placeholder contract tests.

## Prerequisites

```bash
which lobster
lobster --version
```

Use an engine environment containing the expert builder and executed contract kit
(1.3.8 or the corresponding source checkout). If missing, get permission before setup:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'lobster-ai[anthropic]>=1.3.8,<2'
```

When the deprecated npm `@omicsos/lobster` (which installs a `lobster` command) is
also present, use `.venv/bin/python -m lobster` to address the local engine
explicitly. Engine and plugin must share the development environment.

## Generate

```bash
lobster scaffold agent --name domain_expert --display-name "Domain Expert" \
  --description "Analyze the selected biological domain"
```

Install the package before you validate it (see
[Install and Discover](#install-and-discover)): check 10 measures only a
package installed from that folder.

| Flag | Meaning |
|---|---|
| `--name` | Required snake_case agent identifier |
| `--display-name` | Required display label |
| `--description` | Required capability description |
| `--children` | Comma-separated child agent names |
| `--output-dir`, `-o` | Destination; defaults to current directory |
| `--author-name` | Package author; default Lobster AI Community |
| `--author-email` | Author email; default community@lobsterbio.com |

`--tier` is a hidden deprecated option, not a plugin access-control mechanism.
For an in-repository plugin, choose `-o packages/`. Child generation wires the
parent config and each child's entry point, state, prompt, separate tool module and
contract tests. A child initially lists modalities only; replace that example with
child-specific operations rather than copying the parent's tools.

## Generated Files

```text
lobster-<domain>/
  pyproject.toml
  README.md
  lobster/agents/<domain>/
    <agent_name>.py
    shared_tools.py
    state.py
    config.py
    prompts.py
    __init__.py
  tests/
    conftest.py
    test_contract.py
    test_<child_name>_contract.py  # when --children is used
```

Each child also has `<child_name>.py` and `<child_name>_tools.py`. Generated
factories call `build_expert`, preserving inference bindings, callbacks and the
optional graph store. Code-tool access is not enabled by the scaffold.

Shared `lobster/` and `lobster/agents/` namespace boundaries have no `__init__.py`.
The optional domain initializer must stay cheap and avoid eager agent imports.

The generated `pyproject.toml` uses `lobster-ai>=1.3.8,<2`: the generated code imports the expert builder and the tool contract, which are new in 1.3.8. Keep engine and plugin in the same environment and validate against the version that will run the plugin.

## Replace Placeholders, Not the Contract

- Implement real domain services and validate their scientific assumptions.
- Fill tool schemas/docstrings and AQUADIF metadata/tags after `@tool`.
- Produce real AnalysisStep IR; placeholder comments are not replay code.
- Keep AGENT_CONFIG above heavy imports and factory dependencies lazy.
- Customize decision trees, not a duplicate tool-name catalog in the prompt.
- Replace generated matrix examples and their assertions together with small
  domain inputs and assertions against actual scientific output.

The working examples read an existing H5AD file into a new modality, report matrix
dimensions, retain per-feature means in `var`, and list modalities. Dimensions are
not domain-specific QC, and means are not statistical inference. Missing input,
unsupported methods and attempts to replace an existing summary refuse instead of
claiming success. Each successful provenance-required call records executable IR
and its canonical agent name.

Generated `test_contract.py` uses `AgentContractTestMixin` with tools required and
`ToolContractTestMixin` with an exact inventory and `ToolCase` entries. The kit runs
the real factory on a real DataManagerV2, checks data and IR, blocks unrecorded
network/model calls, and tests unknown-modality refusals. A parent also has an
import → inspect → summarize chain; each child gets its own contract file.
Ordinary analysis tools must not stage/save figures. Extend the inventory, cases
and data assertions when adding domain operations. Transitional producers require
saving cases; previews are not saving cases. See [testing.md](testing.md).

## Install and Discover

After installation permission and dependency review:

```bash
cd lobster-domain
uv pip install -e '.[dev]'
../.venv/bin/python -c "from lobster.core.component_registry import component_registry; print(component_registry.has_agent('domain_expert'))"
lobster validate-plugin .
../.venv/bin/python -m pytest tests/ -m contract -v
```

Use the shared interpreter, or `python -m pytest` with that venv active. Do not
use `uv run` (with or without `--active`) inside the plugin folder: it treats the
folder as its own project, writes a `uv.lock` and syncs dependencies.

If discovery fails, check that the editable package is installed in this Python
environment, its `lobster.agents` entry point matches AGENT_CONFIG, and namespace
boundaries are not collapsed by `__init__.py`. Do not edit installed site-packages.

## Validation Limits

`lobster validate-plugin` inspects namespace/entry points, config position, factory
parameters, AQUADIF metadata/provenance, import boundaries and figure-contract
declarations, including flat agent modules. A crashed check fails while the other
checks continue. A tool that a dependency flag or failed import leaves unbound
fails: keep the tool bound and refuse with an install hint. A service
availability flag that only changes behavior inside a bound tool passes.
Contract declarations it cannot read as literals are warnings; see
[testing.md](testing.md#plugin-validator-vs-executed-tests) for what it
recognizes. Figure declarations use public tool names; duplicate implementations
need separate agent declarations. Checks 1-9 are static presence checks, not
proof of correct factory routing or that any case ran. Check 10 (prompt size)
imports the package and builds each agent with an inert model to measure the
system prompt plus tool descriptions against 16,000 characters; over budget is a
warning. It runs the package's code, so validate only code you trust. Before the
package is installed from that folder it warns "not measured". It validates agent
plugins only: a package needs `lobster.agents` entry points. Results vary with package contents; do not hardcode a result count.
It does not execute the science. Like AgentContractTestMixin, it fails a
provenance tool whose only `log_tool_usage` call passes `ir=None`.

The skill's bundled `scripts/validate_plugin.py` runs this installed command, so
both give the same result. Use it together with executed contracts and scientific
tests; structural validation alone is not a release gate.
