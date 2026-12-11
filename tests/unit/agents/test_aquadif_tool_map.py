"""Every tool of every created expert is in the AQUADIF monitor's tool map."""

from lobster.agents import graph
from lobster.core.governance.aquadif_monitor import AquadifMonitor
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.contract_doubles import install_fake_models


def test_every_expert_tool_is_in_the_map(tmp_path, monkeypatch):
    install_fake_models(monkeypatch)
    for name in ("LOBSTER_CODE_TOOL", "LOBSTER_HANDOFF_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    created = {}
    create_agents = graph._create_agents_single_pass

    def keep(worker_agents, created_agents, *args, **kwargs):
        created.update(created_agents=created_agents)
        return create_agents(worker_agents, created_agents, *args, **kwargs)

    monkeypatch.setattr(graph, "_create_agents_single_pass", keep)
    monitor = AquadifMonitor({})

    _, metadata = graph.create_bioinformatics_graph(
        DataManagerV2(workspace_path=tmp_path),
        subscription_tier="enterprise",
        aquadif_monitor=monitor,
        interactive=False,
    )

    agents = created["created_agents"]
    assert sorted(agents) == sorted(a.name for a in metadata.available_agents)
    assert agents, "no expert was created"
    assert all(graph._tools_of(agent) for agent in agents.values())
    tool_map = monitor._tool_metadata_map
    missing = {
        name: sorted(set(graph._tools_of(agent)) - set(tool_map))
        for name, agent in agents.items()
    }
    assert {name: tools for name, tools in missing.items() if tools} == {}
