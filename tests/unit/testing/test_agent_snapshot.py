"""The agent snapshot helper: its method, and the values it gives for the three
pinned agents, recorded at the base of this change by an independent script."""

import importlib
import os
from pathlib import Path

import pytest
from langgraph.prebuilt import create_react_agent

from lobster.config.llm_factory import create_llm
from lobster.testing.agent_snapshot import snapshot_agent, snapshot_like_cloud

# name, sha256 of the description, sha256 of the argument JSON schema
PINNED = {
    "research_agent": {
        "factory": "lobster.agents.research.research_agent.research_agent",
        "tools": [
            (
                "search_literature",
                "20c2920fe14a0769176eb54a84202f1abf33258522f9e37b55479b3edf4c5946",
                "af9b74a60d48f2763872260b6879f1719e0c144503254a6bbc8a5a0cf614dcee",
            ),
            (
                "fast_dataset_search",
                "9a813d9cbaef01a99012794456cbb74ce64a37896047f8164376d6fb7322a546",
                "9165b2dd6d2e27f3ce8ce04edc1f8b073c266a4df20edeb04d76771d7b5ca095",
            ),
            (
                "find_related_entries",
                "a5728c8cc2ea5ee0c427356d78ac2099ac8ee5849f4aa3abed8bad4884fb8961",
                "e35c0226d9f8837e625d6684a32c4118f8936059001fdd08ab4389c33e607455",
            ),
            (
                "get_dataset_metadata",
                "4f11f85a2d93288966f70d3355ea4d3a5c8caab7d780e18a61e25a55a55a7e66",
                "3f2564f7e496c7753b2e83407ea480e184a7014d1fb2ea06ce5cf58d9b499b61",
            ),
            (
                "fast_abstract_search",
                "1bad58551437d754e5cee5c0acacf96e6ff97a3d920bc05481a2c8406fc55558",
                "74c9cae25bd0773454af92bbc432fcb095bde9276d5a96eb374976c43a64a312",
            ),
            (
                "read_full_publication",
                "f848020108b59292bb2566908c82a16c3983fba2b17233d2be5309c79da2dcd3",
                "bbcdc74019688a3bb3ca3e0fd9e87eae11927f330bc79bd2f595fc655058668c",
            ),
            (
                "extract_methods",
                "891d8622c22a2628bfd23401c0932ae219e69020bb0807e2f46d4b7d51deb6ab",
                "c2432b1f7886621dab1dab63248f4ba13212bd44e4ebf9856caa53584905cf11",
            ),
            (
                "process_publication_entry",
                "f5c9fc77f43163b115a2f32d49daad793aef01bca53793fca68b4174f4098c09",
                "0a28f0335647a3c5100eef35742b9267eca5313ce2ccbde9504e4bd2516d88be",
            ),
            (
                "process_publication_queue",
                "da40d85acb5c6913b6681a5709a43d7604f0e00aa1a8b4fa656a9e3d868e2429",
                "673cb27f9c15e756c783219fee17a3394817e470bcc943078e9edb895a17ea16",
            ),
            (
                "write_to_workspace",
                "251807822d74623d4c0906b367b78a9240cd3f8ae9bbe80f64a62eed6e56fd09",
                "da732cdfb026173da5deef10a31ae99d309925ecc7c7cd644eef091437f06351",
            ),
            (
                "get_content_from_workspace",
                "6f002c6031ec3492156ee6b3f46ca35fc4d14c4c989769d0fe1be39508cea9d8",
                "1589eb400c9c3a2235f1a7d3c7bbf4e31ab521b2f83da5ad373aa9bff884185b",
            ),
            (
                "validate_dataset_metadata",
                "32408e77d0ca5a1c451757d9ab04911f782fe2e0451437a9399f8b071c737e61",
                "04c8d5e9651262b8ac6f55c218a81482e9eef8bd7c46b7635a2210a9217ed375",
            ),
            (
                "prepare_dataset_download",
                "45b541d39c3ed199004d380331e435cf200724d5fd568d72c9eba41f8a836447",
                "adc151a608a5317e48930cf9654d17cc8994062fb74a982884d9014878b1ac7f",
            ),
            (
                "search_peptide_databases",
                "95bc02052144b8fd21a197b7f48b4809afd5b5a52411b57592042a2ae2546dde",
                "3c6680a98e3ee1f55f96802fb7f853a950f643c97e34d1b854132a9e603687bb",
            ),
        ],
        "prompt_sha256": "f89f9c07fa34e485b6ebea240a428ed4aa33acdf7943e20bdec12da41231b9ea",
        "state_class": "lobster.agents.research.state.ResearchAgentState",
    },
    "data_expert_agent": {
        "factory": "lobster.agents.data_expert.data_expert.data_expert",
        "tools": [
            (
                "execute_download_from_queue",
                "4c76e25567ae57c64fa916e412749b862e68fb5980429008933760209ff84309",
                "dbd16425d10ad0694ff6ab2c1a84592a0b7a814d4adb7d6e33b0046dc1b5454c",
            ),
            (
                "concatenate_samples",
                "ab8e818f6fde5d4b70b906cf1d3e1f7f98e1da897b6b09b0f8bcb2b8fc9e9254",
                "922965df8d11bca150840d7a52cbbd19a06ab45b5a573ef98c75c1c603648e6e",
            ),
            (
                "get_queue_status",
                "a263830c9d6e367976dfc1240b9993b7b2c5b4aaca713aea576ee6deec26a5b5",
                "3d9aec572dc50d2a75e6d788f265369ded9dea45b5623fb25a6bd6b99a6ecc0c",
            ),
            (
                "list_available_modalities",
                "2afbc5299f62a4f50501f46ba802d5822ad27df2aa1a7c27dc97ec4672fc0238",
                "fb8aedaa93254ac4d0c9ff561d1c0dc11897540344847d2fb9a1c7a9964a18b7",
            ),
            (
                "get_modality_details",
                "1d7f6855ef044115ccad4b5106f83ef5c5efcede769cd03c06087245273a37a7",
                "90528ecbaf96f4d4b047fda531ff8558ce0b0f430c3a27e733b95bdf74876ea8",
            ),
            (
                "load_modality",
                "622b693726229c52cbb7cc579af59280d87f457d3b7fa3a9b0a59d7f6485363c",
                "6a7c7102c0336029e147dca55eba29173d526bfd5a1341b30f1a039e0c751b9a",
            ),
            (
                "remove_modality",
                "387ce011f1199ce272f435c395415171906226dab728daae19a960850e6b3f53",
                "79231557a26adde437e4552f42e0e3311d0262f612aef8ba91a66c56756e86be",
            ),
            (
                "save_modality",
                "ee576463657fc51fe90b8424f40c617b20a5eebb457598373c0929f41718d6b6",
                "e300100c55b127765e32cdea89baebd85b119f496057b570298f0c2b694d7210",
            ),
            (
                "validate_modality_compatibility",
                "ca72c530a057f100967f64cb9703ce733b5b0dec8d392c464f1047f035e55001",
                "cb982dd4b4113990e759b7e2cbd0da774f5d95992b9c33185847026f3cc7bfd9",
            ),
            (
                "get_adapter_info",
                "a41faffefcdf4a019a3d012d53bd2671ce39ad8c1d207776c33a657747c6a9bf",
                "779ea1cd2b7e84eaa848e7d1be947420c7ea10ce82696e671ef953823db7b6a5",
            ),
            (
                "execute_custom_code",
                "150b03c395249953a5f12340728fa4119c738582225b639769e82eba50b85f6c",
                "aa0c059abf0f7c7050d8ae1fae79e10245e8fdc975dd90bfcce7f1f958a6fcc1",
            ),
            (
                "list_files",
                "cbf7677d12ef75d448540cf55cc24e19782586f37ef658b02c65cea712e3df2c",
                "b9174b7ccebd779ed052016262344bf1831ba967954d20f5644c13822897f79d",
            ),
            (
                "read_file",
                "80d3a5bb78ca9591ce0d2b7289a6a90cbfef5983f61f6119a20d70b8c0f12b3f",
                "c93144300d4cdfb544a98b4c7f628b8d6387da0d39672efafa0aa09a60ed494f",
            ),
            (
                "write_file",
                "dda2deb1b45dea4e2edcbe4eb957ba94ae3ff46536ecf869e3fde80599ca6932",
                "df06db47f33d5c0f16c3565e98754265fdc8be048df212d9a6154945eb9ec4d9",
            ),
            (
                "glob_files",
                "794e18bbd8a226187ed4bdadf4c711237fc8f70fb7e8ae801ba7652c5edff8a3",
                "200b8411a60829e254c56fee448f8022d9fb3df33e5044b357888a5a056e3b29",
            ),
            (
                "grep_files",
                "3910da8dee1fb2fb180203dfbc74b1a44bf05f40908353d16e7e2b80bcf34190",
                "af31a296b4026612ce9b9fdb5458fb31c265a69e333e5127b8c2d571ae0f4185",
            ),
            (
                "shell_execute",
                "1e65b9330ada5b7e4a20eccf45b73ae7e833684bf109b463acba5046150fe4dc",
                "b144121950ad280256c2c2221e033db8f7c9c19d84fc1cf0e7a8ea1b29f7a6a1",
            ),
        ],
        "prompt_sha256": "622c19b22d3e99a8ec9c46613d188a6ce67a01dcc8327e1aa50a7e90fc71230c",
        "state_class": "lobster.agents.data_expert.state.DataExpertState",
    },
    "metadata_assistant": {
        "factory": "lobster.agents.metadata_assistant.metadata_assistant.metadata_assistant",
        "tools": [
            (
                "map_samples_by_id",
                "fb00e690b73ea9a3f88d8db4f2d7820e215c713f596856bcbefe849be8c50642",
                "8050586bf40634c1ec8f574e0267a0dc6702d1cd826ac339d240b100ca689819",
            ),
            (
                "read_sample_metadata",
                "3e63f00d3b3516010672bce07bd8dd78921a233c48d0e4e66b455b6de9d815ec",
                "364cfba745546a9319b3158dee60540c8a52e80b33c8c5cf30153413304bd39b",
            ),
            (
                "standardize_sample_metadata",
                "dc16640f1693fec8bff15492bc8deed951ba5c4cbefad4ceba6c52e618df7fd3",
                "a9de2f0787217c1919d7500b3a7714f117866983a7c3eb5ef8c1d8f5490cffc8",
            ),
            (
                "validate_dataset_content",
                "929d3f4be3b94ce4ff58d84e06b73fc3d8a77c179eabdeed03bfe010b74d0a3c",
                "c75b810521d622ba9308c56c283129d349aae708690ed9ea84f809ba330d5a15",
            ),
            (
                "process_metadata_entry",
                "c1cfb4f94d760562b7f2649290d5381d27081d95df90870e403929bf37ce73b3",
                "355e040d12188da8f77f099f7fc6420e38d0f9f9d522935c2e999c024f5778b6",
            ),
            (
                "process_metadata_queue",
                "9a76d56a7657eb4f4f0376b95b55c2f4f761d2f010e127fba6db2f9abae0226a",
                "ae8509ef4b6ab1ce3a97a3f1bf358c86e2f4eafbcbdb7e8d941a1b1051eaea61",
            ),
            (
                "update_metadata_status",
                "7425d8d6aaaf1e5fa4c2cd8de50c600359d2a284c6f574c7a04f2b37e612a056",
                "16e210008d518f553318c84d4964a3bae9fabe5eb318ac7b4b22702d38a0ee62",
            ),
            (
                "enrich_samples_with_disease",
                "f43d0933e25361e405f24f191415edbda5ddeac287833e1903f0d4066daf1c4b",
                "ab8f80e0c232780d842378febe61f7514ac8423fd51bd62419fe6671818e7ab2",
            ),
            (
                "get_content_from_workspace",
                "6f002c6031ec3492156ee6b3f46ca35fc4d14c4c989769d0fe1be39508cea9d8",
                "1589eb400c9c3a2235f1a7d3c7bbf4e31ab521b2f83da5ad373aa9bff884185b",
            ),
            (
                "write_to_workspace",
                "251807822d74623d4c0906b367b78a9240cd3f8ae9bbe80f64a62eed6e56fd09",
                "da732cdfb026173da5deef10a31ae99d309925ecc7c7cd644eef091437f06351",
            ),
            (
                "execute_custom_code",
                "150b03c395249953a5f12340728fa4119c738582225b639769e82eba50b85f6c",
                "aa0c059abf0f7c7050d8ae1fae79e10245e8fdc975dd90bfcce7f1f958a6fcc1",
            ),
            (
                "map_cross_database_ids",
                "78cf907a6c0d46e3d391b35db3e42be79f21a289021a6567553956b51bda35ef",
                "afffb8ca49bb05c0432314787cf9451ddc8563dbb9e2f60f84a333245f6f3ea8",
            ),
            (
                "filter_samples_by",
                "b87c62a466c36f073f88a3335c578b70386818d0354da2c1be3c0c95bc9f2418",
                "d4eccb9a78d651afbf2b74215f08ee76c1080da91132f8f55084768d2bf16109",
            ),
            (
                "standardize_tissue_term",
                "d27f3e98141677ea8797a46b0bc2fe67bf181084dc985c72ab0ac8642c9830fc",
                "7fa182a3347070a2ad99d914775d7f7b034f02509427c326eb21593c80762493",
            ),
            (
                "standardize_disease_term",
                "6124f7f3048c54856275d3cb23bec5c6d8c452894c2d6802aea3666219125552",
                "2f1d2f6df5add096b19aedca7a3fa8d00fb4a676206e5dc42ae3bd5d493e962a",
            ),
        ],
        "prompt_sha256": "262965d789d685e4c7c89fba84ca3975604ef580a68c72bedaa49b150d25b321",
        "state_class": "lobster.agents.metadata_assistant.state.MetadataAssistantState",
    },
}

# Optional features the recorded tool lists assume are installed.
FEATURES = {
    "research_agent": ["HAS_PUBLICATION_PROCESSING"],
    "data_expert_agent": [],
    "metadata_assistant": [
        "MICROBIOME_FEATURES_AVAILABLE",
        "HAS_VECTOR_SEARCH",
        "HAS_ONTOLOGY_SERVICE",
    ],
}


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_pinned_agents_match_the_recorded_values(agent_name, tmp_path):
    expected = PINNED[agent_name]
    module = importlib.import_module(expected["factory"].rpartition(".")[0])
    missing = [f for f in FEATURES[agent_name] if not getattr(module, f)]
    assert missing == [], f"optional features not installed: {missing}"
    snapshot = snapshot_like_cloud(expected["factory"], agent_name, tmp_path)

    assert [
        (t["name"], t["description_sha256"], t["args_schema_sha256"])
        for t in snapshot["tools"]
    ] == expected["tools"]
    assert snapshot["tool_names"] == [name for name, _, _ in expected["tools"]]
    assert snapshot["prompt_sha256_normalized"] == expected["prompt_sha256"]
    assert snapshot["state_class"] == expected["state_class"]
    assert snapshot["create_llm_names"] == [agent_name]
    assert snapshot["graph_name"] == agent_name
    assert snapshot["graph_nodes"] == ["agent", "tools"]


def _toy_expert(data_manager=None, agent_name="toy_expert", stamp="", **_):
    from langchain_core.tools import tool

    @tool
    def count_toy_cells(modality_name: str) -> str:
        """Count the cells of a modality."""
        return modality_name

    llm = create_llm("toy_settings_name", {})
    return create_react_agent(
        model=llm,
        tools=[count_toy_cells],
        prompt=f"You count cells. Today is {stamp}.",
        name=agent_name,
    )


def test_snapshot_records_names_and_ignores_the_time_in_the_prompt():
    first = snapshot_agent(_toy_expert, stamp="2026-12-10T08:00:00.123456")
    later = snapshot_agent(_toy_expert, stamp="2027-01-02T23:59:59")

    assert first == later
    assert first["tool_names"] == ["count_toy_cells"]
    assert first["create_llm_names"] == ["toy_settings_name"]
    assert first["graph_name"] == "toy_expert"
    assert first["state_class"] is None
    assert snapshot_agent(_toy_expert, stamp="a day") != first


def test_a_cloud_build_unsets_the_code_tool_switches(monkeypatch, tmp_path):
    monkeypatch.setenv("LOBSTER_CODE_TOOL", "all")
    seen = {}

    def factory(data_manager, delegation_tools, workspace_path, agent_name):
        seen["switch"] = os.environ.get("LOBSTER_CODE_TOOL")
        seen["workspace"] = Path(workspace_path)
        return _toy_expert(agent_name=agent_name)

    snapshot_like_cloud(factory, "toy_expert", tmp_path)

    assert seen == {"switch": None, "workspace": tmp_path}
    assert not (tmp_path / "config.toml").exists()
    assert os.environ["LOBSTER_CODE_TOOL"] == "all"
