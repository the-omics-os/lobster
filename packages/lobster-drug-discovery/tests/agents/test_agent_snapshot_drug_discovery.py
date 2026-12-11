"""What the model sees of the drug discovery agents, pinned.

The recorded values are what the four agents looked like before this package
moved to ``lobster.agents.expert_builder.build_expert``: the bound tool names in
order, a digest of each tool's description and argument schema, the system
prompt digest, the state class, the name model settings are read under, and the
graph. Adopting the builder must leave all of it equal.

Every intended change -- a tool added, removed or renamed, a description or a
prompt rewritten -- updates the rows below in a commit of its own, so the diff
shows exactly which part of the agent the model now sees differently.

No tool here is bound conditionally on an optional library (rdkit, torch and
transformers are imported inside the service methods that need them), so these
values hold in an install without the extras.
"""

import json
import tempfile
from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from lobster.testing.agent_snapshot import snapshot_like_cloud

MODULE = "lobster.agents.drug_discovery"

#: Headroom on the recorded fixed-token cost, for a reword that stays the same size.
TOKEN_SLACK = 0.02

PINNED = {
    "drug_discovery_expert": {
        "factory": f"{MODULE}.drug_discovery_expert.drug_discovery_expert",
        "state_class": f"{MODULE}.state.DrugDiscoveryExpertState",
        "prompt_sha256": "1885428748507c8f6ac22306a47204ffbc5ad3cf6ab5c9b2609867b689df4ca5",
        "fixed_request_tokens": 2857,
        "tools": [
            (
                "search_drug_targets",
                "e725a93de2daf25d05e22b3efa93773e8d7cefb67bbc5f1a2fe9d6eadf349976",
                "f6d36c6dd6ac507d78eccb968d33693c588d12bfde583555d7e6372796e3e815",
            ),
            (
                "score_drug_target",
                "d14316cbad6212701e498ea8a0ee7912137e683d534527e11a9976b599bceddf",
                "7f0fab95ddc9d18de193c0d6a5eb8c60df8445aa0344536b56bfcaf204e00b52",
            ),
            (
                "rank_targets",
                "28c47e6848eeaa1c9045ed5cc0826f432fb12f1f0ec7dfbd8443795d43b86e6c",
                "e17ac6a726f64b5fbbeb1469dc7d9a802792d9ee79c19390d3b389a5ad013690",
            ),
            (
                "search_compounds",
                "4e35bad802786f11c271d5b16ba9cc7f325337f72b262a73c0b59ad4b823f7e1",
                "b4e4d74f78d6a22e99b1a60d1e085f7e46196736bbf90b6eee8451859c92af52",
            ),
            (
                "get_compound_bioactivity",
                "25bae2e77171708ea369710669d04955ef24a453c4980854b30ad9f525a7cbcd",
                "c8c793374a5ac1b85e4f5dbe64c7310432be34531ae4e392d31b1841bf2f3e85",
            ),
            (
                "get_target_compounds",
                "6b89745fcfcd1fe99f792b1711fed208e42066d8224de88d1e64afcf2c48b476",
                "e6f4ea039a527f3ec2cb4ad351bf39cd3802ca36f017cba468228473b16bdbb5",
            ),
            (
                "get_compound_properties",
                "907b05238ee07cffd3e906bb12af996f79c157c1d359469ed2d755bbf01245dd",
                "46b44fc09320a7585930963bc4c1d614f7496fcbfafb587a3d6f4a036d9defc8",
            ),
            (
                "get_drug_indications",
                "731a08758d68e4911a0858c586d52a041e8ff5718f873bf40360c5c734f44500",
                "000be94f9470dd3e591aaa110a3b7f482b7ccfaf719fad495558becaab2e7a66",
            ),
            (
                "check_drug_discovery_status",
                "bf1ea7aea24a98d6d62435be5d1a9e80553946578611e231f4bc60bd2475cbb6",
                "714887ed2330875630e11529d1dfcb02a9e0a0bb0bd07ffc8919ab785188731b",
            ),
            (
                "list_available_databases",
                "e003b6448b3aba5c03fd9e822cc7a552511c931ab78438984ac382c209f3a6ef",
                "e3f11c5e1c561cadf57e458ff00a4bbdec650ce765d09589de4bc5e4af6d51a4",
            ),
        ],
    },
    "cheminformatics_expert": {
        "factory": f"{MODULE}.cheminformatics_expert.cheminformatics_expert",
        "state_class": f"{MODULE}.state.CheminformaticsExpertState",
        "prompt_sha256": "1bfc50135286912fc38846b5712a89ca6643eddc56ff07ccdfcf59920b24a7be",
        "fixed_request_tokens": 2025,
        "tools": [
            (
                "calculate_descriptors",
                "7f07af488b272ca09f1c485e8a576bb3b38a493add7089f057a51ed86dc8929f",
                "5fbbcaa71654874f1e3a8987765fe498c356ec4111eadbf75f753591d66136a7",
            ),
            (
                "lipinski_check",
                "320e0532fa132b88a1a0d6af246e50ff259ad0dbc71bff568a5f9fb30bfbbe5d",
                "eec3a360f1b467649f30438ae09b20cb5fc1b791c3507a1f5cc50cb853685ccb",
            ),
            (
                "fingerprint_similarity",
                "fc6477bc37cdb82ce73c491466285d88803099383877937c950469a50739ab11",
                "b4f31c006ae51b4ac1b63d401079b86f8a382921ae6675a629e4658e8258ed73",
            ),
            (
                "predict_admet",
                "66522f9798d40a376695cafb036da211e42d6d971acd7b858b31c3f38ba0ab74",
                "f379ed01b6f68e00d627e7d4a8e874c8579c81f6d6da4c79ab979da77f6e2096",
            ),
            (
                "prepare_molecule_3d",
                "7f1a579d7b8297d1e77d3337b09484049ab57af5e9c07926431eb7c8bf0547d0",
                "5794c6c82621d489ab80a8a60e7d4c1fb59a8182fef905c3948af28ec4db6332",
            ),
            (
                "cas_to_smiles",
                "abcd5de8c1442233127460b214910425b1b885baa73d49a0b6844b408765444c",
                "5209bda4945289f2df518a39d641e225fe33be8c11bc64bb8fa08f982eff28ee",
            ),
            (
                "search_similar_compounds",
                "1662dabb632b3c4dbb5cd3019554a061c56108037f76789fa2b2645c8e8e6b2a",
                "d5610fa696f07a899e4e63f849f6066d261e8867ef50172847a56d8b943f83dd",
            ),
            (
                "identify_binding_site",
                "e5753b2cd1f41907686bd6cfd983c99f44d4f513eb32bdf4132ea45a728d6280",
                "24c7cebd3cef3eaa6be69482ec253cfce9d446e621912d05e9b4e837d1d006b3",
            ),
            (
                "compare_molecules",
                "446abbd711bf2dd94eb30eda3c3bd740db3e01119a3656ce4a2dff0f7e1e965a",
                "7c1b223ec94e9f83c1117cf4fb8b91f784bbd76a930092d707e4f9afb5d8c009",
            ),
        ],
    },
    "clinical_dev_expert": {
        "factory": f"{MODULE}.clinical_dev_expert.clinical_dev_expert",
        "state_class": f"{MODULE}.state.ClinicalDevExpertState",
        "prompt_sha256": "061ac885b74c91fb55516a0d72cb46beb32478e70e1720b019478907a8c46180",
        "fixed_request_tokens": 1950,
        "tools": [
            (
                "get_target_disease_evidence",
                "fd50d5fd200f9c810d8aae146672bee94bc9bdaa40e6ab6ea670c34ecd8c1ccc",
                "fb04938ef1c844f86f33a65412e5de48e4cf8006a9004ae0f822c951670bb831",
            ),
            (
                "score_drug_synergy",
                "37081fd4811c57e9e0b429ad58ae29bf95ce78c85b039d08f19d89fa52d4e832",
                "caf56622d8b9e5515fb594b5778f2c08f7eeeeb0ad4c41a616b78de96887cfa9",
            ),
            (
                "combination_matrix",
                "b0982070c89bfb8fec21408401439c058ec7cd6af87222cf659cadd3264d18cf",
                "0e6321dbe687681d6af28a5a5662f1ad8119e9119d04aea7ac698d4e304250fb",
            ),
            (
                "get_drug_safety_profile",
                "a97e26257e1bc2f9438fb17c4aa3bce14e1bd1c0668af7366c4b0a9b800d122b",
                "9bc0c79ae2fa26a2115f968b1c3125c16da8f6c45092f41720d3fe8b2ff8503a",
            ),
            (
                "assess_clinical_tractability",
                "05974c19a6b278f49d4bf0d9d974add3f101d8054bd926f1a5627b58e0cd5e6a",
                "e83fbf86aec77c8f04b2cddf5e14485be8ad91baeb7028169c19ef6cd5d2cb83",
            ),
            (
                "search_clinical_trials",
                "041de6de12aedcbb2a513f3e1206ed026b03f1eee5f19ea1065afb7ba1aad8be",
                "0a2b67a08a54891219b29a5c0e994b6dcda6c4588f174365911591829f47913f",
            ),
            (
                "indication_mapping",
                "73bc328070d590ef9c57510c87785179f861bcd52d32a11db5fa4896d8347a51",
                "8b64c7b85171ce487e568ea5af0e0329c4bb7e7776d7d65937de0b331909d44b",
            ),
            (
                "compare_drug_candidates",
                "0d23c7801eb2b4aaddfbfa91c08151dc1c74da81a56f499a01979299caf31cf3",
                "550956c79f223e485a6c758e9019a51e34db32aec5f8bef31ab8f132ae292ba1",
            ),
        ],
    },
    "pharmacogenomics_expert": {
        "factory": f"{MODULE}.pharmacogenomics_expert.pharmacogenomics_expert",
        "state_class": f"{MODULE}.state.PharmacogenomicsExpertState",
        "prompt_sha256": "3218a32bf90d29a4573ee89cbe417256faefb5dd3b46297be53438a5cdef27e7",
        "fixed_request_tokens": 1991,
        "tools": [
            (
                "predict_mutation_effect",
                "fc4e1b3d587fd89e78988f43ed479aa065038df5e7423af9a75268009125fd37",
                "da1e29d35ff65359287ff2fd6701c1d844a20c8c86b07fb1bd6dc412485fad23",
            ),
            (
                "extract_protein_embedding",
                "e8cbc13039977573dc08afb76e50f0a52cbe8da82e7b6dc9940d3b175e68f361",
                "9180519d6e91ec1f1ca55fa9f50cd7655a5d052429e93f628d0672b14d7e536a",
            ),
            (
                "compare_variant_sequences",
                "231fdb77043be13e069cf15d16559d92c4e9726a85ce18ad1c65a72000e2c11f",
                "e725af4f49ce463e221e353d3c92863f03056932998eee5960a8ead822d94569",
            ),
            (
                "get_variant_drug_interactions",
                "45a43439ee4ec924e4163c5d677f122da11887ec06ea82e052d863f6362d833d",
                "783a019254e83dfe4bbf5b2dc6bfff0002f2c40b503412e78fcfa36cca9c56ae",
            ),
            (
                "get_pharmacogenomic_evidence",
                "cd8cbfc940b6eda5fa40684986720c8536a5b23e7c81344bfbbabbe9cc898b1b",
                "a4a15e1ade14828dd64d3250db4254075baaa63cdc935d37d9255e4087acd96a",
            ),
            (
                "score_variant_impact",
                "7b17cdb2cdedd2fa61369de4494a05a6706d3f8a824f0129c9e8c33ac90d2e17",
                "7aded7c959f0ddbfd55bde6653cad404cf0b3115975ab6c31460b423eb927a95",
            ),
            (
                "expression_drug_sensitivity",
                "9eae9383584c1f010bc218c1667a2de7e8c8c649bfe052dc183cceeb6bd15099",
                "0091bcace82921d5ed0e3a899d1e70d62538622f348a0017845f58cc565efe32",
            ),
            (
                "mutation_frequency_analysis",
                "baec9469d8ecaad0e1fa2827f35b1b7d0d421ed5ecb7bafb543c9acc9a3725f2",
                "6b39e1accf5d0477a476549d8f57b9130329182b44c484f2ad7e83c8682a4234",
            ),
        ],
    },
}


def fixed_request_tokens(factory, agent_name, workspace):
    """The prompt and the tool schemas the model is sent on every request.

    ``(prompt chars + the tools' OpenAI JSON chars) // 4``, the method the
    sprint baseline used, so the numbers compare with the ones in the spec.
    """
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.agent_snapshot import _recording, _resolve

    data_manager = DataManagerV2(workspace_path=Path(workspace))
    resolved = _resolve(factory)
    with _recording(resolved) as record:
        resolved(
            data_manager=data_manager,
            delegation_tools=None,
            workspace_path=data_manager.workspace_path,
            agent_name=agent_name,
        )
    built = record["kwargs"]
    prompt = built.get("prompt") or ""
    prompt = prompt if isinstance(prompt, str) else str(prompt)
    schemas = "".join(
        json.dumps(convert_to_openai_tool(tool), sort_keys=True)
        for tool in built["tools"]
    )
    return (len(prompt) + len(schemas)) // 4


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_fixed_request_tokens_do_not_grow(agent_name, tmp_path):
    expected = PINNED[agent_name]["fixed_request_tokens"]
    measured = fixed_request_tokens(
        PINNED[agent_name]["factory"], agent_name, tempfile.mkdtemp(dir=tmp_path)
    )
    assert measured <= expected * (1 + TOKEN_SLACK), (
        f"{agent_name} now costs {measured} fixed tokens per request, against the "
        f"recorded {expected}. Shorten the prompt or the tool descriptions, or "
        f"record the new number here with the reason it is worth paying."
    )


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_agent_matches_the_recorded_snapshot(agent_name, tmp_path):
    expected = PINNED[agent_name]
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
