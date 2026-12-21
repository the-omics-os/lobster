"""The transcriptomics DE prompt names its tools in the workflow, not in a
catalogue that repeats the tool descriptions."""

from lobster.agents.transcriptomics.prompts import create_de_analysis_expert_prompt


def test_de_prompt_has_no_tool_catalogue():
    assert "<Available_Tools>" not in create_de_analysis_expert_prompt()


def test_de_prompt_still_names_the_iteration_tools():
    prompt = create_de_analysis_expert_prompt()
    assert "iterate_de_analysis" in prompt and "compare_de_iterations" in prompt
