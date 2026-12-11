"""Prompts name only what the bound tools accept and return (L-19, L-21 to L-24)."""

from lobster.agents.machine_learning.config import ML_EXPERT_CONFIG
from lobster.agents.machine_learning.prompts import (
    create_feature_selection_expert_prompt,
    create_ml_expert_prompt,
    create_survival_analysis_expert_prompt,
)


def test_ml_prompt_names_only_bound_args():
    prompt = create_ml_expert_prompt()
    for wrong in (
        "scaling_method",
        "val_size",
        "framework=",
        "n_epochs",
        "_val,",
        'variance"',
    ):
        assert wrong not in prompt, wrong


def test_fs_prompt_names_only_bound_args():
    prompt = create_feature_selection_expert_prompt()
    for wrong in ("probability_threshold", "max_features", "_stability_selected"):
        assert wrong not in prompt, wrong
    assert "_feature_selected" in prompt


def test_survival_prompt_names_hazard_tool():
    prompt = create_survival_analysis_expert_prompt()
    assert "get_hazard_ratios" in prompt
    assert "no confidence interval" in prompt
    assert "Hazard ratios and their confidence intervals are not returned" not in prompt


def test_survival_prompt_gate_is_20_events():
    prompt = create_survival_analysis_expert_prompt()
    assert "minimum 10 required" not in prompt
    assert "10 events (error if fewer)" not in prompt
    assert "minimum 20 required" in prompt


def test_kaplan_meier_prompt_keeps_the_20_event_gate():
    from lobster.services.analysis.survival_analysis_service import MIN_EVENTS

    prompt = create_survival_analysis_expert_prompt()
    assert MIN_EVENTS == 20
    assert "Kaplan-Meier needs at least 20 events" in prompt
    assert "Kaplan-Meier runs with few events" not in prompt


def test_routing_text_names_survival():
    text = ML_EXPERT_CONFIG.handoff_tool_description
    assert "survival" in text.lower()
    assert "Kaplan-Meier" in text
