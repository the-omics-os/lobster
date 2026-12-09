"""
Unit tests for callback handlers, specifically TokenTrackingCallback.

Tests token extraction, cost calculation, and usage tracking across multiple providers.
"""

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.outputs import Generation, LLMResult
from rich.console import Console

from lobster.ui.callbacks.protocol_callback import ProtocolCallbackHandler
from lobster.ui.callbacks.textual_callback import TextualCallbackHandler
from lobster.utils.callbacks import (
    AgentEvent,
    EventType,
    TerminalCallbackHandler,
    TokenTrackingCallback,
)


@pytest.fixture
def pricing_config():
    """Standard pricing configuration for tests - matches official AWS Bedrock pricing."""
    return {
        "us.anthropic.claude-haiku-4-5-20251001-v1:0": {
            "input_per_million": 1.00,  # Corrected from 0.80
            "output_per_million": 5.00,  # Corrected from 4.00
            "display_name": "Claude 4.5 Haiku",
        },
        "us.anthropic.claude-sonnet-4-20250514-v1:0": {
            "input_per_million": 3.00,
            "output_per_million": 15.00,
            "display_name": "Claude 4 Sonnet",
        },
        "claude-4-5-haiku": {
            "input_per_million": 1.00,  # Corrected from 0.80
            "output_per_million": 5.00,  # Corrected from 4.00
            "display_name": "Claude 4.5 Haiku",
        },
    }


@pytest.fixture
def token_tracker(pricing_config):
    """Create a TokenTrackingCallback instance for testing."""
    return TokenTrackingCallback(
        session_id="test_session", pricing_config=pricing_config
    )


class TestTokenExtraction:
    """Test token extraction from different LLMResult formats."""

    def test_extract_anthropic_format(self, token_tracker):
        """Test extraction from Anthropic Direct API format."""
        result = LLMResult(
            generations=[[Generation(text="test response")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )

        usage = token_tracker._extract_token_usage(result)

        assert usage is not None
        assert usage["input_tokens"] == 1000
        assert usage["output_tokens"] == 500
        assert usage["total_tokens"] == 1500

    def test_extract_bedrock_format(self, token_tracker):
        """Test extraction from AWS Bedrock format."""
        result = LLMResult(
            generations=[[Generation(text="test response")]],
            llm_output={
                "usage": {"input_tokens": 2000, "output_tokens": 800},
                "model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
            },
        )

        usage = token_tracker._extract_token_usage(result)

        assert usage is not None
        assert usage["input_tokens"] == 2000
        assert usage["output_tokens"] == 800
        assert usage["total_tokens"] == 2800

    def test_extract_standard_langchain_format(self, token_tracker):
        """Test extraction from standard LangChain format (prompt_tokens/completion_tokens)."""
        result = LLMResult(
            generations=[[Generation(text="test response")]],
            llm_output={
                "token_usage": {
                    "prompt_tokens": 1500,
                    "completion_tokens": 600,
                    "total_tokens": 2100,
                },
                "model_name": "test-model",
            },
        )

        usage = token_tracker._extract_token_usage(result)

        assert usage is not None
        assert usage["input_tokens"] == 1500
        assert usage["output_tokens"] == 600
        assert usage["total_tokens"] == 2100

    def test_extract_from_response_metadata(self, token_tracker):
        """Test extraction from response_metadata (Bedrock alternative)."""
        # Mock an LLMResult with response_metadata using MagicMock
        result = MagicMock(spec=LLMResult)
        result.generations = (
            []
        )  # Empty generations, will check response_metadata instead
        result.llm_output = {}
        result.response_metadata = {
            "usage": {"input_tokens": 3000, "output_tokens": 1200}
        }

        usage = token_tracker._extract_token_usage(result)

        assert usage is not None
        assert usage["input_tokens"] == 3000
        assert usage["output_tokens"] == 1200
        assert usage["total_tokens"] == 4200

    def test_extract_no_token_data(self, token_tracker):
        """Test extraction when no token data is available."""
        result = LLMResult(
            generations=[[Generation(text="test response")]], llm_output={}
        )

        usage = token_tracker._extract_token_usage(result)

        assert usage is None


class TestModelNameExtraction:
    """Test model name extraction from different LLMResult formats."""

    def test_extract_model_name_from_llm_output(self, token_tracker):
        """Test extraction from llm_output['model_name']."""
        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={"model_name": "claude-4-5-haiku"},
        )

        model = token_tracker._extract_model_name(result)
        assert model == "claude-4-5-haiku"

    def test_extract_model_id_from_llm_output(self, token_tracker):
        """Test extraction from llm_output['model_id']."""
        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={"model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0"},
        )

        model = token_tracker._extract_model_name(result)
        assert model == "us.anthropic.claude-sonnet-4-20250514-v1:0"

    def test_extract_model_from_response_metadata(self, token_tracker):
        """Test extraction from response_metadata."""
        # Mock an LLMResult with response_metadata using MagicMock
        result = MagicMock(spec=LLMResult)
        result.generations = (
            []
        )  # Empty generations, will check response_metadata instead
        result.llm_output = {}
        result.response_metadata = {"model_id": "bedrock-model"}

        model = token_tracker._extract_model_name(result)
        assert model == "bedrock-model"

    def test_extract_unknown_model(self, token_tracker):
        """Test extraction when model name is not found."""
        result = LLMResult(generations=[[Generation(text="test")]], llm_output={})

        model = token_tracker._extract_model_name(result)
        assert model == "unknown"


class TestCostCalculation:
    """Test cost calculation based on model pricing."""

    def test_calculate_cost_haiku(self, token_tracker):
        """Test cost calculation for Haiku model."""
        model = "claude-4-5-haiku"
        input_tokens = 1_000_000  # 1M input tokens
        output_tokens = 1_000_000  # 1M output tokens

        cost = token_tracker._calculate_cost(model, input_tokens, output_tokens)

        # Expected: (1M / 1M) * $1.00 + (1M / 1M) * $5.00 = $6.00
        assert cost == pytest.approx(6.00)

    def test_calculate_cost_sonnet(self, token_tracker):
        """Test cost calculation for Sonnet model."""
        model = "us.anthropic.claude-sonnet-4-20250514-v1:0"
        input_tokens = 500_000  # 0.5M input tokens
        output_tokens = 250_000  # 0.25M output tokens

        cost = token_tracker._calculate_cost(model, input_tokens, output_tokens)

        # Expected: (0.5M / 1M) * $3.00 + (0.25M / 1M) * $15.00 = $1.50 + $3.75 = $5.25
        assert cost == pytest.approx(5.25)

    def test_calculate_cost_unknown_model(self, token_tracker):
        """An unpriced model returns None rather than a zero cost.

        Treating missing pricing as zero would make an unpriced model indistinguishable from
        a genuinely free model and could understate session totals. See
        tests/unit/utils/test_unpriced_model_cost.py.
        """
        model = "unknown-model"
        input_tokens = 1000
        output_tokens = 500

        cost = token_tracker._calculate_cost(model, input_tokens, output_tokens)

        assert cost is None

    def test_calculate_cost_zero_tokens(self, token_tracker):
        """Test cost calculation with zero tokens."""
        model = "claude-4-5-haiku"

        cost = token_tracker._calculate_cost(model, 0, 0)

        assert cost == 0.0


class TestTokenTracking:
    """Test end-to-end token tracking functionality."""

    def test_on_llm_start_sets_current_agent(self, token_tracker):
        """Test that on_llm_start sets current agent context from run_name."""
        # Use a real agent name from registry
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test prompt"],
            run_name="supervisor",  # Real agent name
        )

        assert token_tracker.current_agent == "supervisor"

    def test_on_tool_start_sets_current_tool(self, token_tracker):
        """Test that on_tool_start sets current tool context."""
        token_tracker.on_tool_start(
            serialized={"name": "test_tool"}, input_str="test input"
        )

        assert token_tracker.current_tool == "test_tool"

    def test_on_tool_end_clears_current_tool(self, token_tracker):
        """Test that on_tool_end clears current tool context."""
        token_tracker.current_tool = "test_tool"
        token_tracker.on_tool_end(output="test output")

        assert token_tracker.current_tool is None

    def test_on_llm_end_tracks_invocation(self, token_tracker):
        """Test that on_llm_end creates invocation record."""
        token_tracker.current_agent = "test_agent"
        token_tracker.current_tool = "test_tool"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )

        token_tracker.on_llm_end(result)

        assert len(token_tracker.invocations) == 1
        invocation = token_tracker.invocations[0]
        assert invocation.agent == "test_agent"
        assert invocation.tool == "test_tool"
        assert invocation.model == "claude-4-5-haiku"
        assert invocation.input_tokens == 1000
        assert invocation.output_tokens == 500
        assert invocation.total_tokens == 1500
        assert invocation.cost_usd > 0

    def test_on_llm_end_accumulates_totals(self, token_tracker):
        """Test that multiple LLM calls accumulate totals correctly."""
        token_tracker.current_agent = "agent1"

        result1 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result1)

        result2 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 2000, "output_tokens": 800},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result2)

        assert token_tracker.total_input_tokens == 3000
        assert token_tracker.total_output_tokens == 1300
        assert token_tracker.total_tokens == 4300
        assert token_tracker.total_cost_usd > 0

    def test_on_llm_end_no_token_data_skips_tracking(self, token_tracker):
        """Test that LLM calls without token data are skipped silently."""
        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={},  # No usage data
        )

        token_tracker.on_llm_end(result)

        assert len(token_tracker.invocations) == 0
        assert token_tracker.total_tokens == 0


class TestPerAgentTracking:
    """Test per-agent aggregation functionality."""

    def test_single_agent_tracking(self, token_tracker):
        """Test tracking for a single agent."""
        token_tracker.current_agent = "agent1"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result)

        assert "agent1" in token_tracker.by_agent
        agent_stats = token_tracker.by_agent["agent1"]
        assert agent_stats["input_tokens"] == 1000
        assert agent_stats["output_tokens"] == 500
        assert agent_stats["total_tokens"] == 1500
        assert agent_stats["invocation_count"] == 1
        assert agent_stats["cost_usd"] > 0

    def test_multiple_agents_tracking(self, token_tracker):
        """Test tracking across multiple agents."""
        # Agent 1
        token_tracker.current_agent = "agent1"
        result1 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result1)

        # Agent 2
        token_tracker.current_agent = "agent2"
        result2 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 2000, "output_tokens": 800},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result2)

        assert len(token_tracker.by_agent) == 2
        assert token_tracker.by_agent["agent1"]["input_tokens"] == 1000
        assert token_tracker.by_agent["agent2"]["input_tokens"] == 2000

    def test_multiple_invocations_same_agent(self, token_tracker):
        """Test multiple invocations from the same agent accumulate correctly."""
        token_tracker.current_agent = "agent1"

        result1 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result1)

        result2 = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1500, "output_tokens": 700},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result2)

        agent_stats = token_tracker.by_agent["agent1"]
        assert agent_stats["input_tokens"] == 2500
        assert agent_stats["output_tokens"] == 1200
        assert agent_stats["total_tokens"] == 3700
        assert agent_stats["invocation_count"] == 2


class TestUsageSummary:
    """Test usage summary generation."""

    def test_get_usage_summary_structure(self, token_tracker):
        """Test that usage summary has correct structure."""
        summary = token_tracker.get_usage_summary()

        assert "session_id" in summary
        assert "total_input_tokens" in summary
        assert "total_output_tokens" in summary
        assert "total_tokens" in summary
        assert "total_cost_usd" in summary
        assert "by_agent" in summary
        assert "invocations" in summary

    def test_get_usage_summary_with_data(self, token_tracker):
        """Test usage summary with actual tracking data."""
        token_tracker.current_agent = "agent1"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result)

        summary = token_tracker.get_usage_summary()

        assert summary["session_id"] == "test_session"
        assert summary["total_input_tokens"] == 1000
        assert summary["total_output_tokens"] == 500
        assert summary["total_tokens"] == 1500
        assert summary["total_cost_usd"] > 0
        assert "agent1" in summary["by_agent"]
        assert len(summary["invocations"]) == 1

    def test_get_latest_cost(self, token_tracker):
        """Test getting latest cost information."""
        token_tracker.current_agent = "agent1"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result)

        latest = token_tracker.get_latest_cost()

        assert "latest_cost_usd" in latest
        assert "session_total_usd" in latest
        assert "total_tokens" in latest
        assert latest["latest_cost_usd"] > 0
        assert latest["session_total_usd"] == latest["latest_cost_usd"]
        assert latest["total_tokens"] == 1500


class TestWorkspacePersistence:
    """Test saving token usage to workspace."""

    def test_save_to_workspace(self, token_tracker, tmp_path):
        """Test saving usage data to workspace file."""
        token_tracker.current_agent = "agent1"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result)

        workspace_path = tmp_path / "workspace"
        workspace_path.mkdir()

        token_tracker.save_to_workspace(workspace_path)

        usage_file = workspace_path / "token_usage.json"
        assert usage_file.exists()

        with open(usage_file, "r") as f:
            saved_data = json.load(f)

        assert saved_data["session_id"] == "test_session"
        assert saved_data["total_tokens"] == 1500
        assert "agent1" in saved_data["by_agent"]

    def test_save_to_workspace_empty_tracking(self, token_tracker, tmp_path):
        """Test saving with no tracking data."""
        workspace_path = tmp_path / "workspace"
        workspace_path.mkdir()

        token_tracker.save_to_workspace(workspace_path)

        usage_file = workspace_path / "token_usage.json"
        assert usage_file.exists()

        with open(usage_file, "r") as f:
            saved_data = json.load(f)

        assert saved_data["total_tokens"] == 0
        assert len(saved_data["invocations"]) == 0


class TestReset:
    """Test reset functionality."""

    def test_reset_clears_all_data(self, token_tracker):
        """Test that reset clears all tracking data."""
        token_tracker.current_agent = "agent1"

        result = LLMResult(
            generations=[[Generation(text="test")]],
            llm_output={
                "usage": {"input_tokens": 1000, "output_tokens": 500},
                "model_name": "claude-4-5-haiku",
            },
        )
        token_tracker.on_llm_end(result)

        # Verify data exists
        assert token_tracker.total_tokens > 0
        assert len(token_tracker.invocations) > 0
        assert len(token_tracker.by_agent) > 0

        # Reset
        token_tracker.reset()

        # Verify all data cleared
        assert token_tracker.total_input_tokens == 0
        assert token_tracker.total_output_tokens == 0
        assert token_tracker.total_tokens == 0
        assert token_tracker.total_cost_usd == 0.0
        assert len(token_tracker.invocations) == 0
        assert len(token_tracker.by_agent) == 0
        assert token_tracker.current_agent == "supervisor"  # Reset to default
        assert token_tracker.current_tool is None


class TestRobustAgentDetection:
    """Test robust agent name detection from multiple sources."""

    def test_detect_from_run_name(self, token_tracker):
        """Test detection from explicit run_name (highest priority)."""
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            run_name="research_agent",
        )
        assert token_tracker.current_agent == "research_agent"

    def test_detect_from_tags(self, token_tracker):
        """Test detection from tags when run_name missing."""
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            tags=["data_expert_agent", "other_tag"],
        )
        assert token_tracker.current_agent == "data_expert_agent"

    def test_detect_from_metadata(self, token_tracker):
        """Test detection from metadata when run_name and tags missing."""
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            metadata={"agent_name": "transcriptomics_expert"},
        )
        assert token_tracker.current_agent == "transcriptomics_expert"

    def test_filter_model_class_names(self, token_tracker):
        """Test that model class names are filtered out."""
        token_tracker.current_agent = None  # Clear default for isolation
        token_tracker.on_llm_start(
            serialized={"name": "ChatBedrockConverse"},
            prompts=["test"],
            name="ChatAnthropic",
        )
        # Should not set current_agent to model class name
        assert token_tracker.current_agent is None

    def test_validate_against_registry(self, token_tracker):
        """Test that only registered agents are accepted."""
        token_tracker.current_agent = None  # Clear default for isolation
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            run_name="fake_agent_xyz",  # Not in registry
        )
        # Unrecognized names are rejected; current_agent stays unchanged
        assert token_tracker.current_agent is None

    def test_maintain_state_when_no_detection(self, token_tracker):
        """Test that current_agent is maintained when detection fails."""
        token_tracker.current_agent = "supervisor"

        token_tracker.on_llm_start(
            serialized={"name": "ChatModel"},
            prompts=["test"],
        )

        # Should maintain previous agent, not reset to None
        assert token_tracker.current_agent == "supervisor"

    def test_run_id_hierarchy_tracking(self, token_tracker):
        """Test that run_id maps to agent for hierarchy."""
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            run_id="abc-123",
            run_name="research_agent",
        )

        assert token_tracker.run_to_agent["abc-123"] == "research_agent"
        assert token_tracker.current_run_id == "abc-123"

    def test_recovery_from_run_id_mapping(self, token_tracker):
        """Test agent recovery using run_id when name not in kwargs."""
        # First call establishes mapping
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            run_id="def-456",
            run_name="research_agent",
        )
        assert token_tracker.current_agent == "research_agent"

        # Second call with same run_id but no run_name
        token_tracker.current_agent = None  # Simulate reset
        token_tracker.on_llm_start(
            serialized={},
            prompts=["test"],
            run_id="def-456",  # Same run_id
        )

        # Should recover agent from run_id mapping
        assert token_tracker.current_agent == "research_agent"

    def test_on_chat_model_start_detection(self, token_tracker):
        """Test chat model callback (primary for Claude/Bedrock)."""
        token_tracker.on_chat_model_start(
            serialized={},
            messages=[],
            run_id="ghi-789",
            run_name="transcriptomics_expert",
        )

        assert token_tracker.current_agent == "transcriptomics_expert"
        assert token_tracker.run_to_agent["ghi-789"] == "transcriptomics_expert"

    def test_detection_priority_order(self, token_tracker):
        """Test that run_name has priority over other sources."""
        token_tracker.on_llm_start(
            serialized={"name": "data_expert_agent"},  # Lower priority
            prompts=["test"],
            run_name="supervisor",  # Highest priority
            tags=["research_agent"],  # Medium priority
            name="metadata_assistant",
        )

        # run_name should win
        assert token_tracker.current_agent == "supervisor"

    def test_is_model_class_helper(self, token_tracker):
        """Test model class name detection."""
        assert token_tracker._is_model_class("ChatBedrock")
        assert token_tracker._is_model_class("chatanthropic")  # Case-insensitive
        assert token_tracker._is_model_class("ChatOllama")
        assert token_tracker._is_model_class("llm")
        assert not token_tracker._is_model_class("supervisor")
        assert not token_tracker._is_model_class("research_agent")

    def test_is_valid_agent_helper(self, token_tracker):
        """Test agent validation against registry."""
        # Real agents from registry
        assert token_tracker._is_valid_agent("supervisor")
        assert token_tracker._is_valid_agent("research_agent")
        assert token_tracker._is_valid_agent("data_expert_agent")

        # Model class names should be invalid
        assert not token_tracker._is_valid_agent("ChatBedrock")
        assert not token_tracker._is_valid_agent("ChatAnthropic")

        # Fake agents should be invalid
        assert not token_tracker._is_valid_agent("fake_agent")
        assert not token_tracker._is_valid_agent("")
        assert not token_tracker._is_valid_agent(None)

    def test_reset_clears_new_state(self, token_tracker):
        """Test that reset clears run_id tracking and cache."""
        # Setup state
        token_tracker.current_agent = "research_agent"
        token_tracker.run_to_agent = {"abc": "research_agent"}
        token_tracker.current_run_id = "abc"
        token_tracker._valid_agents = {"supervisor"}

        # Reset
        token_tracker.reset()

        # Verify new tracking state is cleared
        assert token_tracker.current_agent == "supervisor"  # Reset to default
        assert token_tracker.run_to_agent == {}
        assert token_tracker.current_run_id is None
        assert token_tracker._valid_agents is None  # Should re-fetch on next use


class TestHandoffDetection:
    """Test agent handoff detection in on_tool_start."""

    def test_handoff_to_agent_updates_current_agent(self, token_tracker):
        """Test that handoff_to_* tools update current_agent."""
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str='{"task_description": "search PubMed"}',
        )
        assert token_tracker.current_agent == "research_agent"
        assert token_tracker.current_tool == "handoff_to_research_agent"

    def test_handoff_to_transcriptomics(self, token_tracker):
        """Test handoff to another agent."""
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_transcriptomics_expert"},
            input_str='{"task_description": "cluster cells"}',
        )
        assert token_tracker.current_agent == "transcriptomics_expert"

    def test_transfer_back_to_supervisor(self, token_tracker):
        """Test transfer_back_to_supervisor restores supervisor."""
        token_tracker.current_agent = "research_agent"
        token_tracker.on_tool_start(
            serialized={"name": "transfer_back_to_supervisor"},
            input_str="",
        )
        assert token_tracker.current_agent == "supervisor"

    def test_regular_tool_does_not_change_agent(self, token_tracker):
        """Test that non-handoff tools don't change current_agent."""
        token_tracker.current_agent = "research_agent"
        token_tracker.on_tool_start(
            serialized={"name": "search_pubmed"},
            input_str="CRISPR",
        )
        assert token_tracker.current_agent == "research_agent"
        assert token_tracker.current_tool == "search_pubmed"

    def test_handoff_to_invalid_agent_ignored(self, token_tracker):
        """Test that handoff to unknown agent is ignored."""
        token_tracker.current_agent = "supervisor"
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_nonexistent_agent"},
            input_str="",
        )
        # Should keep previous agent since target is not in registry
        assert token_tracker.current_agent == "supervisor"

    def test_default_agent_is_supervisor(self, token_tracker):
        """Test that current_agent defaults to supervisor on init."""
        fresh = TokenTrackingCallback(session_id="test")
        assert fresh.current_agent == "supervisor"

    def test_supervisor_call_after_a_handoff_is_labelled_supervisor(
        self, token_tracker
    ):
        """Agents-as-tools never calls transfer_back_to_supervisor, and the
        supervisor's own model calls carry no agent name, so the handoff's end
        must hand the label back."""
        usage = {
            "usage": {"input_tokens": 1000, "output_tokens": 100},
            "model_name": "claude-4-5-haiku",
        }
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str="{}",
            run_id="handoff",
        )
        token_tracker.on_llm_end(
            LLMResult(generations=[[Generation(text="x")]], llm_output=usage)
        )
        token_tracker.on_tool_end("done", run_id="handoff")
        token_tracker.on_chat_model_start(
            serialized={"name": "ChatBedrockConverse"}, messages=[[]]
        )
        token_tracker.on_llm_end(
            LLMResult(generations=[[Generation(text="y")]], llm_output=usage)
        )

        assert token_tracker.current_agent == "supervisor"
        assert token_tracker.by_agent["research_agent"]["invocation_count"] == 1
        assert token_tracker.by_agent["supervisor"]["invocation_count"] == 1

    def test_nested_handoffs_restore_each_caller(self, token_tracker):
        """An expert can delegate in turn; each return goes back one level."""
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_data_expert_agent"},
            input_str="{}",
            run_id="outer",
        )
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str="{}",
            run_id="inner",
        )
        assert token_tracker.current_agent == "research_agent"

        token_tracker.on_tool_end("inner done", run_id="inner")
        assert token_tracker.current_agent == "data_expert_agent"

        token_tracker.on_tool_end("outer done", run_id="outer")
        assert token_tracker.current_agent == "supervisor"

    @pytest.mark.parametrize("end_order", [("a", "b"), ("b", "a")])
    def test_parallel_handoffs_return_to_the_supervisor(self, token_tracker, end_order):
        """The supervisor may hand off to two experts in one message. Both tool
        runs share the ToolNode run as parent, so the second must not save the
        first one's expert as its caller."""
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_data_expert_agent"},
            input_str="{}",
            run_id="a",
            parent_run_id="tools",
        )
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str="{}",
            run_id="b",
            parent_run_id="tools",
        )
        for run_id in end_order:
            token_tracker.on_tool_end("done", run_id=run_id)
        assert token_tracker.current_agent == "supervisor"

    def test_failed_handoff_restores_the_caller(self, token_tracker):
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str="{}",
            run_id="handoff",
        )
        token_tracker.on_tool_error(RuntimeError("boom"), run_id="handoff")
        assert token_tracker.current_agent == "supervisor"


class TestMetadataPropagation:
    """Test agent detection via RunnableConfig metadata (LangChain-idiomatic)."""

    def test_detect_from_metadata_agent_name(self, token_tracker):
        """Test detection from metadata['agent_name'] set in graph.py."""
        token_tracker.current_agent = None
        token_tracker.on_chat_model_start(
            serialized={"name": "ChatBedrockConverse"},
            messages=[[]],
            tags=[],
            metadata={"agent_name": "research_agent", "langgraph_node": "agent"},
        )
        assert token_tracker.current_agent == "research_agent"

    def test_metadata_with_langgraph_context(self, token_tracker):
        """Test that agent_name is extracted even with LangGraph metadata."""
        tracker = TokenTrackingCallback(session_id="test")
        tracker.on_chat_model_start(
            serialized={"name": "ChatBedrockConverse"},
            messages=[[]],
            tags=["transcriptomics_expert"],
            metadata={
                "agent_name": "transcriptomics_expert",
                "langgraph_node": "agent",
                "langgraph_step": 3,
            },
            name="agent",  # LangGraph node name
        )
        assert tracker.current_agent == "transcriptomics_expert"

    def test_full_handoff_flow(self, token_tracker):
        """Test realistic supervisor -> sub-agent -> back flow."""
        # 1. Supervisor runs first (default)
        assert token_tracker.current_agent == "supervisor"

        # 2. Supervisor calls handoff tool
        token_tracker.on_tool_start(
            serialized={"name": "handoff_to_research_agent"},
            input_str='{"task_description": "search"}',
        )
        assert token_tracker.current_agent == "research_agent"

        # 3. Sub-agent LLM fires with metadata
        token_tracker.on_chat_model_start(
            serialized={"name": "ChatBedrockConverse"},
            messages=[[]],
            tags=["research_agent"],
            metadata={"agent_name": "research_agent", "langgraph_node": "agent"},
        )
        assert token_tracker.current_agent == "research_agent"

        # 4. Transfer back
        token_tracker.on_tool_start(
            serialized={"name": "transfer_back_to_supervisor"},
            input_str="",
        )
        assert token_tracker.current_agent == "supervisor"


class TestTerminalCallbackVisibility:
    """Test visibility tracking for terminal callback rendering."""

    def test_reasoning_visibility_flag_tracks_rendered_reasoning(self):
        console = Console(record=True, width=100)
        callback = TerminalCallbackHandler(
            console=console,
            verbose=False,
            show_reasoning=True,
            show_tools=False,
            use_panels=False,
        )

        event = AgentEvent(
            type=EventType.AGENT_THINKING,
            agent_name="research_agent",
            content="Investigating tool flow",
        )
        callback._display_agent_event(event)

        assert callback.has_visible_output() is True
        assert callback.has_displayed_reasoning() is True
        assert "Investigating tool flow" in console.export_text()


class TestExtractTaskDescription:
    """Both terminal and Textual handlers share one extractor body."""

    CASES = [
        # (input_str, inputs, expected)
        ("Download GSE109564", None, "Download GSE109564"),
        ("repr", {"task_description": "Download GSE109564"}, "Download GSE109564"),
        ("repr", {"query": "TP53"}, "TP53"),
        ("repr", {"a": "x", "b": "y"}, ""),
        ("", None, ""),
    ]

    @pytest.mark.parametrize("input_str,inputs,expected", CASES)
    def test_terminal_handler(self, input_str, inputs, expected):
        handler = TerminalCallbackHandler()
        assert handler._extract_task_description(input_str, inputs) == expected

    @pytest.mark.parametrize("input_str,inputs,expected", CASES)
    def test_textual_handler(self, input_str, inputs, expected):
        handler = TextualCallbackHandler()
        assert handler._extract_task_description(input_str, inputs) == expected

    def test_protocol_handler_differs_on_several_unrecognised_keys(self):
        """The Go TUI reads its own handler, which keeps input_str instead of ""."""
        emitted = []
        handler = ProtocolCallbackHandler(emit_event=lambda *a: emitted.append(a))

        assert handler._extract_task_description("raw", {"a": "x", "b": "y"}) == "raw"
        terminal = TerminalCallbackHandler()
        assert terminal._extract_task_description("raw", {"a": "x", "b": "y"}) == ""
