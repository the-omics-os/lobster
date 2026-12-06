"""A shorter ask_user description, with the rarely needed parts on demand.

Every chat request carries the ask_user description: 10,496 characters at
a84a8009 (about 2,800 tokens). The parts a question needs only sometimes (a
view's or a check's full rules, the answer format, the worked examples) move,
word for word, into get_question_reference(topic); the rules that fixed real
failures stay in the description.
"""

from pathlib import Path

from lobster.services.interaction.component_schemas import CHECKS, VIEWS
from lobster.tools.user_interaction import (
    QUESTION_TOPICS,
    create_ask_user_tool,
    create_question_reference_tool,
)

OLD = (
    Path(__file__).parent / "fixtures" / "ask_user_description_a84a8009.txt"
).read_text()


def _flat(text):
    return " ".join(text.split())


def _reference(topic):
    return create_question_reference_tool().invoke({"topic": topic})


def test_the_description_fits_its_budget():
    # 10,496 at a84a8009. The aim was 3,500; what stays above that is the rules
    # that fixed real failures (pinned in test_user_interaction.py), kept word
    # for word. A longer description is a decision, not drift: raise this then.
    assert len(create_ask_user_tool().description) <= 4850


def test_the_description_says_to_fetch_the_reference():
    description = _flat(create_ask_user_tool().description)
    assert "call get_question_reference(topic)" in description
    for topic in QUESTION_TOPICS:
        assert topic in description


def test_the_topics_are_the_views_checks_answers_and_examples():
    assert QUESTION_TOPICS == (
        "items_from",
        "plate_map",
        "ontology_browser",
        "sequence",
        "slider",
        "checks",
        "answers",
        "examples",
    )


def test_every_view_and_check_is_named_here_and_described_in_the_reference():
    description = create_ask_user_tool().description
    for name in list(VIEWS) + list(CHECKS):
        assert f'"{name}"' in description, name
    for name, entry in VIEWS.items():
        if name == "dashboard":  # get_dashboard_schema holds its instructions
            continue
        assert _flat(entry["use_when"]) in _flat(_reference(name)), name
    for name, entry in CHECKS.items():
        assert _flat(entry["use_when"]) in _flat(_reference("checks")), name


def test_the_reference_moves_each_part_word_for_word():
    """Nothing is reworded: every paragraph of a topic is a part of the old text."""
    old = _flat(OLD)
    for topic in QUESTION_TOPICS:
        text = _reference(topic)
        for paragraph in text.split("\n\n"):
            assert _flat(paragraph) in old, (topic, paragraph[:80])


def test_an_unknown_topic_lists_the_topics():
    text = _reference("plates")
    assert "plates" in text
    for topic in QUESTION_TOPICS:
        assert topic in text


def test_the_reference_tool_is_a_utility_without_provenance():
    tool = create_question_reference_tool()
    assert tool.name == "get_question_reference"
    assert tool.metadata == {"categories": ["UTILITY"], "provenance": False}
    assert tool.tags == ["UTILITY"]


def test_data_files_still_asks_for_relative_paths():
    # The fingerprint refuses an absolute path; the old text said "relative".
    # The paths are read from the project folder (file_root), as the user names them.
    from lobster.tools.user_interaction import create_ask_user_tool

    assert "data_files: project-relative paths of the files the decision" in (
        create_ask_user_tool().description
    )
