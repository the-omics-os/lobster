"""A PubMed record keeps its authors; a record without authors has none, never blanks."""

import pytest

from lobster.tools.providers.pubmed_provider import PubMedProvider


def _article(author_list):
    article = {
        "ArticleTitle": "Single-cell atlas of the lung",
        "Journal": {"Title": "Nature"},
        "Abstract": {"AbstractText": "We profile 40,000 cells."},
    }
    if author_list is not None:
        article["AuthorList"] = author_list
    return {"MedlineCitation": {"Article": article}}


def _authors(author_list):
    provider = PubMedProvider.__new__(PubMedProvider)
    record = provider._parse_article_from_data("35042229", _article(author_list))
    return provider._convert_to_metadata(record).authors


def test_authors_come_back_as_last_name_and_initials():
    authors = {
        "Author": [
            {"@ValidYN": "Y", "LastName": "Smith", "ForeName": "Jane", "Initials": "J"},
            {"@ValidYN": "Y", "LastName": "Doe", "Initials": "JA"},
            {"@ValidYN": "Y", "CollectiveName": "Lung Atlas Consortium"},
        ]
    }
    assert _authors(authors) == ["Smith J", "Doe JA", "Lung Atlas Consortium"]


def test_a_single_author_is_kept():
    authors = {"Author": {"LastName": "Smith", "ForeName": "Jane", "Initials": "J"}}
    assert _authors(authors) == ["Smith J"]


def test_a_book_with_editors_lists_its_authors():
    lists = [
        {"@Type": "editors", "Author": {"LastName": "Editor", "Initials": "E"}},
        {"@Type": "authors", "Author": {"LastName": "Smith", "Initials": "J"}},
    ]
    assert _authors(lists) == ["Smith J"]


def test_an_empty_author_element_is_skipped():
    authors = {"Author": [None, {"LastName": "Smith", "Initials": "J"}]}
    assert _authors(authors) == ["Smith J"]


@pytest.mark.parametrize("author_list", [None, {}, {"Author": []}])
def test_a_record_without_authors_has_none(author_list):
    assert _authors(author_list) == []
