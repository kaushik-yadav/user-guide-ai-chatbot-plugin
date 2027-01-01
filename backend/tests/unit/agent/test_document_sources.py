import pytest
from langchain_core.documents import Document
from qdrant_client import models

import agent.tools.tools as tools_module
from agent.tools.tools import get_tool_list
from agent.utils import add_document_title, get_document_source


def make_chunk(parent_id, text, **metadata):
    return Document(
        id=f"{parent_id}-chunk",
        page_content=text,
        metadata={
            "parent_id": parent_id,
            "chunk_index": 0,
            "total_chunks": 1,
            **metadata,
        },
    )


DOCS = make_chunk(
    "J_DOC",
    "Agents run the steps.",
    data_source="jenkins_docs",
    title="Using Jenkins agents",
    path="doc/book/using/using-agents/",
)


@pytest.fixture
def search(monkeypatch):
    """Runs the search tool as the agent does, with the given chunks as the result."""

    async def run(found, stored=None):
        async def fake_retriever(**_):
            return [c.model_copy(deep=True) for c in found]

        def fake_get_with_metadata(payload_filter, limit=10):
            condition = payload_filter.must[0]
            if isinstance(condition, models.HasIdCondition):
                hits = [c for c in stored if c.id in condition.has_id]
            else:
                parent_id = condition.match.value
                hits = [
                    c for c in stored or found if c.metadata["parent_id"] == parent_id
                ][:1]
            return [
                models.Record(
                    id=c.id,
                    payload={
                        "page_content": c.page_content,
                        "metadata": dict(c.metadata),
                    },
                )
                for c in hits
            ], None

        monkeypatch.setattr(tools_module, "ENABLE_RERANKING", False)
        monkeypatch.setattr(tools_module, "hybrid_retriever", fake_retriever)
        monkeypatch.setattr(tools_module, "get_with_metadata", fake_get_with_metadata)

        tool = next(
            t for t in get_tool_list(1, {}, "") if t.name == "fetch_from_vectordb"
        )
        return await tool.ainvoke(
            {"name": tool.name, "args": {"query": "q"}, "id": "1", "type": "tool_call"}
        )

    return run


@pytest.mark.parametrize(
    "metadata, title, url",
    [
        (
            {"title": "Using Jenkins agents", "path": "doc/book/using/using-agents/"},
            "Using Jenkins agents",
            "https://www.jenkins.io/doc/book/using/using-agents/",
        ),
        ({"plugin_name": "git"}, "git", "https://plugins.jenkins.io/git"),
        (
            {"title": "Agent is offline", "url": "/t/agent-is-offline/7329/2"},
            "Agent is offline",
            "https://community.jenkins.io/t/agent-is-offline/7329/2",
        ),
        ({"title": "A Reddit thread"}, "A Reddit thread", None),
        (
            {"title": "Untitled", "path": "doc/pipeline/steps/zulip/"},
            None,
            "https://www.jenkins.io/doc/pipeline/steps/zulip/",
        ),
        ({"title": "No link stored", "url": ""}, "No link stored", None),
    ],
)
def test_source_has_the_title_and_link_of_the_page(metadata, title, url):
    assert get_document_source(metadata) == {"title": title, "url": url}


@pytest.mark.parametrize(
    "text",
    ["Pipeline\nA Pipeline is", "Title: Pipeline\nDate: ", "Plugin name: Pipeline\n"],
)
def test_title_is_not_repeated(text):
    assert add_document_title(text, "Pipeline") == text


def test_title_is_added_when_the_text_starts_with_a_longer_word():
    text = "github is another plugin."
    assert add_document_title(text, "git") == f"Title: git\n{text}"


async def test_search_returns_the_title_and_the_source(search):
    message = await search([DOCS])

    assert (
        "DOCUMENT 0:\nTitle: Using Jenkins agents\nAgents run the steps."
        in message.content
    )
    assert message.artifact == [
        {
            "title": "Using Jenkins agents",
            "url": "https://www.jenkins.io/doc/book/using/using-agents/",
        }
    ]
    assert "https://www.jenkins.io" not in message.content


async def test_every_page_found_is_returned_in_order(search):
    plugin = make_chunk(
        "P_GIT", "Clones a repository.", data_source="plugin_docs", plugin_name="git"
    )
    message = await search([plugin, DOCS])

    assert "DOCUMENT 0:\nTitle: git\nClones a repository." in message.content
    assert message.artifact == [
        {"title": "git", "url": "https://plugins.jenkins.io/git"},
        {
            "title": "Using Jenkins agents",
            "url": "https://www.jenkins.io/doc/book/using/using-agents/",
        },
    ]


async def test_page_found_twice_is_listed_once(search):
    message = await search([DOCS, DOCS])

    assert "DOCUMENT 1:" in message.content
    assert len(message.artifact) == 1


async def test_code_block_gives_the_page_it_is_on(search):
    code_block = make_chunk(
        "CB_J_DOC_N_0",
        "agent any",
        data_source="jenkins_docs",
        related_id=DOCS.id,
    )
    message = await search([code_block], stored=[code_block, DOCS])

    assert [s["title"] for s in message.artifact] == ["Using Jenkins agents"]


async def test_page_without_title_or_link_is_not_a_source(search):
    message = await search([make_chunk("X", "Some text.", data_source="jenkins_docs")])

    assert "DOCUMENT 0:\nSome text." in message.content
    assert message.artifact == []
