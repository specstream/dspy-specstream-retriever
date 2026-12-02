"""SpecStream for DSPy: a live web retriever, and search and page reading as ReAct tools.

    from specstream_dspy import SpecStreamRM, web_search, read_page, find_lists

    retrieve = SpecStreamRM(k=5)                 # a dspy.Retrieve over the live web
    retrieve("EU AI Act guidance").passages      # each passage starts with the page's title and URL

    agent = dspy.ReAct("question -> answer", tools=[web_search, read_page, find_lists])

SPECSTREAM_API_KEY is read from the environment (Agents & API at https://specstream.ai/workspace).
Search costs $1 per 1,000 calls on the fast tier and page reading $0.80 per 1,000 pages.
"""

from __future__ import annotations

import json

import dspy

import specstream_api


def _passage(source: dict) -> str:
    published = f", {source['published'][:10]}" if source.get("published") else ""
    return f"{source.get('title') or ''} ({source.get('url')}{published})\n{source.get('snippet') or ''}".strip()


class SpecStreamRM(dspy.Retrieve):
    """A dspy.Retrieve whose corpus is the live web.

    Use it where DSPy's RAG tutorial uses a retriever: `self.retrieve = SpecStreamRM(k=5)` in a module's __init__,
    then `self.retrieve(question).passages` in forward. Every call is one fast search of up to 10 results."""

    def __init__(self, k: int = 5, api_key: str | None = None, callbacks=None):
        super().__init__(k=k, callbacks=callbacks)
        self.api_key = api_key

    def forward(self, query: str, k: int | None = None, **kwargs) -> dspy.Prediction:
        k = min(max(k if k is not None else self.k, 1), 10)
        sources = specstream_api.search(query, num=k, api_key=self.api_key)[:k]
        return dspy.Prediction(passages=[_passage(s) for s in sources], urls=[s["url"] for s in sources])


def web_search(query: str) -> list[str]:
    """Search the live web. Returns the title, URL, date and best matching lines of the top 5 pages."""
    return [_passage(s) for s in specstream_api.search(query, num=5)]


def read_page(url: str) -> str:
    """Read one web page, PDF or Office file and return its main text as Markdown, cut at 12,000 characters."""
    pages = specstream_api.extract([url], max_chars=12000)
    if not pages:
        return f"No text could be read from {url}"
    page = pages[0]
    return f"# {page.get('title') or url}\n{page['url']} ({page.get('status')})\n\n{page.get('text') or ''}"


def find_lists(query: str) -> str:
    """Find ready data lists of companies, facilities, filings or notices that match the words, with their
    row counts. Free. Use it when the question asks for a list rather than one fact."""
    return json.dumps(specstream_api.find_lists(query, limit=8))


TOOLS = [dspy.Tool(web_search), dspy.Tool(read_page), dspy.Tool(find_lists)]
