# DSPy retriever and ReAct tools for live web search and page reading

A `dspy.Retrieve` whose corpus is the live web, and `dspy.Tool` wrappers for web search, page reading and ready data lists, on [SpecStream](https://specstream.ai/integrations/dspy?src=gh-dspy), the live web data engine. Drop `SpecStreamRM` in where DSPy's RAG tutorial uses a retriever and compile the module with any optimizer, as you would on a local index.

| File | What it is |
|---|---|
| `specstream_dspy.py` | `SpecStreamRM(k=5)`, and the tools `web_search`, `read_page` and `find_lists` |
| `rag.py` | The RAG module from DSPy's tutorial, with the live web as its corpus |
| `agent.py` | A `dspy.ReAct` agent that searches, reads the pages it needs and names its URLs |
| `specstream_api.py` | The calls underneath, standard library only |

Search runs on the fast tier: $1 per 1,000 searches, 937 ms median over 6,548 live calls in the 7 days to December 1, 2026. Page reading is $0.80 per 1,000 pages, PDFs and Office files included.

## Run

```bash
git clone https://github.com/specstream/dspy-specstream-retriever
cd dspy-specstream-retriever
python specstream_api.py check          # live, no key, nothing charged
```

```
API reachable: 70 drop-in APIs on 78 routes at https://api.specstream.ai
  ready list:    14,686 rows  /data/nursing-homes
  ready list:    10,885 rows  /data/nursing-homes/ownership/for-profit
  ready list:     7,504 rows  /data/nursing-homes/harm-citations
```

Get a key under Agents & API at [specstream.ai/workspace](https://specstream.ai/workspace). A new account gets $2 of credit with no card, which is 2,000 fast searches.

```bash
pip install -r requirements.txt
export SPECSTREAM_API_KEY=your_key OPENAI_API_KEY=your_openai_key
python rag.py "What changed in the latest stable release of PostgreSQL?"
python agent.py "Which US states passed AI hiring laws in 2026?"
```

`DSPY_MODEL` picks the model in `dspy.LM` form; it defaults to `openai/gpt-4.1-mini`. Any model DSPy supports works.

## In your program

```python
import dspy
from specstream_dspy import SpecStreamRM, TOOLS


class RAG(dspy.Module):
    def __init__(self):
        super().__init__()
        self.retrieve = SpecStreamRM(k=5)
        self.respond = dspy.ChainOfThought("context, question -> response")

    def forward(self, question):
        context = self.retrieve(question).passages   # "Title (https://url, 2026-11-30)\nbest matching lines"
        return self.respond(context=context, question=question)


agent = dspy.ReAct("question -> answer", tools=TOOLS)   # web_search, read_page, find_lists
```

Each passage starts with its page's title, URL and date, so the model can name its source, and `.urls` on the prediction keeps the URLs for your own checks. `find_lists` needs no key: it finds ready lists of companies, facilities and filings, such as the 14,686 US nursing homes at [/data/nursing-homes](https://specstream.ai/data/nursing-homes).

Tested on DSPy 3.5: `SpecStreamRM` is a `dspy.Retrieve`, the three tools load as `dspy.Tool` with their argument schemas, `dspy.ReAct` takes them, and `find_lists` runs live with no key.

## Prices

| | Price |
|---|---|
| Free credit when you sign up | $2, which is 2,000 fast searches, no card |
| Fast search | $1 per 1,000 |
| Extract API, page text as Markdown | $0.80 per 1,000 pages |
| [Monthly Pro Pass](https://specstream.ai/v1/billing/credit-plans/checkout?plan=starter) | $49 a month: 5,000 ready list rows a month and $49 of API credit |

## Links

* SpecStream for DSPy: [specstream.ai/integrations/dspy](https://specstream.ai/integrations/dspy)
* DSPy setup guide, with the MCP server for Deep Search lists: [specstream.ai/docs/integrations/dspy](https://specstream.ai/docs/integrations/dspy)
* Search API: [specstream.ai/search-api](https://specstream.ai/search-api)
* Extract API: [specstream.ai/extract-api](https://specstream.ai/extract-api)
* Prices: [specstream.ai/pricing](https://specstream.ai/pricing)

## Compare and switch

* Side by side: [SerpApi alternative](https://specstream.ai/alternatives/serpapi), [Exa alternative](https://specstream.ai/alternatives/exa), [Tavily alternative](https://specstream.ai/alternatives/tavily), [Firecrawl alternative](https://specstream.ai/alternatives/firecrawl)
* Every request ready to run in Postman: [SpecStream API collection](https://www.postman.com/specstream-9463290/specstream/collection/b1o0cmn/specstream-api)
* EU compliance data on the same key: [DORA Register of Information template](https://specstream.ai/dora-register-of-information-template), [NIS2 vendor monitoring](https://specstream.ai/nis2-vendor-monitoring), [EU AI Act vendor inventory](https://specstream.ai/eu-ai-act-vendor-inventory) and [due diligence answers](https://specstream.ai/compliance-ddq)
* Ready datasets searched in plain words: [dataset finder](https://specstream.ai/tools/dataset-finder), and open samples with DOIs: [SpecStream tools](https://zenodo.org/records/23904369) and [Open Web Authority 100K](https://zenodo.org/records/24798026)
* Current offers: [specstream.ai/deals](https://specstream.ai/deals)
* Monthly plans: Starter $49, Growth $199 and Scale $499, each fee paid back as API credit; Enterprise from $2,500 a month. Every new account starts with $2 of credit, no card: [specstream.ai/pricing](https://specstream.ai/pricing)

## License

MIT
