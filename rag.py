"""Retrieval augmented generation on the live web, as in DSPy's RAG tutorial, with SpecStreamRM as the retriever.

    SPECSTREAM_API_KEY=... OPENAI_API_KEY=... python rag.py "What changed in the latest stable PostgreSQL release?"

The module compiles with any DSPy optimizer, as it would on a local index.
"""

import os
import sys

import dspy

from specstream_dspy import SpecStreamRM


class RAG(dspy.Module):
    def __init__(self, k: int = 5):
        super().__init__()
        self.retrieve = SpecStreamRM(k=k)
        self.respond = dspy.ChainOfThought("context, question -> response")

    def forward(self, question: str):
        context = self.retrieve(question).passages
        return self.respond(context=context, question=question)


if __name__ == "__main__":
    dspy.configure(lm=dspy.LM(os.environ.get("DSPY_MODEL", "openai/gpt-4.1-mini")))
    question = " ".join(sys.argv[1:]) or "What changed in the latest stable release of PostgreSQL?"
    print(RAG()(question=question).response)
