"""A dspy.ReAct agent that searches the live web, reads the pages it needs and finds ready data lists.

    SPECSTREAM_API_KEY=... OPENAI_API_KEY=... python agent.py "Which US states passed AI hiring laws in 2026?"
"""

import os
import sys

import dspy

from specstream_dspy import TOOLS


class Answer(dspy.Signature):
    """Answer from the live web, and name the URLs the answer rests on."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()
    sources: list[str] = dspy.OutputField(desc="the URLs used")


agent = dspy.ReAct(Answer, tools=TOOLS, max_iters=8)

if __name__ == "__main__":
    dspy.configure(lm=dspy.LM(os.environ.get("DSPY_MODEL", "openai/gpt-4.1-mini")))
    result = agent(question=" ".join(sys.argv[1:]) or "Which US states passed AI hiring laws in 2026?")
    print(result.answer)
    for url in result.sources:
        print(" ", url)
