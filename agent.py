"""
Step 2: The agent loop.

This is the "agentic" part: instead of always doing RAG, the agent first
decides WHAT KIND of question it's facing, then routes to the right action:

    needs_docs        -> retrieve from your PDFs, answer with citations
    needs_math         -> use a calculator tool
    general_knowledge -> just answer, no retrieval needed

That decide -> act -> respond pattern is the core of every agent, no matter
how fancy the framework around it gets later.

Run interactively:
    python agent.py
"""
import re
from azure_client import embed_text, chat
from store import search

ROUTE_OPTIONS = ["needs_docs", "needs_math", "general_knowledge"]


def decide_route(question: str) -> str:
    """Ask the model to classify the question before doing anything else."""
    prompt = f"""Classify this question into exactly one category. Reply with
ONLY the category name, nothing else.

Categories:
- needs_docs: requires looking up specific information from the user's own documents
- needs_math: requires a numeric calculation
- general_knowledge: can be answered from general world knowledge, no lookup needed

Question: {question}

Category:"""

    result = chat([{"role": "user", "content": prompt}], temperature=0)
    result = result.strip().lower()

    for option in ROUTE_OPTIONS:
        if option in result:
            return option
    return "general_knowledge"  # safe fallback


def calculator_tool(question: str) -> str:
    """A deliberately tiny tool: extracts a math expression and evaluates it.
    This stands in for 'any external tool' â€” a web search, a database call,
    an API â€” the pattern is identical: agent decides to call it, gets a
    result back, and uses that result to respond."""
    prompt = f"""Extract ONLY the arithmetic expression from this question,
using just numbers and + - * / ( ). No words, no units.

Question: {question}

Expression:"""
    expression = chat([{"role": "user", "content": prompt}], temperature=0).strip()

    # only allow safe characters before eval
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        return f"Couldn't safely extract a calculation from: {expression!r}"

    try:
        result = eval(expression)  # safe here: input is regex-restricted above
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation failed on '{expression}': {e}"


def answer_from_docs(question: str, k: int = 3) -> str:
    """The actual RAG step: embed the question, retrieve top-k chunks,
    build a grounded prompt, and answer with citations to the source file."""
    query_embedding = embed_text(question)
    top_chunks = search(query_embedding, k=k)

    if not top_chunks or top_chunks[0]["score"] < 0.2:
        return "I couldn't find anything relevant in your documents for that."

    context = "\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_id']}, relevance {c['score']:.2f}]\n{c['text']}"
        for c in top_chunks
    )

    prompt = f"""Answer the question using ONLY the context below. If the
context doesn't contain the answer, say so plainly. Cite the source file
name for any claim you make.

Context:
{context}

Question: {question}

Answer:"""

    return chat([{"role": "user", "content": prompt}])


def answer_general(question: str) -> str:
    return chat([{"role": "user", "content": question}])


def run_agent(question: str) -> str:
    route = decide_route(question)
    print(f"  [agent] routed to: {route}")

    if route == "needs_docs":
        return answer_from_docs(question)
    elif route == "needs_math":
        return calculator_tool(question)
    else:
        return answer_general(question)


def main():
    print("RAG Agent ready. Ask questions about your docs, ask general questions,")
    print("or throw in some math. Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
