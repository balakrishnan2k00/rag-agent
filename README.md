# RAG Agent -- Learning Project

A small, hand-rolled RAG + agent system. No LangChain, no LlamaIndex, no
managed vector DB -- every step is visible so you actually see what those
frameworks are doing under the hood before you adopt one.

## What it does

1. You drop PDFs into `docs/`
2. `ingest.py` chunks and embeds them into a local `store.json`
3. `agent.py` answers your questions -- but first **decides** whether it
   needs to search your docs, do a calculation, or just answer directly
   (that decision step is the "agent" part)

## Setup

```bash
cd rag-agent
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your Azure OpenAI values:

```bash
cp .env.example .env
```

You'll need:
- An Azure OpenAI resource with two **deployments**:
  - an embedding model (e.g. `text-embedding-3-small`)
  - a chat model (e.g. `gpt-4o-mini`)
- The deployment **names** (not the underlying model names -- whatever you
  typed when you created the deployment in Azure OpenAI Studio) go in
  `AZURE_EMBEDDING_DEPLOYMENT` and `AZURE_CHAT_DEPLOYMENT`

## Run it

```bash
# 1. Add some PDFs to docs/, then:
python ingest.py

# 2. Ask questions:
python agent.py
```

Try a few of each kind to see the routing work:
- `"What does my document say about X?"` --> routes to `needs_docs`
- `"What's 240 * 17?"` --> routes to `needs_math`
- `"What's the capital of France?"` --> routes to `general_knowledge`

## How the pieces fit together

```
docs/*.pdf
    |
    v  (ingest.py)
chunk --> embed --> store.json
                        |
question ------> decide_route()  (agent.py)
                        |
        +---------------+---------------+
        |               |               |
   needs_docs      needs_math    general_knowledge
        |               |               |
   embed query    calculator       direct answer
   + search           tool
   store.json
        |
   build prompt
   with citations
        |
        v
     answer
```

## Where to go next, once this feels easy

- Swap `store.py`'s brute-force search for **Azure AI Search** (vector
  index) -- same interface, just backed by a real service. This is the
  natural next step given your Azure background.
- Add a **second tool** (e.g. a web search call) so the router has 4
  options instead of 3 -- proves the pattern scales.
- Add **conversation memory** so follow-up questions ("what about page 2?")
  work without re-stating context.
- Try **structured extraction**: instead of free-text answers, have the
  agent return JSON (this connects directly to the resume-parsing prompt
  work you've been doing -- same "force structured output" problem).
- Once you're comfortable with what's happening manually, try
  re-implementing the same agent in LangChain or Semantic Kernel and
  compare -- you'll actually understand what the abstraction is buying you.

## Notes on the bits worth understanding deeply

- **Chunking** (`ingest.py`): chunks overlap by 50 tokens so a sentence
  spanning a chunk boundary isn't lost entirely from either chunk. Chunk
  size is a real tradeoff -- too small loses context, too large dilutes
  relevance scoring and costs more per query.
- **Cosine similarity** (`store.py`): measures the *angle* between two
  vectors, not their distance -- that's why it's the standard choice for
  embeddings, where magnitude isn't meaningful but direction (semantic
  content) is.
- **The 0.2 relevance threshold** in `answer_from_docs`: a crude guard
  against hallucinating an answer when nothing in your docs is actually
  relevant. Worth tuning once you see real scores from your own PDFs.
