# MRAgent — Memory-Reconstruction Agent

I built MRAgent to answer a question that kept bugging me while working on standard RAG pipelines: what happens when the answer to a question isn't sitting in any single chunk of retrieved text, but has to be pieced together from things said across a whole conversation?

Most memory systems for LLMs do one thing — embed everything, search once, hope the top-K chunks happen to contain the answer. That works fine for simple recall. It falls apart the moment a question needs multi-hop reasoning, like connecting a preference mentioned three turns ago to a constraint mentioned yesterday. MRAgent is my attempt at something closer to how people actually remember things: not a single lookup, but an active process of following one lead to the next until the picture is complete.

## What it actually does

MRAgent doesn't just retrieve — it reconstructs. Given a query, it plans out searches, runs them in parallel instead of one at a time, and keeps a running, prunable memory of what it's found so far so it doesn't spiral into repeating itself or drowning in its own context.

**Semantic graph memory.** Instead of matching keywords, MRAgent embeds conversation into a local vector store (ChromaDB) and organizes it into `Cues` and `Tags` — small, searchable entry points that lead back to the fuller content, rather than one flat pile of embeddings.

**Concurrent tool execution.** When the agent needs to look up three different things, it doesn't wait for one search to finish before starting the next. It fires them together with `asyncio`, which in practice has cut latency by more than half compared to doing everything sequentially.

**Self-pruning memory.** Long reasoning chains have a real failure mode — the model starts losing track of earlier context and either hallucinates or loops. MRAgent runs a background compression step that periodically summarizes what's been found so far into a dense strategy note, so the working memory doesn't just keep growing until it breaks.

**A state machine, not a chatbot loop.** The LLM never freewheels mid-reasoning. Every decision it makes is constrained to a strict JSON schema — it's picking a route, not writing prose — and that routing decision updates an isolated `ReconstructionState` object. The loop ends when a real finish condition is met, not when the model feels like stopping.

## Tech stack

- **Language:** Python 3.10+
- **LLM:** Google Gemini (2.5 Flash) via the `google-genai` SDK
- **Vector store:** ChromaDB (local, persistent)
- **Concurrency:** native `asyncio`

## Running it locally

```bash
git clone https://github.com/ibay-miz/mragent.git
cd mragent
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You'll need a Gemini API key — copy `.env.example` to `.env` and drop it in:

```bash
cp .env.example .env
# then edit .env and set GEMINI_API_KEY=your_key_here
```

Then run the demo:

```bash
python main.py
```

## Where this is headed

This is very much a project I'm building in the open while learning, not a finished product. Right now the focus is getting the core reconstruction loop solid against a handful of hand-written multi-hop test questions. Next up: a small persistence layer so memory survives across sessions, and a proper eval harness so I can actually measure retrieval quality instead of eyeballing it.

If you're curious about the reasoning behind the graph structure or want to see it fail in real time (it still does, sometimes), the `tests/` folder has the sample dialogue I've been using to sanity-check each piece as I build it.