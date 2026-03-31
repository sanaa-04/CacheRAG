# Cache-Augmented Generation (CAG)

A Python implementation of **Cache-Augmented Generation (CAG)** — a retrieval-free approach that preloads relevant documents into an LLM's extended context window and reuses precomputed key-value (KV) cache at inference time, eliminating the need for repeated retrieval steps.

---

## What is CAG?

CAG is an alternative to standard RAG (Retrieval-Augmented Generation). Instead of querying external knowledge sources at every inference step, CAG:

- **Preloads** relevant documents into the LLM's context window
- **Precomputes** the model's KV cache
- **Reuses** this cache during inference — so responses are generated without additional retrieval

This notebook demonstrates two levels of CAG:

1. **Basic CAG** — a simple dictionary-based cache that stores exact query → response mappings
2. **Advanced CAG** — a semantic cache using FAISS + LangGraph that matches semantically similar queries and serves cached answers

---

## Project Structure

```
cache_augment_generation.ipynb   # Main notebook
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| `LangChain` | LLM orchestration |
| `LangGraph` | Stateful graph-based workflow |
| `OpenAI GPT-4o-mini` | Language model |
| `FAISS` | Vector similarity search for semantic cache |
| `HuggingFace Embeddings` | Sentence embeddings (`all-MiniLM-L6-v2`) |

---

## How It Works

### Basic CAG

```python
Model_Cache = {}

def cache_model(query):
    if Model_Cache.get(query):
        print("** Cache Hit **")
        return Model_Cache.get(query)
    else:
        print("*** Cache Miss – Executing Model ***")
        response = llm.invoke(query)
        Model_Cache[query] = response
        return response
```

- Exact query match → returns cached response instantly (0.00s)
- New query → calls GPT-4o-mini, stores result in cache

### Advanced CAG (LangGraph + Semantic Cache)

The advanced pipeline is a **stateful LangGraph workflow** with the following nodes:

```
normalize_query
      ↓
semantic_cache_lookup
      ↓
   [branch]
  ↙         ↘
cache_hit   retrieve
    ↓           ↓
respond     generate
            ↓
        cache_write
            ↓
           END
```

**Nodes explained:**

| Node | Description |
|------|-------------|
| `normalize_query` | Lowercases and strips the input query |
| `semantic_cache_lookup` | Searches FAISS cache for semantically similar past queries |
| `respond_from_cache` | Returns cached answer if similarity threshold is met |
| `retrieve` | Fetches relevant docs from the RAG vector store |
| `generate` | Generates answer using GPT-4o-mini with retrieved context |
| `cache_write` | Stores the new Q&A pair in the semantic FAISS cache |

---

## Configuration

```python
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim embeddings
VECTOR_DIM = 384
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
RETRIEVE_TOP_K = 4                  # Docs fetched from RAG store
CACHE_TOP_K = 3                     # Candidates checked in cache
CACHE_DISTANCE_THRESHOLD = 0.45     # L2 distance threshold (lower = more similar)
CACHE_TTL_SEC = 0                   # 0 = TTL disabled
```

---

## Example Output

```
# First query - Cache Miss
Q: "What is LangGraph?"
→ Cache hit?: False
→ Calls GPT-4o-mini, stores in cache

# Semantically similar query - Cache Hit
Q: "Explain about LangGraph?"
→ Cache hit?: True
→ Returns cached answer instantly (0.00s)

# Different topic - Cache Miss
Q: "Explain about LangGraph agents?"
→ Cache hit?: False
→ Fetches docs, generates new answer, writes to cache

# Semantically similar again - Cache Hit
Q: "Explain about agents in LangGraph?"
→ Cache hit?: True
→ Returns cached answer instantly
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- OpenAI API Key

### Install Dependencies

```bash
pip install langchain langgraph langchain-openai langchain-huggingface faiss-cpu sentence-transformers python-dotenv
```

### Environment Setup

Create a `.env` file:

```
OPENAI_API_KEY=your_openai_api_key_here
```

### Run the Notebook

```bash
jupyter notebook cache_augment_generation.ipynb
```

---

## Key Concepts

**Cache Hit** — Query is semantically similar to a previously answered question. Cached answer is returned instantly without calling the LLM.

**Cache Miss** — Query is new or semantically different. The full RAG pipeline runs: retrieve → generate → cache write.

**Semantic Similarity** — Uses L2 distance in FAISS vector space. If distance ≤ `CACHE_DISTANCE_THRESHOLD`, it's a cache hit.

---

## Benefits of CAG

- **Faster responses** — Cache hits return in ~0ms vs 10-20 seconds for LLM calls
- **Cost savings** — Fewer API calls to OpenAI
- **Consistent answers** — Same or similar questions get identical answers
- **Semantic flexibility** — Handles paraphrased questions intelligently
