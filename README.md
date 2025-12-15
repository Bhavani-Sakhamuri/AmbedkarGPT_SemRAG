# AmbedkarGPT

AmbedkarGPT is an **end-to-end Knowledge-Graph–augmented Retrieval-Augmented Generation (KG-RAG) system** built on the works of **Dr. B. R. Ambedkar**.
It combines **semantic chunking, knowledge graphs, community detection, hierarchical summarization, and hybrid retrieval** to answer user queries accurately using a local LLM via **Ollama**.


---

## 🚀 Features

* **Semantic Chunking (SemRAG-style)**

  * Dynamic semantic merging
  * Token-aware chunking (max 1024 tokens)
  * Sub-chunks (~128 tokens) with overlap

* **Knowledge Graph Construction**

  * Entity and relation extraction
  * NetworkX-based KG
  * Node/edge provenance tracking (chunk IDs)

* **Community Detection**

  * Graph-based community detection
  * Large-document structure discovery

* **Community Summarization**

  * Safe, neutral academic summaries
  * Designed to avoid LLM refusals
  * Persistent summaries reused across runs

* **Hybrid Retrieval**

  * Local retrieval: chunk-level semantic similarity
  * Global retrieval: KG community-level semantic similarity
  * Weighted fusion (α / β)

* **LLM Answer Generation**

  * Local LLM via Ollama (`llama3.2:1b`)
  * Context-aware answer synthesis

* **Dockerized**

  * Reproducible environment
  * Host-based Ollama integration
  * Persistent data volumes

---

## 🏗️ Architecture Overview

```
PDF → Semantic Chunking → Entity/Relation Extraction
    → Knowledge Graph → Community Detection
    → Community Summaries

Query → Query Embedding
      → Local Chunk Retrieval
      → Global Community Retrieval
      → Hybrid Ranking
      → LLM Answer Generation
```

---

## 📂 Project Structure

```
ambedkargpt/
├── data/
│   ├── processed/
│   │   ├── chunks.json
│   │   ├── knowledge_graph.pkl
│   │   └── community_summaries.json
│   └── Ambedkar_works.pdf
│
├── src/
│   ├── chunking/
│   │   ├── semantic_chunker.py
│   │   └── buffer_merger.py
│   │
│   ├── graph/
│   │   ├── entity_extractor.py
│   │   ├── graph_builder.py
│   │   ├── community_detector.py
│   │   └── summarizer.py
│   │
│   ├── retrieval/
│   │   ├── local_search.py
│   │   ├── global_search.py
│   │   └── ranker.py
│   │
│   ├── llm/
│   │   ├── llm_client.py
│   │   └── answer_generator.py
│   │
│   └── pipeline/
│       ├── ingest.py
│       └── ambedkargpt.py
│
├── config.yaml
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

---

## ⚙️ Configuration

All configuration is managed via `config.yaml`:

```yaml
chunking:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
  sentence_split_model: en_core_web_sm
  cosine_merge_threshold: 0.8
  max_tokens_per_chunk: 1024
  sub_chunk_tokens: 128
  sub_chunk_overlap: 32

llm:
  provider: ollama
  model: llama3.2:1b

retrieval:
  alpha: 0.7
  beta: 0.3
```

---

## 🧩 Ingestion Pipeline (One-Time)

Build chunks, KG, and summaries:

```bash
python -m src.pipeline.ingest --config config.yaml
```

Artifacts are saved to `data/processed/` and reused later.

---

## 💬 Query Pipeline (Interactive)

Run AmbedkarGPT:

```bash
python -m src.pipeline.ambedkargpt --config config.yaml
```

Example queries:

* "What were Ambedkar's views on the caste system?"
* "How did Ambedkar critique Hindu social structure?"

---

## 🐳 Docker Usage

### Build Image

```bash
docker build -t ambedkargpt .
```

### Run Container

```bash
docker run -it \
  -v %cd%/data:/app/data \
  ambedkargpt
```

> **Note:** Ollama must be running on the host at `http://localhost:11434`.

---

## 🧠 LLM Setup (Ollama)

Install and run Ollama:

```bash
ollama pull llama3.2:1b
ollama serve
```

The Docker container connects via:

```
http://host.docker.internal:11434
```


## 📌 Future Enhancements

* FAISS / vector DB integration
* FastAPI or Streamlit UI
* RAG evaluation (RAGAS)
* Docker Compose
* GPU support

---

