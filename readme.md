# Dr. Anchor Reasoning

> A Socratic AI tutor that makes you think before it tells you anything. Upload a PDF, pick a topic, and get interrogated — kindly.

**Built by Shivam Joshi**

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Gradio](https://img.shields.io/badge/Gradio-UI-orange) ![LangChain](https://img.shields.io/badge/LangChain-RAG-green) ![Groq](https://img.shields.io/badge/Groq-LLaMA%203.1-purple)

---

## Overview

Dr. Anchor Reasoning is a RAG-powered AI tutor built on top of any PDF you provide. It has two modes: a freeform **Chat Mode** for open-ended Q&A, and a structured **Learning Mode** that walks you through a three-stage Socratic session — WHAT, WHY, and HOW — grading your reasoning along the way and giving you a final scored debrief.

Nothing is handed to you. The AI explains a concept, then goes dark while you reason. Floating hint bubbles scaffold your thinking based on your chosen difficulty. You write, you submit, you get graded. The experience is designed to feel like a demanding but caring teacher — not a search engine.

---

## Stack

| Layer | Technology | Role |
|---|---|---|
| LLM | Groq · LLaMA 3.1 8B Instant | Fast inference for all chat and grading calls |
| Embeddings | Google Gemini Embedding-001 | Semantic vector representations of PDF chunks |
| Vector Store | ChromaDB (in-memory) | Top-K similarity search over document chunks |
| Document Pipeline | LangChain | PDF loading, splitting, and retrieval orchestration |
| UI | Gradio | Web interface and event wiring |

---

## How It Works

### 1 — Ingest

PyPDFLoader reads the uploaded file (max 45 pages). Pages are split into 1000-character chunks with 200-character overlap, then embedded and stored in ChromaDB. A raw page map is also kept for direct `page N` lookups.

### 2 — Retrieve

Every query checks for a page-number pattern first. If found, it pulls that page directly. Otherwise, similarity search returns the top 4 most relevant chunks. Context is prepended to every LLM call.

### 3 — Generate (Chat Mode)

Full conversation history is maintained in a LangChain message list and sent with every call. The system prompt enforces the Dr. Anchor persona — Socratic, caring, page-citing, never fabricating.

### 4 — Learn (Learning Mode)

A five-stage state machine drives the session:

```
idle → what → why → how → results
```

Dr. Anchor explains the WHAT, then generates difficulty-calibrated floating hint bubbles for WHY and HOW stages. Each submitted answer is graded 0–10 via a structured JSON LLM call. The final debrief synthesises both grades with page-cited feedback.

---

## How to Run

### Prerequisites

```bash
pip install gradio langchain langchain-community langchain-google-genai langchain-groq chromadb pypdf
```

### Set secrets

```bash
export GEMINI_KEY=your_google_api_key
export GROQ_KEY=your_groq_api_key
```

> On Hugging Face Spaces, set these under **Settings → Secrets** instead.

### Launch

```bash
python anchor_reasoning.py
```

Gradio will open a local URL. `share=True` is already set, so you'll also get a public link.

---

## Features

- **RAG grounding** — Retrieval-augmented generation grounded entirely in your uploaded PDF. No hallucinated facts; page citations enforced by the system prompt.

- **Socratic learning** — Learning Mode forces you to write before you see answers. Structured WHAT → WHY → HOW progression across every session.

- **Difficulty levels** — Three hint modes: easy (direct clues), medium (indirect nudges), hard (abstract prompts only). Controls floating bubble generation.

- **Grading** — Structured JSON grading for WHY and HOW answers on a 0–10 scale, with a full debrief comparing your reasoning against the source material.

- **Direct page lookup** — Queries specifying "page N" bypass vector search entirely, pulling the exact page for precise reference lookups in chat mode.

- **Dual mode** — Chat Mode for open Q&A with full conversation memory; Learning Mode for deep focused sessions. Switchable at any time without re-uploading.

---

## Project Structure

```
anchor_reasoning.py
│
├── CONFIG          # Constants and environment variables
├── RAGEngine       # PDF ingestion, retrieval, and LLM chat state
├── Helpers         # Pure utility functions (HTML escaping, JSON parsing)
├── Screens         # Pure HTML generators (WHAT screen, bubble screen, results)
├── Handlers        # Event handlers connecting UI to engine
└── UI              # Gradio layout and event wiring
```

---

## License

MIT License · Built by Shivam Joshi