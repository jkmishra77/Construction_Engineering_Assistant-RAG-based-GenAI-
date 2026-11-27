# Engineering Assistant (RAG-based GenAI Chatbot)

A chatbot that answers questions using text retrieved from a Pinecone index (retrieval-augmented generation, RAG), with a Qwen model hosted on Groq.

The current web demo is set up to answer questions about a CV. Its intro text, sample questions and prompt live in [streamlit_app.py](streamlit_app.py).

![Architecture diagram](docs/architecture.svg)

## Features

| | Web app | Terminal chat |
|---|---|---|
| Entry point | `streamlit_app.py` | `backend/main.py` |
| Retrieval from Pinecone | Yes | No |
| Conversation control | Streamlit session state | Loop in `main.py`, one LangGraph run per question |

For the step-by-step flow of each, see [workflow.md](workflow.md).

## Tech stack

| Part | Choice |
|---|---|
| UI | Streamlit |
| LLM | `qwen/qwen3.8-27b` on Groq, through `langchain-groq` |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (768 dimensions), run locally |
| Vector database | Pinecone |
| Orchestration (terminal chat) | LangGraph |

## Project layout

```
streamlit_app.py     Web app and the RAG pipeline
backend/
  llm.py             Groq chat model
  embedding.py       Embedding model
  query.py           Pinecone search
  graph.py           LangGraph graph for one chat turn
  main.py            Terminal entry point and chat loop
docs/                Diagrams
requirements.txt     Python dependencies (unpinned)
```

## Prerequisites

- Python 3.11
- A [Groq](https://console.groq.com/) API key
- A [Pinecone](https://www.pinecone.io/) API key and an index that already contains your documents

## Setup

Commands are for Windows PowerShell.

```powershell
git clone https://github.com/jkmishra77/Construction_Engineering_Assistant-RAG-based-GenAI-.git
cd Construction_Engineering_Assistant-RAG-based-GenAI-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your-groq-key
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_HOST=your-index-host
```

`.env` and `.streamlit/secrets.toml` are listed in `.gitignore`. Keep real keys out of the repository. Values in `.env` override variables already set in your shell.

## Prepare the Pinecone index

This repository does **not** include code that loads documents into Pinecone. The index must be filled separately and match the following:

| Setting | Required value |
|---|---|
| Dimension | `768` |
| Metric | `cosine` (used by the project's current index) |
| Embedding model | `sentence-transformers/all-mpnet-base-v2` |
| Metadata | each vector has a `text` field holding the passage |
| Namespace | default |

If you change the embedding model, re-embed every document in the index.

## Run

Web app:

```powershell
streamlit run streamlit_app.py
```

Terminal chat, from the project root:

```powershell
$env:PYTHONPATH = "."
python backend\main.py
```

On macOS or Linux: `PYTHONPATH=. python backend/main.py`. Type `quit`, `exit` or `bye` to leave.

The first run downloads the embedding model, so the web app takes longer to start.

## Deploy on Streamlit Community Cloud

1. Create an app from this repository with `streamlit_app.py` as the main file.
2. Add the three settings to the app's **Secrets**:

   ```toml
   GROQ_API_KEY = "your-groq-key"
   PINECONE_API_KEY = "your-pinecone-key"
   PINECONE_INDEX_HOST = "your-index-host"
   ```

3. Deploy. Changes reach the deployed app only after they are pushed to the branch it runs from.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Groq returns `404 model_not_found` | The model in `backend/llm.py` is not available to your key. List current models with the command below, update `model_name`, then push if the app is deployed. |
| Groq returns an authentication error | `GROQ_API_KEY` in `.env` or in the app's Secrets. |
| The app fails while starting | All three settings are present. Clients are created when the modules are imported. |
| Pinecone rejects the query dimension | The index dimension is `768`. |
| Answers ignore your documents | The index has vectors in the default namespace, each with `text` metadata. |

List the models available to your key (PowerShell, from the project root with the environment active):

```powershell
python -c "from dotenv import load_dotenv; from groq import Groq; load_dotenv(); print(*sorted(m.id for m in Groq().models.list().data), sep=chr(10))"
```

## Known limitations

- **Retrieval looks only at the current question.** A follow-up such as "tell me more" has no earlier context to search with.
- **Chat history is sent to the model in full** on every turn, with no trimming.
- **No error handling** around the Pinecone or Groq calls.
- **No ingestion script, tests or pinned dependency versions.**
