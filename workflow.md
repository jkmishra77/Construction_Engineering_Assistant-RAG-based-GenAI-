# Workflow

How a request moves through the Engineering Assistant. For setup and configuration, see the [README](README.md).

![Workflow diagram](docs/workflow.svg)

The components these steps use are shown in the [architecture diagram](docs/architecture.svg).

## Before the first question

**Fill the index (outside this repository).** Documents are split into passages, embedded with `sentence-transformers/all-mpnet-base-v2`, and stored in Pinecone with the passage in a `text` metadata field. No code here performs this step.

**Start the web app.** Importing the backend modules in [streamlit_app.py](streamlit_app.py) creates three shared objects:

| Order | Module | Creates |
|---|---|---|
| 1 | [backend/llm.py](backend/llm.py) | loads `.env` (overriding existing variables), then creates the Groq chat model |
| 2 | [backend/query.py](backend/query.py) | the Pinecone client and index handle |
| 3 | [backend/embedding.py](backend/embedding.py) | the embedding model, downloading it on first use |

A missing setting or a failed model download stops the app at this stage.

## Web app: one question

Streamlit reruns `streamlit_app.py` from the top on each interaction. The script first redraws the saved history, then handles any new input.

| Step | Action | Result |
|---|---|---|
| 1 | The user submits a question in the chat box | the question appears on the page |
| 2 | `embeddings.embed_query(question)` | a 768-number vector |
| 3 | `query_vector(vector, top_k=3)` | up to 3 matches with metadata |
| 4 | Join the `text` field of each match with newlines | the context string |
| 5 | Add the raw question to `st.session_state.messages` | history updated |
| 6 | Build the model input: earlier history plus a temporary message holding the context and question | the list sent to the model |
| 7 | `llm.invoke(...)` calls Groq | the reply |
| 8 | Add the reply to history and write it to the page | ready for the next question |

### What the model sees and what is saved

The temporary message built in step 6 looks like this:

```text
Context: Reply to the question of the user from CV of DR J K Mishra:
<passage 1>
<passage 2>
<passage 3>

User: <question>
```

| | Saved history | Sent to the model |
|---|---|---|
| Earlier questions and replies | yes | yes |
| Current question | raw text | wrapped with instruction and context |
| Retrieved passages | no | current turn only |

As a result:

- Retrieved passages never appear in the chat window.
- Passages from earlier turns are not sent again; the model sees only the earlier questions and its own replies.
- There is no separate system message. The instruction travels inside each turn's message.
- The search in step 3 uses the current question only.

## Terminal chat

[backend/main.py](backend/main.py) runs the conversation loop, and [backend/graph.py](backend/graph.py) defines the graph that answers one question. This path does not search Pinecone.

The graph state holds one value, `messages`, merged by LangGraph's `add_messages`.

1. `main.py` builds the graph, starts the history with a welcome message and prints it.
2. It prompts `You:`. The words `quit`, `exit` and `bye` end the chat; blank input is ignored.
3. It calls `app.invoke` with the history and the new question.
4. The graph runs `START` → `chatbot_node` → `END`. `chatbot_node` sends the full history to the model and adds the reply.
5. `main.py` prints the reply, keeps the returned history and goes back to step 2.

Each question is a separate graph run, so LangGraph's recursion limit does not restrict the length of a conversation. History is held in memory and is lost when the program exits.

## Where a request can fail

| Stage | Cause | Effect in the web app |
|---|---|---|
| Startup | missing key or index host | the app does not load |
| Step 3 | wrong index dimension, key or host | error shown, no reply |
| Step 3 | no matches | the model is still called, with empty context |
| Step 7 | model unavailable or invalid Groq key | error shown; the question stays in history without a reply |

## Changing the model

1. Check which models your Groq key can use (see [Troubleshooting](README.md#troubleshooting)).
2. Set `model_name` in [backend/llm.py](backend/llm.py).
3. Run the web app locally and ask a question.
4. Commit and push. A deployed app keeps using the old model until the change reaches its branch.
