# MultiAgentChatSystem

A production-style multi-agent customer support system built with **LangGraph**, **VectorlessRAG**, and a **React + FastAPI** stack. Users interact through a mobile-first chat UI, and queries are automatically routed to the right agent by a local LLM (Mistral via Ollama).

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Agents](#agents)
- [How Routing Works](#how-routing-works)
- [Tech Stack](#tech-stack)
- [Setup & Running](#setup--running)
- [API Reference](#api-reference)
- [UI Features](#ui-features)
- [Adding a New Agent — Step by Step](#adding-a-new-agent--step-by-step)
- [Message Types Reference](#message-types-reference)

---

## Architecture Overview

```
Browser (React UI)
       │
       ▼
FastAPI Server  (api/server.py)
       │
       ▼
ChatSystem  (multi_agent/chat_system.py)
       │
       ▼
LangGraph StateGraph
       │
       ├─→ [orchestrate]  ← Mistral decides which agent(s) to call
       │         │
       │         └─→ route_after_orchestrate()
       │                  │
       │         ┌────────┼──────────────┐
       │         ▼        ▼              ▼
       │   [agent_A]  [agent_B]     [fallback]
       │    (parallel fan-out possible)
       │         │        │
       │         └────────┘
       │              ▼
       │         [aggregate]  ← merges / synthesizes results
       │              ▼
       └─────────── END
```

Every agent sits behind the same interface. The graph is rebuilt automatically when a new agent is added at runtime.

---

## Project Structure

```
MultiAgentChatSystem/
│
├── api/
│   ├── server.py          # FastAPI app — routes, lifespan startup, product discovery
│   └── schemas.py         # Pydantic request/response DTOs
│
├── multi_agent/
│   ├── chat_system.py     # Public facade — ChatSystem.chat(), add_product()
│   ├── registry.py        # AgentRegistry — maps product slugs to agent instances
│   ├── state.py           # LangGraph ChatState TypedDict
│   ├── models.py          # Domain models: ProductConfig, AgentResult, ChatResponse
│   ├── product_agent.py   # RAG agent — wraps VectorlessRAG per product
│   ├── payment_flow_agent.py  # Stateful flow agent for payment disputes
│   ├── driver_flow_agent.py   # Stateful flow agent for driver complaints
│   ├── mock_complaint_api.py  # Mock complaint registration (returns complaint ID)
│   ├── session.py         # SessionManager — persists conversation history
│   ├── llm.py             # OllamaClient + ChatOllamaClient wrappers
│   ├── config.py          # Settings (config.yaml + .env)
│   ├── logger.py          # Centralised logging
│   ├── exceptions.py      # Error hierarchy
│   └── graph/
│       ├── __init__.py    # build_graph() — compiles the LangGraph StateGraph
│       ├── nodes.py       # orchestrate, agent_{name}, aggregate, fallback nodes
│       ├── edges.py       # route_after_orchestrate() conditional edge
│       └── prompts.py     # Routing + aggregation prompt templates
│
├── products/
│   ├── olamoney_support/
│   │   ├── product.yaml
│   │   └── docs/olamoney_faq.md
│   ├── payment_support/
│   │   ├── product.yaml
│   │   └── docs/
│   │       ├── payment_related.md
│   │       └── FareBreakup.md
│   └── driver_support/
│       └── product.yaml
│
├── workspace/             # Auto-created — per-agent indexed document stores
│
├── ui/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── AppContext.jsx         # Global state (products, sessions, routing)
│   │   ├── api.js                 # fetch wrappers for backend
│   │   └── components/
│   │       ├── ChatView.jsx
│   │       ├── ChatWindow.jsx
│   │       ├── ChatInput.jsx      # Home input + active chat input
│   │       ├── ProductChips.jsx
│   │       ├── MessageBubble.jsx  # Renders all message types
│   │       ├── TypingIndicator.jsx
│   │       └── Toast.jsx
│   ├── vite.config.js
│   └── package.json
│
├── tests/
├── config.yaml
├── .env.example
└── README.md
```

---

## Agents

| Agent | Type | Description |
|---|---|---|
| `olamoney_support` | `rag` | Answers OlaMoney wallet queries (postpaid, billing, cashback, activation) using a markdown knowledge base |
| `payment_support` | `payment_flow` | Stateful flow for ride payment disputes. Sub-topics: Extra Payment, Cancellation Fee, Toll Charge (flow-based), Fare Breakup (RAG-based) |
| `driver_support` | `driver_flow` | Stateful flow for driver complaints — collects ride + issue details, registers a complaint, returns a complaint ID |

### Agent Types

**`rag`** — Answers questions by retrieving content from indexed markdown/PDF documents using the VectorlessRAG pipeline. Stateless.

**`payment_flow`** — Multi-step guided conversation for payment disputes. Each sub-topic can have its own data source: either a stateful flow (mock API calls) or a RAG document. New sub-topics can be added without changing the graph.

**`driver_flow`** — Multi-step guided conversation for driver complaints. Collects ride selection and issue details, then calls the complaint registration API.

---

## How Routing Works

1. **Chip selected (explicit routing):** The selected product slug is passed as `product_name` in the chat request. If multiple agents are registered, the routing LLM verifies the query belongs to the selected product. If not, a redirect message is returned.

2. **Home screen search (auto-routing):** When no product is selected and the user types a query, it is sent without a `product_name`. The orchestrate node calls Mistral with all product descriptions and the user's query. Mistral returns the most relevant agent slug via a structured tool call. The UI then transitions to that agent's session.

3. **Fallback:** If no agent matches (off-topic query), the fallback node returns a scripted message. In the home screen, a quirky response is shown instead.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM (local) | Mistral 7B via Ollama |
| Agent orchestration | LangGraph |
| RAG pipeline | VectorlessRAG + PageIndex |
| Backend | FastAPI + Uvicorn |
| Frontend | React 18 + Vite + Tailwind CSS |
| Session persistence | JSON files (per session ID) |

---

## Setup & Running

### Prerequisites

- Python 3.11+
- Node.js 18+
- [Ollama](https://ollama.com) running locally with Mistral pulled

```bash
ollama pull mistral
```

### 1. Install Python dependencies

```bash
# Install VectorlessRAG and PageIndex from local paths
pip install -e /path/to/VectorLessRAG/PageIndex/
pip install -e /path/to/VectorLessRAG/

# Install this project
cd MultiAgentChatSystem
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if needed (Ollama URL, model name, etc.)
```

### 3. Start the backend

```bash
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

The server auto-discovers all products under `products/*/product.yaml` on startup.

### 4. Start the frontend

```bash
cd ui
npm install
npm run dev
```

UI is available at `http://localhost:8080`.

---

## API Reference

### `GET /products`
Returns all registered product agents.

```json
[
  {
    "product_name": "olamoney_support",
    "display_name": "Olamoney Related",
    "description": "...",
    "is_ready": true
  }
]
```

### `POST /chat`
Send a user message and receive a response.

**Request:**
```json
{
  "session_id": "uuid-string",
  "query": "I was charged extra for my ride",
  "product_name": "payment_support"   // optional — omit for auto-routing
}
```

**Response:**
```json
{
  "answer": "I'm sorry to hear about this...",
  "sources_used": ["payment_support"],
  "routing_rationale": "...",
  "message_type": "ride_list",
  "data": { "rides": [...] }
}
```

### `GET /health`
Returns health status of the system (Ollama, model availability, agents).

---

## UI Features

| Feature | Description |
|---|---|
| Product chips | Select an issue type directly |
| Home search | Type a query — system auto-routes to the right agent |
| Conversation continuity | Sessions persist across messages within the same chip selection |
| Ride cards | Interactive cards with a "Select this ride" button |
| File upload | Proof of payment upload with 2-second verification delay |
| End chat | Type `end chat` to close session and download transcript as JSON |
| Complaint ID card | Displayed after a driver complaint is registered |
| Typing indicator | Animated dots shown while awaiting a response |
| Toast notifications | Success/error feedback for system events |
| Mobile optimised | Uses `100dvh` for correct sizing in mobile Chrome |

---

## Adding a New Agent — Step by Step

There are two patterns. Choose based on what your agent needs to do.

---

### Pattern A — RAG Agent (question answering from a document)

Use this when the agent needs to answer knowledge questions from a markdown or PDF file. No conversation flow required.

#### Step 1 — Create the product folder

```
products/<your_agent_id>/
├── product.yaml
└── docs/
    └── <your_agent_id>.md
```

#### Step 2 — Write `product.yaml`

```yaml
display_name: "Your Agent Title"
description: "Detailed description listing all topics, keywords, and scenarios this agent handles. The routing LLM uses this to decide when to send queries here — be specific."
agent_type: "rag"
```

**Tips for a good description:**
- List specific keywords users might type (e.g. "postpaid", "billing cycle", "cashback")
- Mention what is NOT handled (helps avoid mis-routing)
- Keep it under 2–3 sentences but dense with signal words

#### Step 3 — Write the knowledge document

`docs/<your_agent_id>.md` should contain:
- FAQ sections with Q&A pairs
- Key terms and their definitions
- Rules and conditions
- A `RETRIEVAL BOOSTERS` section at the bottom with relevant keywords

#### Step 4 — Restart the server

The server auto-discovers new products. No code changes needed.

```bash
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

---

### Pattern B — Flow Agent (guided multi-step conversation)

Use this when the agent needs to collect information across multiple turns, call APIs, or take actions based on user input (e.g. registering a complaint, processing a refund).

#### Step 1 — Create the product folder

```
products/<your_agent_id>/
└── product.yaml
```

No `docs/` folder needed (flow agents don't require documents).

#### Step 2 — Write `product.yaml`

```yaml
display_name: "Your Agent Title"
description: "Detailed description of what scenarios this agent handles."
agent_type: "your_flow_type"
```

The `agent_type` value must match what you register in the registry (Step 4).

#### Step 3 — Create the agent class

Create `multi_agent/your_flow_agent.py`. The class must implement this interface:

```python
class YourFlowAgent:
    def __init__(self, config: ProductConfig, *, llm_client=None) -> None: ...

    def initialize(self) -> None:
        """Called once on startup. Create directories, load data. Set self._ready = True."""

    @property
    def product_name(self) -> str: ...      # must match product folder name

    @property
    def display_name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def is_ready(self) -> bool: ...

    @property
    def doc_ids(self) -> List[str]:
        return []                           # return [] for flow agents

    def query(
        self,
        question: str,
        history: Optional[List[ConversationMessage]] = None,
        session_id: str = "",
    ) -> AgentResult:
        """
        Main entry point. Called once per user message.
        Must NEVER raise — catch all exceptions internally.
        Must be thread-safe (use a lock around shared state).
        """
```

**State machine pattern** (recommended):

```python
def query(self, question, history=None, session_id="") -> AgentResult:
    state = self._load_state(session_id)
    step = state.get("step", "INIT")

    if step == "INIT":
        return self._handle_init(state, session_id)
    if step == "AWAIT_SOMETHING":
        return self._handle_something(state, session_id, question)
    if step == "COMPLETED":
        self._reset_state(session_id)
        return self._handle_init({...}, session_id)
```

**AgentResult fields:**

```python
AgentResult(
    product_name="your_agent_id",
    answer="Text shown in chat bubble",
    message_type="text",        # see Message Types Reference below
    data={"key": "value"},      # optional structured payload for the UI
    error=None,                 # set to string on failure
)
```

**State persistence** — use JSON files per session:

```python
def _load_state(self, session_id: str) -> dict:
    path = self._state_dir / f"{session_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"step": "INIT"}

def _save_state(self, session_id: str, state: dict) -> None:
    path = self._state_dir / f"{session_id}.json"
    path.write_text(json.dumps(state, indent=2))
```

#### Step 4 — Register the agent type in the registry

Open `multi_agent/registry.py` and add your type to `_make_agent()`:

```python
def _make_agent(config: ProductConfig, *, llm_client=None) -> AnyAgent:
    if config.agent_type == "payment_flow":
        from multi_agent.payment_flow_agent import PaymentFlowAgent
        return PaymentFlowAgent(config, llm_client=llm_client)
    if config.agent_type == "driver_flow":
        from multi_agent.driver_flow_agent import DriverFlowAgent
        return DriverFlowAgent(config, llm_client=llm_client)
    if config.agent_type == "your_flow_type":              # ← add this
        from multi_agent.your_flow_agent import YourFlowAgent
        return YourFlowAgent(config, llm_client=llm_client)
    return ProductAgent(config, llm_client=llm_client)
```

#### Step 5 — Handle new message types in the UI (if needed)

If your agent returns a new `message_type` value, add a rendering branch in `ui/src/components/MessageBubble.jsx`:

```jsx
{messageType === 'your_message_type' && message.data && (
  <div className="mt-3 ...">
    {/* render your custom card using message.data */}
  </div>
)}
```

#### Step 6 — Restart the server

```bash
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

---

### Pattern C — Flow Agent with RAG Sub-topics

Use this when a single agent handles multiple issue types, where some are guided flows and others are answered from documents.

Follow **Pattern B** to create the agent. Inside the agent, define sub-topics with a `"type"` field:

```python
_SUB_TOPIC_ROUTING = {
    "my_flow_subtopic": {
        "display": "Flow Sub-topic",
        "type": "flow",                         # guided conversation
        "keywords": ["keyword1", "keyword2"],
    },
    "my_rag_subtopic": {
        "display": "RAG Sub-topic",
        "type": "rag",                          # answered from a document
        "document": "products/<id>/docs/file.md",
        "keywords": ["keyword3", "keyword4"],
    },
}
```

In `initialize()`, call `_init_rag_handlers()` to create a `ProductAgent` for each `"rag"` sub-topic. In `query()`, detect the sub-topic first — rag sub-topics bypass the flow and return an answer immediately; flow sub-topics proceed through the state machine.

See `multi_agent/payment_flow_agent.py` for a full implementation reference.

---

## Message Types Reference

The `message_type` field in `AgentResult` controls how the UI renders the response.

| Value | UI behaviour | Required `data` fields |
|---|---|---|
| `"text"` | Plain chat bubble | none |
| `"ride_list"` | Renders selectable ride cards | `{ "rides": [...] }` |
| `"upload_prompt"` | Hides text input, shows file upload button | optional `{ "selected_ride": {...} }` |
| `"refund_success"` | Green success banner below the text | none |
| `"refund_failure"` | Red failure banner below the text | none |
| `"complaint_registered"` | Green card with large complaint ID | `{ "complaint_id": "XXXX", "ride": {...} }` |

To add a new type: define it in your agent's `query()` return value and add a matching render block in `MessageBubble.jsx`.
