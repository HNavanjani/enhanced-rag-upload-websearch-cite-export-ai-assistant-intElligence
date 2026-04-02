# Enhanced Agentic RAG Assistant

LangChain | Groq | Tavily | FAISS | Streamlit | Docker

## Requirements

- Docker and Docker Compose installed
- Groq API key (free at console.groq.com)
- Tavily API key (free at tavily.com)

## Setup

1. Clone or copy the project folder.

2. Create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
TAVILY_API_KEY=tvly-your_key_here
```

3. Place any starting documents in the `knowledge_base/` folder (optional).

## Build and Run
```bash
docker compose up --build
```

Then open http://localhost:8501 in a browser.

On subsequent runs (image already built):
```bash
docker compose up
```

## Stop
```bash
docker compose down
```

## Features

- Multi-format document ingestion: PDF, DOCX, TXT, MD, CSV, PPTX, images
- Source mode selection: Knowledge Base / Web Search / Both
- Full source citations: document name, page number, text snippet
- Internet citations: URL and title
- Confidence score per answer
- Response time display
- Query caching (session)
- Prompt injection guardrails
- Follow-up question suggestions
- Export answers: PDF, DOCX, Markdown, TXT
- AI explanation mode
- KB dashboard: upload, delete, re-index, preview chunks
- Multi-document comparison table
- Session chat history with timestamps and collapsible entries

## Data Persistence

| Volume | Host path | Container path |
|---|---|---|
| Knowledge base | ./knowledge_base | /app/knowledge_base |
| FAISS indexes | ./app/core/indexes | /app/app/core/indexes |
| Outputs | ./outputs | /app/outputs |
| API keys | ./.env | /app/.env |

## Architecture

    User query
         |
    Intent detection (keyword pre-check + LLM classifier)
         |
    Query sanitisation + reformulation
         |
    Source router (KB / Web / Both)
         |
    FAISS retrieval (all KB docs) + Tavily web search
         |
    Prompt guardrail sanitisation
         |
    LLM answer generation (Groq llama-3.1-8b-instant)
         |
    Confidence extraction + citation assembly
         |
    Follow-up generation
         |
    Streamlit UI display + export
