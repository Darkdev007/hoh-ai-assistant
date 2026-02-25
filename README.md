# 🎧 HOH AI Assistant — Real-Time Transcription & Q&A for the Deaf and Hard of Hearing

> A real-time AI-powered assistant that transcribes live speech and answers questions about the conversation — built specifically for individuals who are deaf or hard of hearing.

---

## 🎬 Demo

👉 [Watch the demo here](https://www.loom.com/share/a292b797d5fb4809a710083ad188b281)

---

## 🧠 What It Does

HOH AI Assistant listens to live speech, transcribes it in real time on screen, and allows the user to ask questions about what was said — all powered by a hybrid RAG pipeline.

This means a deaf or hard of hearing user in a lecture, boardroom, or medical appointment can:
- Follow the conversation live as words appear on screen instantly
- Ask questions like *"What did they say about the deadline?"* or *"Summarise the last 5 minutes"*
- Get accurate, context-aware answers grounded in the actual transcript

---

## 🏗️ Architecture

```
Microphone
    ↓
AssemblyAI Universal-Streaming (WebSocket)
    ↓
Real-time transcript displayed on screen
    ↓
On Stop → transcript saved to JSON
    ↓
Chunked (150 tokens, 20 overlap) → LangChain RecursiveCharacterTextSplitter
    ↓
Embedded → OpenAI text-embedding-3-small (1024 dimensions)
    ↓
Stored → Pinecone Vector DB (dotproduct metric)
    ↓
User asks question
    ↓
Hybrid Search (Dense + BM25 Sparse, alpha=0.6) + namespace filter
    ↓
Reranked → Pinecone bge-reranker-v2-m3 (top 3)
    ↓
Answer generated → GPT-4o-mini with conversation history
    ↓
Saved → MongoDB + returned to Gradio UI
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Speech to Text | AssemblyAI Universal-Streaming |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | Pinecone |
| Sparse Encoding | BM25Encoder (pinecone-text) |
| Reranking | bge-reranker-v2-m3 |
| LLM | GPT-4o-mini |
| Conversation Storage | MongoDB |
| Frontend | Gradio |
| Audio Capture | PyAudio |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- AssemblyAI API key
- OpenAI API key
- Pinecone API key
- MongoDB URI

### Installation

```bash
git clone https://github.com/darkdev007/hoh-ai-assistant.git
cd hoh-ai-assistant
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the root directory:

```
ASSEMBLYAI_API_KEY=your_assemblyai_key
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
MONGODB_URI=your_mongodb_uri
```

### Run

```bash
gradio main.py
```

---

## 📖 How to Use

1. **Click Start** — microphone begins capturing audio
2. **Speak freely** — transcript appears on screen in real time
3. **Click Stop & Save** — transcript is chunked, embedded and stored in Pinecone
4. **Ask a question** — type any question about the conversation and get an AI-powered answer

---

## ✨ Key Features

- **Real-time transcription** — words appear on screen as they are spoken with ~300ms latency
- **Pause & Resume** — pause transcription without losing context
- **Hybrid search** — combines semantic dense search with BM25 sparse search for more accurate retrieval
- **Cross-encoder reranking** — ensures the most relevant chunks are passed to the LLM
- **Conversation memory** — remembers previous questions within a session
- **Session isolation** — each session has its own namespace so transcripts never mix

---

## 📁 Project Structure

```
hoh-ai-assistant/
│
├── main.py                     # Gradio UI and app orchestration
├── transcript_storage.json     # Temporary transcript storage
│
├── speech_to_text/
│   └── stt.py                  # AssemblyAI WebSocket streaming
│
└── rag_pipeline/
    ├── chunking.py             # Text splitting and document creation
    ├── embedding_storage.py    # Pinecone storage
    ├── retrieval.py            # Hybrid search and reranking
    └── brain.py                # LLM Q&A and conversation history
```

---

## 👤 Author

**[Ayodele Oluwatobiloba Joshua]**
GitHub: [@darkdev007](https://github.com/darkdev007)
LinkedIn: [Tobiloba Ayodele](https://www.linkedin.com/in/tobiloba-ayodele/)

---

## 📄 License

MIT License — feel free to use and build on this project.
