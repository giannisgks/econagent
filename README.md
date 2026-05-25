# EconAgent: Agentic RAG Economics Assistant

EconAgent is a specialized AI research assistant built to analyze an academic corpus of economics and cryptocurrency papers. It uses an **Agentic RAG** architecture with **Hybrid Search** to provide cited, research-backed answers through a modern web interface.

## 🚀 Features

- **Agentic Reasoning:** Built with **LangGraph**, the system uses a multi-step loop to analyze questions, generate search queries, evaluate document relevance, and self-correct if initial results are insufficient.
- **Hybrid Search:** Combines **Vector Similarity** (ChromaDB) with **Keyword Matching** (BM25) to ensure high-accuracy retrieval of specific academic terminology.
- **Academic Corpus:** Pre-indexed with **154 research papers** (abstracts) from RePEc/IDEAS, covering Crypto, Banking, DeFi, and Monetary Systems.
- **Modern UI:** Sleek, Gemini-inspired web interface with **clickable citations** that show source abstracts in real-time.
- **Privacy First:** Runs entirely locally using **Ollama** (`llama3.1:8b`) and local embeddings.

## 🛠️ Tech Stack

- **Backend:** FastAPI, LangGraph, LangChain
- **Frontend:** Tailwind CSS, Inter UI
- **Database:** ChromaDB (Vector Store)
- **LLM:** Ollama (llama3.1:8b)
- **Search:** BM25Okapi

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd economics_helper
   ```

2. **Set up Virtual Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Install & Run Ollama:**
   Download Ollama from [ollama.com](https://ollama.com) and pull the required model:
   ```bash
   ollama pull llama3.1:8b
   ```

4. **Configure Environment:**
   Create a `.env` file for API expansion (optional):
   ```env
   REPEC_API_CODE=your_code_here
   ```

## 🏃 Usage

Start the web application:
```bash
python3 app.py
```
Open your browser and navigate to **`http://localhost:8000`**.

## 📄 Project Report
For a detailed breakdown of the architecture, challenges, and evaluation, see the [PROJECT_REPORT.md](PROJECT_REPORT.md).
