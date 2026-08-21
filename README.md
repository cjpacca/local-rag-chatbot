*🌐 [Leer en Español](README_es.md)*

# Local RAG Chatbot with LangChain & Ollama

A 100% local, private, and autonomous **Retrieval-Augmented Generation (RAG)** system. This project allows you to index entire directories of PDF files (books, study guides, manuals) and query them using natural language through an interactive console interface.

The system uses **linear algebra and vector space geometry** to retrieve the most relevant text chunks and forces the local Large Language Model (LLM) to answer strictly based on the provided context, heavily mitigating hallucinations.

## 🚀 System Architecture

The data flow is divided into two independent modules built with **LCEL (LangChain Expression Language)**:
1. **Data Ingestion (`store.py`):** Scans a document directory, extracts text, applies semantic chunking, generates 768-dimensional embeddings, and builds a persistent spatial index on disk.
2. **Retrieval & Generation (`chat.py`):** Transforms the user's query into a conceptual vector, performs a cosine similarity search, injects the context into a strict constraint prompt, and delegates the response generation to a local LLM.

## 🛠️ Tech Stack

- **Language:** Python 3
- **Orchestrator:** LangChain / LangChain Core (LCEL pipeline syntax)
- **Vector Database:** ChromaDB (Local disk persistence)
- **Local Models (via Ollama):**
  - Embeddings: `nomic-embed-text`
  - LLM (Brain): `llama3` (8B)

## 📦 Installation & Setup

### 1. Clone the repository and set up the environment
```bash
git clone [https://github.com/cjpacca/local-rag-chatbot.git](https://github.com/cjpacca/local-rag-chatbot.git)
cd local-rag-chatbot

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
### 2. Set up Local Models (Ollama)
Clone the repository and set up the environmen

Ensure you have Ollama installed and running on your machine, then download the required model weights:
```bash
ollama pull nomic-embed-text
ollama pull llama3
```

## Usage
The system is designed to be modular. You can index different topics into separate databases by passing arguments through the CLI.

#### Step 1: Index a PDF folder
Create a folder with your documents (e.g., my_guides) and index its content:
```bash
python store.py --docs my_guides --db db_guides
```

#### Step 2: Start the interactive chat
Connect to the specific database you want to query:
```bash
python chat.py --db db_guides
```

Developed locally for academic purposes and strict data privacy.