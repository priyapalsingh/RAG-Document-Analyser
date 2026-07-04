# RAG Document Analyser

A Retrieval-Augmented Generation (RAG) application that lets you upload a PDF, store its content as vector embeddings, and ask natural-language questions about it — powered by open-source and free-tier tools.

## Overview

This project extracts text from a PDF, splits it into chunks, converts those chunks into embeddings, and stores them in a vector database. When you ask a question, the app retrieves the most relevant chunks and passes them to an LLM (via Groq) to generate a grounded answer — reducing hallucination and keeping responses tied to the actual document.

## Features

- 📄 Upload any PDF and process it in seconds
- 🔍 Semantic search over document content using vector embeddings
- 💬 Ask questions in natural language and get context-aware answers
- ⚡ Fast inference using Groq's LLM API (free tier)
- 🖥️ Simple, interactive UI built with Streamlit

## Tech Stack

| Component            | Tool                     |
|-----------------------|--------------------------|
| PDF Text Extraction   | PyMuPDF                  |
| Embeddings            | sentence-transformers    |
| Vector Database       | ChromaDB                 |
| LLM Inference         | Groq API                 |
| Frontend/UI           | Streamlit                |
| Environment Config    | python-dotenv            |

## Architecture

```
PDF Upload
    │
    ▼
Text Extraction (PyMuPDF)
    │
    ▼
Text Chunking
    │
    ▼
Embedding Generation (sentence-transformers)
    │
    ▼
Store in ChromaDB
    │
    ▼
User Question ──► Retrieve Relevant Chunks ──► Groq LLM ──► Answer
```

## Project Structure

```
rag_analyser/
├── app.py              # Streamlit UI and app entry point
├── rag_pipeline.py     # Core RAG logic: PDF processing, embedding, retrieval, LLM call
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed to GitHub)
├── .gitignore
└── README.md
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/priyapalsingh/RAG.git
   cd RAG/rag_analyser
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**

   Create a `.env` file in the `rag_analyser` folder with your Groq API key:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Run the app**
   ```bash
   streamlit run app.py
   ```

## Usage

1. Upload a PDF using the file uploader.
2. Click **Process PDF** — the app extracts text, generates embeddings, and stores them in ChromaDB.
3. Type your question in the input box and click **Ask**.
4. The app retrieves relevant chunks from the document and generates an answer using the Groq LLM.

## How It Works (Under the Hood)

- **Chunking:** The extracted PDF text is split into smaller, overlapping chunks so context isn't lost at chunk boundaries.
- **Embeddings:** Each chunk is converted into a numerical vector using `sentence-transformers`, capturing its semantic meaning.
- **Storage:** These vectors are stored in ChromaDB, a lightweight vector database optimized for similarity search.
- **Retrieval:** When a question is asked, it's also embedded, and ChromaDB returns the most semantically similar chunks.
- **Generation:** The retrieved chunks are passed as context to the Groq LLM, which generates a final, grounded answer.

## Future Improvements

- Support for multiple document formats (DOCX, TXT)
- Multi-document querying
- Conversation history / chat memory
- Source citation for retrieved chunks
- Deployment on Streamlit Cloud / HuggingFace Spaces

## License

This project is open-source and available for learning and portfolio purposes.
