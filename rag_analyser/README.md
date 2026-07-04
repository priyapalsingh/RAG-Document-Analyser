# RAG Document Analyser

A simple Streamlit app for Retrieval Augmented Generation (RAG) with document upload, ChromaDB vector storage, and Groq-powered question answering.

## Features
- Upload PDF, CSV, or TXT documents
- Chunk text with configurable size and overlap
- Persist embeddings locally in `chroma_db`
- Retrieve the top relevant chunks for a query
- Generate answers using Groq LLM with a LangChain prompt
- Save conversation history locally

## Setup
```bash
cd rag_analyser
pip install -r requirements.txt
```

Create a `.env` file with:
```bash
GROQ_API_KEY=your_groq_api_key_here
```

## Run
```bash
streamlit run app.py
```
