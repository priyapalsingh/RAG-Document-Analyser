import os
import tempfile

import chromadb
import fitz
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "document_chunks"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_embedding_model = None

load_dotenv(dotenv_path=ENV_PATH)


def get_embedding_model():
    """Load the embedding model once and reuse it."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def get_chroma_collection():
    """Create or load the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def extract_text_from_pdf(uploaded_file):
    """Save the uploaded PDF temporarily, then extract text with PyMuPDF."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        pdf_document = fitz.open(temp_path)
        extracted_pages = []
        image_only_pages = 0

        for page in pdf_document:
            # Try the standard text extraction first.
            page_text = page.get_text("text").strip()

            # Some PDFs return better results through word extraction.
            if not page_text:
                words = page.get_text("words")
                if words:
                    page_text = " ".join(word[4] for word in words).strip()

            if page_text:
                extracted_pages.append(page_text)
            elif page.get_images(full=True):
                image_only_pages += 1

        pdf_document.close()

        full_text = "\n\n".join(extracted_pages).strip()
        if full_text:
            return full_text

        if image_only_pages > 0:
            raise ValueError(
                "This PDF appears to be image-based or scanned, so PyMuPDF could not extract selectable text."
            )

        raise ValueError("PyMuPDF could not extract readable text from this PDF.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def chunk_text(text, chunk_size=500, chunk_overlap=50):
    """Split text into overlapping character-based chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap

    return chunks


def store_pdf_in_chroma(uploaded_file):
    """Extract text, create embeddings, and store chunks in ChromaDB."""
    text = extract_text_from_pdf(uploaded_file)

    chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
    if not chunks:
        raise ValueError("No text chunks were created from this PDF.")

    embedding_model = get_embedding_model()
    embeddings = embedding_model.encode(chunks).tolist()

    collection = get_chroma_collection()

    # Clear older chunks so the app answers based on the latest uploaded PDF.
    existing_ids = collection.get().get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)

    ids = [f"chunk_{index}" for index in range(len(chunks))]
    metadatas = [{"source": uploaded_file.name, "chunk_number": index + 1} for index in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def retrieve_relevant_chunks(question, top_k=3):
    """Embed the question and fetch the most relevant chunks from ChromaDB."""
    collection = get_chroma_collection()
    stored_items = collection.count()
    if stored_items == 0:
        raise ValueError("Please upload and process a PDF first.")

    top_k = min(top_k, stored_items)

    question_embedding = get_embedding_model().encode([question]).tolist()[0]
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved_chunks = []
    for chunk, metadata, distance in zip(chunks, metadatas, distances):
        retrieved_chunks.append(
            {
                "text": chunk,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return retrieved_chunks


def answer_question(question):
    """Retrieve context and generate an answer with Groq through LangChain."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to the .env file.")

    retrieved_chunks = retrieve_relevant_chunks(question, top_k=3)
    context = "\n\n".join(chunk["text"] for chunk in retrieved_chunks)

    prompt = PromptTemplate.from_template(
        "Answer the question based on the context below.\n"
        "Context: {context}\n"
        "Question: {question}"
    )

    model = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=groq_api_key,
    )

    chain = prompt | model | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return answer, retrieved_chunks
