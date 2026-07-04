import os

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import answer_question, store_pdf_in_chroma

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"))

st.set_page_config(page_title="RAG Document Analyser", layout="wide")

st.title("RAG Document Analyser")
st.write("Upload a PDF, store it in ChromaDB, and ask questions about its contents.")

# PDF uploader for the document the user wants to analyse.
uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])

if st.button("Process PDF"):
    if uploaded_pdf is None:
        st.warning("Please upload a PDF first.")
    else:
        with st.spinner("Extracting text and storing embeddings..."):
            try:
                chunk_count = store_pdf_in_chroma(uploaded_pdf)
                st.success(f"PDF processed successfully. Stored {chunk_count} chunks in ChromaDB.")
            except Exception as error:
                st.error(f"Error while processing the PDF: {error}")

# Input box for the user's question.
question = st.text_input("Ask a question about the uploaded PDF")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving context and generating answer..."):
            try:
                answer, retrieved_chunks = answer_question(question)
                st.subheader("AI Answer")
                st.write(answer)

                with st.expander("Retrieved Chunks"):
                    for index, chunk in enumerate(retrieved_chunks, start=1):
                        st.markdown(f"**Chunk {index}**")
                        st.write(chunk["text"])
                        st.caption(
                            f"Source: {chunk['metadata']['source']} | "
                            f"Chunk: {chunk['metadata']['chunk_number']} | "
                            f"Distance: {chunk['distance']:.4f}"
                        )
            except Exception as error:
                st.error(f"Error while answering the question: {error}")
