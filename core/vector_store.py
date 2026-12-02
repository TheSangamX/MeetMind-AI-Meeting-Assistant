import os
import uuid

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # read API keys from the .env file

# "huggingface" = free local model (no API key, no limits)
# "gemini"      = Google API (no torch needed, good for the cloud; free tier has rate limits)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"


def get_embeddings():
    """Return the embedding model chosen by EMBEDDING_PROVIDER."""
    if EMBEDDING_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)   # reads GOOGLE_API_KEY

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=HF_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def build_vector_store(transcript: str) -> Chroma:
    """Split the transcript, embed every chunk and store them in a fresh in-memory Chroma collection."""
    print("Building vector store...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    # A new, unique collection for every meeting, so old meetings never mix with the new one
    collection_name = f"meeting_{uuid.uuid4().hex[:8]}"

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        collection_name=collection_name,
    )

    print(f"Vector store ready — {len(docs)} chunks stored.")
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):
    """Return a retriever that finds the k chunks most similar to a question."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


# ---------- Quick test (run from the project root) ----------
#   uv run python -m core.vector_store downloads\some_chunk.wav "your question"
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('Usage: python -m core.vector_store <chunk.wav or transcript.txt> "question"')
    else:
        path, question = sys.argv[1], sys.argv[2]

        if path.endswith(".wav"):
            from core.transcriber import transcribe_all

            text = transcribe_all([path])
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()

        store = build_vector_store(text)
        results = get_retriever(store).invoke(question)

        print(f"\nTop {len(results)} chunks for: {question}\n")
        for doc in results:
            print(f"[chunk {doc.metadata['chunk_index']}] {doc.page_content[:200]}...\n")