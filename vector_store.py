import chromadb
from sentence_transformers import SentenceTransformer

# Initialize ChromaDB with persistence
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("pdf_collection")

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def store_embeddings(chunks, pdf_name="file"):
    """
    Store PDF text chunks with unique IDs based on the PDF filename.
    Prevents ID collision when uploading multiple PDFs.
    """
    ids = []
    embeddings = []
    pdf_prefix = pdf_name.replace(" ", "_").lower()

    for i, chunk in enumerate(chunks):
        ids.append(f"{pdf_prefix}_chunk_{i}")
        embeddings.append(model.encode(chunk).tolist())

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )


def query_embeddings(query):
    """
    Query the vector database.
    Returns top 5 most similar chunks.
    """
    query_embedding = model.encode(query).tolist()

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )
        return results
    except Exception as e:
        return {"documents": [[]], "error": str(e)}


def clear_embeddings():
    """
    Deletes all stored PDF embeddings.
    Useful during debugging.
    """
    chroma_client.delete_collection("pdf_collection")