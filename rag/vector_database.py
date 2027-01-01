from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.embeddings import (
    load_documents,
    create_chunks,
    get_embedding_model
)

BASE_DIR = Path(__file__).resolve().parent

VECTOR_DIR = BASE_DIR / "vector_store"


def build_vector_database():

    print("Loading healthcare documents...")

    documents = load_documents()

    print("Total documents:", len(documents))

    chunks = create_chunks(documents)

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model...")

    embeddings = get_embedding_model()

    print("\nCreating FAISS vector database...")

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_db.save_local(str(VECTOR_DIR))

    print("\nFAISS Database Summary")
    print("----------------------")
    print("Total vectors:", vector_db.index.ntotal)
    print("Vector dimensions:", vector_db.index.d)
    print("Database location:", VECTOR_DIR)

    print("\nFAISS database created successfully!")

    return vector_db


if __name__ == "__main__":

    build_vector_database()