from pathlib import Path
from langchain_community.vectorstores import FAISS
from rag.embeddings import get_embedding_model

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DIR = BASE_DIR / "vector_store"


def test_retrieval():

    print("Loading embedding model...")

    embeddings = get_embedding_model()

    print("Loading FAISS vector database...")

    # Only load our own locally generated index.
    vector_db = FAISS.load_local(
        str(VECTOR_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    questions = [
        "What is pneumonia?",
        "What are the symptoms of pneumonia?",
        "What causes pneumonia?",
        "How is pneumonia treated?",
        "What is a chest X-ray?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        results = vector_db.similarity_search_with_score(
            question,
            k=3
        )

        for index, (document, score) in enumerate(
            results, start=1
        ):

            print(f"\nResult {index}")
            print("Title:", document.metadata["title"])
            print("Source:", document.metadata["source"])
            print("URL:", document.metadata["url"])
            print("Distance:", round(float(score), 4))
            print("Content:", document.page_content[:400])

    print("\nRetrieval testing completed successfully!")


if __name__ == "__main__":
    test_retrieval()