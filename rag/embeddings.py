import json

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
def clean_text(text):

    unwanted_lines = {
        "basics",
        "summary",
        "start here",
        "learn more",
        "related issues",
        "specifics",
        "see, play and learn",
        "no links available",
        "research",
        "statistics and research",
        "clinical trials",
        "journal articles",
        "resources",
        "reference desk",
        "find an expert",
        "for you",
        "patient handouts",
        "skip to main content",
        "share",
        "print",
        "menu"
    }

    cleaned_lines = []
    seen = set()

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        normalized = line.lower()

        if normalized in unwanted_lines:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)

def load_documents():

    documents = []

    for file_path in sorted(KNOWLEDGE_DIR.glob("*.json")):

        with open(file_path, encoding="utf-8") as file:
            data = json.load(file)

        document = Document(
            page_content=clean_text(data["content"]),
            metadata={
                "title": data["title"],
                "source": data["source"],
                "url": data["url"],
                "retrieved_at": data["retrieved_at"]
            }
        )

        documents.append(document)

    if not documents:
        raise ValueError("No healthcare documents found")

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    return chunks


def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


if __name__ == "__main__":

    documents = load_documents()

    print("Total documents:", len(documents))

    chunks = create_chunks(documents)

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model...")

    embeddings = get_embedding_model()

    sample_vector = embeddings.embed_query(
        "What are the symptoms of pneumonia?"
    )

    print("\nEmbedding Verification")
    print("----------------------")
    print("Model:", EMBEDDING_MODEL)
    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)
    print("Embedding dimensions:", len(sample_vector))
    print("First five values:", sample_vector[:5])

    print("\nSample chunk:")
    print(chunks[0].page_content[:300])

    print("\nSource metadata:")
    print(chunks[0].metadata)

    print("\nEmbedding model verified successfully!")