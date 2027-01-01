from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.embeddings import get_embedding_model
from rag.llm import load_llm, generate_answer

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DIR = BASE_DIR / "vector_store"


class HealthcareChatbot:

    def __init__(self):

        print("Loading embedding model...")

        self.embeddings = get_embedding_model()

        print("Loading FAISS database...")

        # Load only our own locally generated database.
        self.vector_db = FAISS.load_local(
            str(VECTOR_DIR),
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        print("Loading language model...")

        self.tokenizer, self.model = load_llm()

        print("Healthcare chatbot is ready!")


    def ask(self, question):

        question = question.strip()

        if not question:
            return {
                "answer": "Please enter a question.",
                "sources": []
            }

        if len(question) > 500:
            return {
                "answer": "Please enter a shorter question.",
                "sources": []
            }

        results = self.vector_db.similarity_search_with_score(
            question,
            k=3
        )

        # Initial experimental relevance threshold.
        relevant = [
            (doc, score)
            for doc, score in results
            if float(score) <= 1.0
        ]

        if not relevant:
            return {
                "answer": (
                    "I could not find sufficiently relevant "
                    "information in my healthcare knowledge base."
                ),
                "sources": []
            }

        context_parts = []
        sources = []
        seen_urls = set()

        instructions = (
    "Answer the exact question using only the context. "
    "Give a clear and complete answer in simple English. "
    "Include all relevant facts from the context. "
    "For definition questions, explain what the term means. "
    "For causes or symptoms, list the relevant items. "
    "Do not diagnose or prescribe medication. "
    "If the context is insufficient, say so.\n"
)

        for document, score in relevant:

            candidate = context_parts + [
                document.page_content
            ]

            candidate_prompt = (
                instructions
                + "\nQuestion: " + question
                + "\nContext:\n"
                + "\n\n".join(candidate)
                + "\nAnswer:"
            )

            token_count = len(
    self.tokenizer.encode(
        candidate_prompt,
        truncation=False,
        verbose=False
    )
)
            

            if token_count > 512:
                continue

            context_parts = candidate

            url = document.metadata["url"]

            if url not in seen_urls:

                sources.append({
                    "title": document.metadata["title"],
                    "source": document.metadata["source"],
                    "url": url
                })

                seen_urls.add(url)

        if not context_parts:
            return {
                "answer": "Insufficient usable context.",
                "sources": []
            }

        context = "\n\n".join(context_parts)

        prompt = (
            instructions
            + "\nQuestion: " + question
            + "\nContext:\n" + context
            + "\nAnswer:"
        )

        answer = generate_answer(
            prompt,
            self.tokenizer,
            self.model
        )

        return {
            "answer": answer,
            "sources": sources
        }


if __name__ == "__main__":

    chatbot = HealthcareChatbot()

    questions = [
        "What is pneumonia?",
        "What are the symptoms of pneumonia?",
        "What causes pneumonia?",
        "What is a chest X-ray?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("Question:", question)

        result = chatbot.ask(question)

        print("\nAnswer:", result["answer"])

        print("\nRetrieved sources:")

        for source in result["sources"]:

            print("-", source["title"])
            print(" ", source["url"])

    print("\nRAG chatbot testing completed!")
    print("For educational purposes only.")
    print("Not a substitute for medical advice.")