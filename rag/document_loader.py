import json
import time
import requests

from pathlib import Path
from datetime import datetime, timezone
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent

SOURCES_FILE = BASE_DIR / "sources.json"
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"


def fetch_document(source):

    response = requests.get(
        source["url"],
        timeout=30,
        headers={
            "User-Agent": "HealthcareEducationResearch/1.0"
        }
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="main")
    )

    if main_content is None:
        raise ValueError("Main content not found")

    for tag in main_content.find_all(
        ["script", "style", "nav", "footer",
         "header", "aside", "button", "form"]
    ):
        tag.decompose()

    paragraphs = main_content.find_all(
        ["h1", "h2", "h3", "p", "li"]
    )

    text = "\n".join(
        paragraph.get_text(" ", strip=True)
        for paragraph in paragraphs
        if paragraph.get_text(strip=True)
    )

    if len(text) < 200:
        raise ValueError("Insufficient document content")

    return {
        "title": source["title"],
        "source": source["source"],
        "url": source["url"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "content": text
    }


def collect_documents():

    KNOWLEDGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(SOURCES_FILE, encoding="utf-8") as file:
        sources = json.load(file)

    successful = 0
    failed = 0

    for index, source in enumerate(sources, start=1):

        try:
            document = fetch_document(source)

            output_file = (
                KNOWLEDGE_DIR / f"document_{index}.json"
            )

            with open(
                output_file, "w", encoding="utf-8"
            ) as file:

                json.dump(
                    document,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            successful += 1

            print(
                f"SUCCESS: {source['title']} "
                f"({len(document['content'])} characters)"
            )

        except Exception as error:

            failed += 1

            print(
                f"FAILED: {source['title']} - {error}"
            )

        time.sleep(2)

    print("\nDocument Collection Summary")
    print("---------------------------")
    print("Total sources:", len(sources))
    print("Successfully collected:", successful)
    print("Failed:", failed)


if __name__ == "__main__":
    collect_documents()