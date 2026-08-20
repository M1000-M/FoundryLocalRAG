import os
import math

from foundry_local_sdk import Configuration, FoundryLocalManager


KNOWLEDGE_BASE_PATH = "knowledge_base"
SIMILARITY_THRESHOLD = 0.45


def load_documents(folder_path):
    documents = []

    for filename in os.listdir(folder_path):
        if not filename.endswith(".txt"):
            continue

        file_path = os.path.join(folder_path, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read().strip()

        if text:
            documents.append({
                "filename": filename,
                "text": text
            })

    return documents


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(value * value for value in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(value * value for value in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def create_embeddings(documents, embedding_client):
    for document in documents:
        result = embedding_client.generate_embedding(
            document["text"]
        )

        document["embedding"] = result.data[0].embedding


def find_best_document(question, documents, embedding_client):
    result = embedding_client.generate_embedding(question)
    question_embedding = result.data[0].embedding

    best_document = None
    best_score = -1.0

    for document in documents:
        score = cosine_similarity(
            question_embedding,
            document["embedding"]
        )

        if score > best_score:
            best_score = score
            best_document = document

    return best_document, best_score


def generate_answer(question, document, chat_client):
    prompt = f"""
Use only the information in the context below to answer the question.

If the context does not contain enough information to answer,
state that the information is not available in the knowledge base.

Context:
{document["text"]}

Question:
{question}
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions using only the provided context. "
                "Do not invent information that is not present in the context."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    response = chat_client.complete_chat(messages)

    return response.choices[0].message.content


def main():
    config = Configuration(app_name="FoundryLocalRAG")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance

    print("Starting Foundry Local...")

    chat_model = manager.catalog.get_model("qwen2.5-0.5b")
    chat_model.download()
    chat_model.load()

    embedding_model = manager.catalog.get_model(
        "qwen3-embedding-0.6b"
    )
    embedding_model.download()
    embedding_model.load()

    chat_client = chat_model.get_chat_client()
    embedding_client = embedding_model.get_embedding_client()

    documents = load_documents(KNOWLEDGE_BASE_PATH)

    if not documents:
        print("No documents were found in the knowledge base.")
        return

    print(f"{len(documents)} documents loaded.")

    print("Creating document embeddings...")
    create_embeddings(documents, embedding_client)

    print("Ready.")

    try:
        while True:
            print("\n" + "=" * 60)

            question = input(
                "Enter your question (type 'exit' to quit): "
            ).strip()

            if question.lower() == "exit":
                break

            if not question:
                continue

            document, score = find_best_document(
                question,
                documents,
                embedding_client
            )

            if document is None or score < SIMILARITY_THRESHOLD:
                print("\nNo sufficiently relevant information was found.")
                print(f"Similarity score: {score:.4f}")
                continue

            answer = generate_answer(
                question,
                document,
                chat_client
            )

            print("\nAnswer:")
            print("-" * 60)
            print(answer)

            print("\nSource:", document["filename"])
            print(f"Similarity score: {score:.4f}")

    finally:
        embedding_model.unload()
        chat_model.unload()

        print("\nModels unloaded. Application closed.")


if __name__ == "__main__":
    main()