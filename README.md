# Foundry Local RAG Application

A local Retrieval-Augmented Generation application built with Microsoft Foundry Local and Python.

## Overview

This project demonstrates a simple Retrieval-Augmented Generation (RAG) workflow that runs locally on the device.

The application:

- Loads text documents from a local knowledge base
- Generates embeddings for each document
- Converts the user's question into an embedding
- Compares the question with the documents using cosine similarity
- Retrieves the most relevant document
- Sends the retrieved context to a local language model
- Generates an answer based on the retrieved information
- Displays the source document and similarity score
- Uses a similarity threshold to avoid answering unrelated questions

All model inference and embedding generation are performed locally using Microsoft Foundry Local.

## Technologies

- Python
- Microsoft Foundry Local
- Qwen2.5 0.5B
- Qwen3 Embedding 0.6B
- Cosine Similarity

## Project Structure

```text
FoundryLocalRAG/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── knowledge_base/
    ├── foundry_local.txt
    ├── rag.txt
    └── python.txt
```

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

## Running the Application

Run the application with:

```powershell
python main.py
```

The application initializes Microsoft Foundry Local, loads the local chat and embedding models, reads the documents in the knowledge base, and generates document embeddings.

After initialization, the application will prompt for a question:

```text
Enter your question (type 'exit' to quit):
```

For example:

```text
How does RAG work?
```

The application converts the question into an embedding and compares it with the document embeddings using cosine similarity.

The most relevant document is then provided as context to the local language model.

## Example Output

Example question:

```text
Enter your question (type 'exit' to quit): What is Foundry Local?
```

Example result:

```text
Answer:
Foundry Local is a Microsoft technology that allows AI models
to run directly on a local device.

Source: foundry_local.txt
Similarity score: 0.7882
```

If the question is not sufficiently related to the available knowledge base, the application does not generate an unrelated answer.

Example:

```text
Enter your question (type 'exit' to quit): Who is the president of France?

No sufficiently relevant information was found.
Similarity score: 0.2011
```

## Models

The application uses two local models.

### Chat Model

```text
qwen2.5-0.5b
```

This model generates the final response using the context retrieved from the local knowledge base.

### Embedding Model

```text
qwen3-embedding-0.6b
```

This model converts both documents and user questions into numerical vector representations called embeddings.

These embeddings are used to determine which document is most relevant to the user's question.

## Retrieval Process

The retrieval process consists of the following steps:

1. Text documents are loaded from the `knowledge_base` directory.
2. Each document is converted into an embedding.
3. The user's question is converted into an embedding.
4. Cosine similarity is calculated between the question and each document.
5. The document with the highest similarity score is selected.
6. A minimum similarity threshold is used to reject unrelated questions.
7. The selected document is provided to the local language model as context.
8. The generated answer is displayed together with the source document and similarity score.

## RAG Workflow

```text
Local Documents
      |
      v
Embedding Model
      |
      v
Document Embeddings

User Question
      |
      v
Embedding Model
      |
      v
Question Embedding
      |
      v
Cosine Similarity
      |
      v
Most Relevant Document
      |
      v
Similarity Threshold
      |
      v
Local Language Model
      |
      v
Generated Answer
      |
      v
Source + Similarity Score
```

## Knowledge Base

The example knowledge base contains three text documents:

```text
knowledge_base/
├── foundry_local.txt
├── rag.txt
└── python.txt
```

Additional `.txt` documents can be added to the knowledge base directory.

The application automatically reads the available text documents when it starts.

## Local Execution

The application uses Microsoft Foundry Local to execute the required models locally.

This approach allows the RAG workflow to perform model inference and embedding generation on the local device rather than relying on a cloud-hosted language model for these operations.

## Purpose

The purpose of this project is to demonstrate the fundamental components of a Retrieval-Augmented Generation application using Microsoft Foundry Local.

The project combines local document retrieval, embeddings, cosine similarity, context retrieval, and local language model inference in a simple Python application.