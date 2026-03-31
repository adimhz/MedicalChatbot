import os
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings

load_dotenv()

DOCS_DIR = "docs"
VECTORSTORE_DIR = "vectorstore"

def load_documents():
    documents = []

    for filename in os.listdir(DOCS_DIR):
        path = os.path.join(DOCS_DIR, filename)

        if filename.lower().endswith(".txt") or "." not in filename:
            loader = TextLoader(path, encoding="utf-8")
            documents.extend(loader.load())

        elif filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(path)
            documents.extend(loader.load())

    return documents

def main():
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise ValueError("MISTRAL_API_KEY is missing in .env")

    docs = load_documents()
    if not docs:
        raise ValueError("No documents found in docs/")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )
    splits = splitter.split_documents(docs)

    embeddings = MistralAIEmbeddings(
        model="mistral-embed",
        mistral_api_key=api_key
    )

    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local(VECTORSTORE_DIR)

    print(f"Indexed {len(splits)} chunks into {VECTORSTORE_DIR}/")

if __name__ == "__main__":
    main()