import os
from typing import List
from uuid import uuid4

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
collection_name = os.getenv("CHROMA_DB_COLLECTION", "tune-hive-docs")
vector_store = Chroma(collection_name=collection_name, embedding_function=embeddings)


def load_pdf_files_as_documents(pdf_file_paths: List[str]) -> List[Document] | None:
    try:
        pdf_documents = []
        for pdf in pdf_file_paths:
            loader = PyPDFLoader(pdf)
            pdf_documents.extend(loader.load())
        return pdf_documents
    except Exception as e:
        print(f"Error loading PDF files: {e}")
        raise e


def add_documents_to_vector_store(
    documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 200
):
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        split_docs = text_splitter.split_documents(documents)
        uuids = [str(uuid4()) for _ in split_docs]
        vector_store.add_documents(split_docs, ids=uuids)

        print(
            f"Successfully added {len(split_docs)} documents to chroma vector store with collection name {collection_name}.'"
        )

    except Exception as e:
        print(f"Error adding documents to vector store: {e}")
        raise e


def main():
    docs_path = os.path.join(os.path.dirname(__file__), "docs")
    pdf_file_paths = [
        docs_path + "/Product_Overview.pdf",
        docs_path + "/TuneHive_FAQ_assignment.pdf",
    ]
    documents = load_pdf_files_as_documents(pdf_file_paths)
    if documents:
        add_documents_to_vector_store(documents)


if __name__ == "__main__":
    main()
