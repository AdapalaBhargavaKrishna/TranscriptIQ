import os
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = 'vector_db'
COLLECTION_NAME = 'transcript'
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

def get_embeddings():
    return HuggingFaceBgeEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {'device' : 'cpu'}
    ) 

def build_vector_store(transcript : str, chunk_size : int = 500, chunk_overlap : int = 50) -> Chroma:
    print('Building vector store')

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap
    )

    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content = chunk , metadata = {'chunk_index' : i})
        for i , chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    existing = Chroma(
        collection_name = COLLECTION_NAME,
        embedding_function = embeddings,
        persist_directory = CHROMA_DIR
    )
    existing.delete_collection()

    vector_store = Chroma.from_documents(
        documents = docs,
        embedding = embeddings,
        collection_name = COLLECTION_NAME,
        persist_directory = CHROMA_DIR
    )

    return vector_store

def load_vector_store() -> Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name = COLLECTION_NAME,
        embedding_function = embeddings,
        persist_directory = CHROMA_DIR
    )

    return vector_store

def get_retriever(vector_store : Chroma , k : int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {'k' : k}
    )