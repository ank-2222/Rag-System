import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from fastapi import Depends
import chromadb.utils.embedding_functions as embedding_functions

from app.config.config import CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE

_client: ClientAPI | None = None
_collection: Collection | None = None


google_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    model_name="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
)

def get_chroma_client() -> ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.CloudClient(
            api_key=CHROMA_API_KEY,
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE,
        )
    return _client


def get_collection(
    client: ClientAPI = Depends(get_chroma_client),
) -> Collection:
    global _collection
    if _collection is None:
        _collection = client.get_or_create_collection(
            name="policies",
            embedding_function=google_ef,
        )
    return _collection
