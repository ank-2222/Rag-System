from google import genai
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from app.config.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Custom ChromaDB embedding function using Gemini embedding model."""

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = GEMINI_EMBEDDING_MODEL,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ):
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._task_type = task_type

    def __call__(self, input: Documents) -> Embeddings:
        BATCH_SIZE = 100
        all_embeddings: Embeddings = []

        for i in range(0, len(input), BATCH_SIZE):
            batch = input[i : i + BATCH_SIZE]
            result = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config={"task_type": self._task_type},
            )
            all_embeddings.extend([e.values for e in result.embeddings])

        return all_embeddings
