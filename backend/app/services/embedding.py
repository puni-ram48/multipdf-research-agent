from typing import Optional
from langchain_huggingface import HuggingFaceEmbeddings
from app.core.config import settings
from app.core.logging import logger


class EmbeddingService:
    def __init__(self):
        self._model: Optional[HuggingFaceEmbeddings] = None
        self.active_model_name: str = ""

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Returns cached HuggingFaceEmbeddings instance.
        Tries PRIMARY_EMBED_MODEL (bge-large-en-v1.5) first,
        falling back to FALLBACK_EMBED_MODEL (all-MiniLM-L6-v2) on error.
        """
        if self._model is not None:
            return self._model

        models_to_try = [
            settings.PRIMARY_EMBED_MODEL,
            settings.FALLBACK_EMBED_MODEL,
        ]

        for model_name in models_to_try:
            try:
                logger.info(f"Loading embedding model: {model_name}")
                self._model = HuggingFaceEmbeddings(
                    model_name=model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True, "batch_size": settings.EMBED_BATCH_SIZE},
                )
                self.active_model_name = model_name
                logger.info(f"Loaded embedding model: {model_name}")
                return self._model
            except Exception as e:
                logger.warning(f"Failed to load {model_name}: {e}. Trying fallback...")

        raise RuntimeError("Could not initialize primary or fallback embedding models.")


# Global singleton instance
embedding_service = EmbeddingService()