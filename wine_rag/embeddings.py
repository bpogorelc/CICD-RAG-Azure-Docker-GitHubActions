"""One embedder for both documents and queries, so they always share the same
deployment and dimensions."""

from typing import List, Sequence

from openai import OpenAI

from .retry import call_with_retries


class Embedder:
    def __init__(self, client: OpenAI, deployment: str, dimensions: int):
        if not deployment:
            raise ValueError("EMBEDDING_DEPLOYMENT is required for vector and hybrid retrieval")
        self.client = client
        self.deployment = deployment
        self.dimensions = dimensions

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        response = call_with_retries(
            lambda: self.client.embeddings.create(
                model=self.deployment, input=list(texts), dimensions=self.dimensions
            ),
            description=f"embedding batch of {len(texts)}",
        )
        # The API returns one item per input with an explicit index.
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        if len(vectors) != len(texts):
            raise RuntimeError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise RuntimeError(
                    f"embedding has {len(vector)} dimensions but EMBEDDING_DIMENSIONS is {self.dimensions}"
                )
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]
