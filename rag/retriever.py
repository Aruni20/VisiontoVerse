"""Retrieve relevant verses using TF-IDF similarity."""
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from rag.loader import KBEntry
from rag.embeddings import EmbeddingStore


def retrieve_verses(
    query: str,
    embedding_store: EmbeddingStore,
    top_k: int = 5
) -> List[Tuple[KBEntry, float]]:
    """
    Retrieve top-k most relevant verses for a query using TF-IDF cosine similarity.
    
    Args:
        query: User query string
        embedding_store: EmbeddingStore instance with built embeddings
        top_k: Number of top results to return
        
    Returns:
        List of tuples (KBEntry, similarity_score) sorted by similarity (descending)
    """
    if embedding_store.embeddings is None or len(embedding_store.entries) == 0:
        return []
    
    # Embed the query
    query_embedding = embedding_store.embed_query(query)
    
    # Reshape for cosine similarity calculation
    query_embedding = query_embedding.reshape(1, -1)
    
    # Calculate cosine similarity
    similarities = cosine_similarity(query_embedding, embedding_store.embeddings)[0]
    
    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Return entries with their similarity scores
    results = [
        (embedding_store.entries[i], float(similarities[i]))
        for i in top_indices
    ]
    
    return results

