"""Build and store embeddings for knowledge base entries using TF-IDF."""
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.loader import KBEntry


class EmbeddingStore:
    """Manages embeddings for the knowledge base using TF-IDF (no ML models needed)."""
    
    def __init__(self):
        """
        Initialize the embedding store with TF-IDF vectorizer.
        No model loading required - much simpler and faster!
        """
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),  # Use unigrams and bigrams
            stop_words='english',
            lowercase=True,
            min_df=1,
            max_df=0.95
        )
        self.embeddings: np.ndarray = None
        self.entries: List[KBEntry] = []
    
    def build_embeddings(self, entries: List[KBEntry]) -> None:
        """
        Build TF-IDF embeddings for all entries.
        
        Args:
            entries: List of KBEntry objects to embed
        """
        self.entries = entries
        texts = [entry.to_text_for_embedding() for entry in entries]
        
        # Fit and transform texts to TF-IDF vectors
        self.embeddings = self.vectorizer.fit_transform(texts).toarray()
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a query string using the fitted TF-IDF vectorizer.
        
        Args:
            query: Query string to embed
            
        Returns:
            Numpy array containing the query embedding
        """
        query_vector = self.vectorizer.transform([query]).toarray()
        return query_vector[0]
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of the embeddings."""
        if self.embeddings is None or len(self.embeddings) == 0:
            return 0
        return self.embeddings.shape[1]
    
    def get_entry_count(self) -> int:
        """Get the number of entries in the store."""
        return len(self.entries)
