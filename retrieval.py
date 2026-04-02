"""Retrieval module for RAG pipeline."""

from typing import List, Dict, Any, Optional
import logging
from vector_store import VectorStore
from embeddings import EmbeddingModel

logger = logging.getLogger(__name__)


class Retriever:
    """Handles document retrieval for RAG queries with user isolation support."""
    
    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel, 
                 top_k: int = 5, similarity_threshold: float = 0.1):
        """
        Initialize the retriever.
        
        Args:
            vector_store: ChromaDB vector store instance
            embedding_model: Sentence transformer embedding model
            top_k: Number of top documents to retrieve
            similarity_threshold: Minimum similarity score to consider relevant (lowered)
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.logger = logger
    
    def retrieve_relevant_chunks(self, query: str, user_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Retrieve relevant document chunks for a given query.
        
        Args:
            query: User's question/query
            user_id: Optional user ID for user-specific retrieval
            
        Returns:
            Dictionary with retrieved chunks and metadata
        """
        try:
            if not query or not query.strip():
                raise ValueError("Empty query provided")
            
            # Clean query
            clean_query = query.strip()
            
            # Query the vector store (with user_id for isolation)
            results = self.vector_store.query(
                query_text=clean_query,
                n_results=self.top_k,
                user_id=user_id
            )
            
            # Check if we got any results
            if not results["documents"]:
                self.logger.warning(f"No documents found for query: {clean_query[:50]}...")
                return {
                    "chunks": [],
                    "sources": [],
                    "chunk_data": [],
                    "is_relevant": False,
                    "message": "No relevant documents found"
                }
            
            # Filter by similarity if distances are available
            filtered_chunks = []
            filtered_sources = []
            
            chunk_data = []
            
            for i, (doc, metadata) in enumerate(zip(results["documents"], results["metadatas"])):
                # Include all results for now (ChromaDB handles similarity internally)
                # In a production system, you might want to filter by distance threshold
                if doc.strip():  # Only include non-empty documents
                    source_val = metadata.get("source", "Unknown source") if metadata else "Unknown source"
                    title_val = metadata.get("title", "") if metadata else ""
                    pdf_filename = metadata.get("pdf_filename", "") if metadata else ""
                    
                    # Build a human-readable document name:
                    # Prefer title > pdf_filename > source (URL/filename)
                    if title_val and title_val.strip():
                        document_name = title_val.strip()
                    elif pdf_filename and pdf_filename.strip():
                        document_name = pdf_filename.strip()
                    else:
                        document_name = source_val
                    
                    filtered_chunks.append(doc)
                    filtered_sources.append(source_val)
                    chunk_data.append({
                        "text": doc,
                        "source": source_val,
                        "title": title_val,
                        "document_name": document_name,
                    })
            
            # Check if we have relevant results
            is_relevant = len(filtered_chunks) > 0
            
            if not is_relevant:
                self.logger.warning(f"No relevant chunks found for query: {clean_query[:50]}...")
                return {
                    "chunks": [],
                    "sources": [],
                    "chunk_data": [],
                    "is_relevant": False,
                    "message": "No sufficiently relevant documents found"
                }
            
            self.logger.info(f"Retrieved {len(filtered_chunks)} relevant chunks for query")
            
            return {
                "chunks": filtered_chunks,
                "sources": list(set(filtered_sources)),  # Unique sources
                "chunk_data": chunk_data,
                "is_relevant": True,
                "message": f"Found {len(filtered_chunks)} relevant chunks"
            }
            
        except Exception as e:
            self.logger.error(f"Error retrieving chunks for query: {str(e)}")
            return {
                "chunks": [],
                "sources": [],
                "chunk_data": [],
                "is_relevant": False,
                "message": "Error occurred during retrieval"
            }
    
    def format_context(self, chunk_data: List[Dict[str, str]], conversation_history: str = "") -> str:
        """
        Format retrieved chunks into a context string for the LLM.
        
        Args:
            chunk_data: List of dictionaries with 'text' and 'source'
            conversation_history: Optional formatted conversation history
            
        Returns:
            Formatted context string
        """
        if not chunk_data:
            return conversation_history if conversation_history else ""
        
        # Combine chunks with clear separation
        context_parts = []
        for i, chunk_info in enumerate(chunk_data, 1):
            document_name = chunk_info.get("document_name", chunk_info.get("source", "Unknown source"))
            source = chunk_info.get("source", "Unknown source")
            text = chunk_info.get("text", "").strip()
            header = f"Document: {document_name}"
            if source and source != document_name:
                header += f"\nSource: {source}"
            context_parts.append(f"{header}\n{text}")
        
        document_context = "\n\n".join(context_parts)
        
        # Include conversation history if available
        if conversation_history:
            return f"{conversation_history}\n\n---\n\nRelevant document content:\n{document_context}"
        
        return document_context
