import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path
import os
import logging

# Suppress ChromaDB telemetry warnings
class TelemetryFilter(logging.Filter):
    def filter(self, record):
        return 'Failed to send telemetry event' not in record.getMessage()

for name in ['chromadb', 'chromadb.telemetry', 'chromadb.telemetry.product', 'chromadb.telemetry.product.posthog']:
    logging.getLogger(name).addFilter(TelemetryFilter())

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories (chroma dir pattern)
    chroma_dirs = [p for p in current_dir.glob("**/chroma_*") if p.is_dir()]
    
    for chroma_path in chroma_dirs:
        try:
            # Initialize database client
            client = chromadb.PersistentClient(
                path=str(chroma_path),
                settings=Settings(anonymized_telemetry=False, chroma_telemetry_impl="")
            )
            
            # Get collections
            collections = client.list_collections()
            
            for coll in collections:
                key = f"{chroma_path.name}:{coll.name}"
                doc_count = getattr(coll, 'count', lambda: 'unknown')()
                backends[key] = {
                    'path': str(chroma_path),
                    'collection': coll.name,
                    'display_name': f"{coll.name} ({doc_count} docs)",
                    'doc_count': doc_count
                }
                
        except Exception as e:
            # Fallback for errors
            key = f"{chroma_path.name}:error"
            backends[key] = {
                'path': str(chroma_path),
                'collection': 'unavailable',
                'display_name': f"{chroma_path.name} [Error: {str(e)[:30]}...]",
                'doc_count': 0
            }
    
    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(
            anonymized_telemetry=False,
            chroma_telemetry_impl=""
        )
    )
    collection = client.get_or_create_collection(name=collection_name)
    return collection

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    from openai import OpenAI
    
    # Use API key from environment variable
    import os
    api_key = os.getenv('OPENAI_API_KEY', '').strip()
    if not api_key:
        return None
    # Generate embedding for query
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=query,
        model="text-embedding-3-small"
    )
    query_embedding = response.data[0].embedding
    
    where_filter = None
    
    # Apply mission filter
    if mission_filter and mission_filter.lower() != "all":
        where_filter = {"mission": mission_filter}
    
    # Execute query with embedding
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter
    )
    
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    context_parts = ["CONTEXT FROM NASA DOCUMENTS:"]
    
    for i, (doc, meta) in enumerate(zip(documents, metadatas), 1):
        mission = meta.get('mission', 'Unknown').replace('_', ' ').title()
        source = meta.get('source', 'Unknown')
        category = meta.get('category', 'General').replace('_', ' ').title()
        
        header = f"[{i}] {mission} - {source} ({category})"
        context_parts.append(header)
        
        # Truncate long docs
        short_doc = doc[:1000] + "..." if len(doc) > 1000 else doc
        context_parts.append(short_doc)
        context_parts.append("")  # Spacer
    
    return "\n".join(context_parts)
