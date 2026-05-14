from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class IndexingConfig:
    chunk_size: int = 1200
    chunk_overlap: int = 150
    semantic_chunking: bool = True
    embedding_model: str = "mxbai-embed-large"
    similarity_threshold: float = 0.75
    treat_tables_as_documents: bool = True
    propagate_metadata: bool = True