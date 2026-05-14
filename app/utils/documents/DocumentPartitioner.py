from langchain_text_splitters import RecursiveCharacterTextSplitter
# from llama_index.core.node_parser import SemanticSplitterNodeParser
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document
import logging

from utils.documents.IndexingConfig import IndexingConfig
from services.embeddings_service import embeddings_service
from config import (
    PDF_CHUNK_SIZE,
    PDF_CHUNK_OVERLAP,
    PDF_CHUNK_SEPARATORS,
    PDF_BREAKPOINT_P_THRESHOLD,
    PDF_BUFFER_SIZE
)

logger = logging.getLogger(__name__)

class DocumentPartitioner:

    def __init__(self):
        self._structure_text_splitter = None
        self._semantic_text_splitter = None

    def get_structure_text_splitter(self):
        """Crear o retornar el splitter de texto sintáctico con configuración específica"""
        if self._structure_text_splitter is None:
            self._structure_text_splitter  = RecursiveCharacterTextSplitter(
                chunk_size=PDF_CHUNK_SIZE,
                chunk_overlap=PDF_CHUNK_OVERLAP,
                separators=PDF_CHUNK_SEPARATORS
            )
            logger.info(f"Separador de texto estructurado semántico o sintáctico instanciado correctamente")
        return self._structure_text_splitter

    def get_semantic_text_splitter(self):
        """Crear o retornar el splitter de texto semantico con configuración específica"""
        if self._semantic_text_splitter is None:
            embed_model = embeddings_service.get_semantic_chunking_model()
            self._semantic_text_splitter = SemanticChunker(
                # buffer_size=PDF_BUFFER_SIZE,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=PDF_BREAKPOINT_P_THRESHOLD,
                embeddings=embed_model
            )
            logger.info(f"Separador de texto semántico instanciado correctamente")
        return self._semantic_text_splitter
    
    def basic_chunking(self, documents: list[Document], config: IndexingConfig):
        splitter = self.get_structure_text_splitter()
        return splitter.split_documents(documents)
    
    def semantic_chunking(self, documents: list[Document], config: IndexingConfig):
        splitter = self.get_semantic_text_splitter()
        nodes = splitter.split_documents(documents)
        return nodes
    
# Instancia global del servicio
document_partitioner = DocumentPartitioner()