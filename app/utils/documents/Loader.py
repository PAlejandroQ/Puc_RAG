from unstructured.partition.pdf import partition_pdf
# from llama_index.core import Document
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime, timezone
from pathlib import Path
import uuid

from utils.documents.DocumentPartitioner import document_partitioner
from utils.documents.IndexingConfig import IndexingConfig
from config import (
    SEMANTIC_INDEX,
    PDF_CHUNK_SIZE,
    PDF_CHUNK_OVERLAP,
    PDF_MIN_CHUNK_SIZE
)

class Loader:

    def __init__(self, path: Path):
        if not path or not isinstance(path, Path) or not path.exists():
            raise ValueError("Invalid document path")

        self.doc_path: Path = path
        self.documents: list[Document] = []

    def load(self):
        docs = self.load_pdf(self.doc_path)
        # 1. Estructura + tablas
        docs = self.process_tables(docs)
        # 2. Semantic chunking (opcional)
        if SEMANTIC_INDEX:
            docs = document_partitioner.semantic_chunking(docs, IndexingConfig())
        # 3. Control de chunks pequeños
        docs = self.merge_small_chunks(docs, PDF_MIN_CHUNK_SIZE)
        # 4. Control de tamaño máximo
        docs = self.enforce_chunk_size(docs, PDF_CHUNK_SIZE, PDF_CHUNK_OVERLAP)
        # 5. Metadata final
        docs = self.enrich_metadata(docs)
        self.documents = docs
        return docs

    @staticmethod
    def load_pdf(pdf_path: str) -> list[Document]:
        elements = partition_pdf(
            filename=pdf_path,
            infer_table_structure=False,  # clave para tablas
            strategy="fast" # hi_res 
        )

        documents = []
        for el in elements:
            metadata = el.metadata.to_dict() if el.metadata else {}

            # Extract metadata
            doc = Document(
                page_content=el.text,
                metadata={
                    "source": str(pdf_path),
                    "element_type": type(el).__name__,
                    **metadata
                }
            )
            documents.append(doc)

        return documents
    
    @staticmethod
    def process_tables(documents: list[Document]) -> list[Document]:
        processed_docs = []

        for doc in documents:
            if doc.metadata.get("element_type") == "Table":
                table_text = doc.page_content

                # 1. Documento completo de la tabla
                processed_docs.append(Document(
                    page_content=table_text,
                    metadata={**doc.metadata, "table_level": "full"}
                ))

                # 2. Cada fila como documento independiente
                rows = table_text.split("\n")
                for i, row in enumerate(rows):
                    processed_docs.append(Document(
                        page_content=row,
                        metadata={
                            **doc.metadata,
                            "table_level": "row",
                            "row_index": i
                        }
                    ))
            else:
                processed_docs.append(doc)

        return processed_docs
    
    @staticmethod
    def enrich_metadata(docs: list[Document]) -> list[Document]:
        enriched = []

        for i, doc in enumerate(docs):
            base_metadata = doc.metadata or {}

            new_metadata = {
                "chunk_id": i,
                "data_type": "technical_documentation",
                "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
                **base_metadata
            }

            enriched.append(Document(
                page_content=doc.page_content,
                metadata=new_metadata,
                id=str(uuid.uuid4())
            ))

        return enriched
    
    @staticmethod
    def enforce_chunk_size(docs, max_size=PDF_CHUNK_SIZE, overlap=PDF_CHUNK_OVERLAP):
        splitter = document_partitioner.get_structure_text_splitter()

        final_docs = []
        for doc in docs:
            if len(doc.page_content) > max_size:
                split_docs = splitter.split_text(doc.page_content)
                for chunk in split_docs:
                    final_docs.append(Document(
                        page_content=chunk,
                        metadata=doc.metadata
                    ))
            else:
                final_docs.append(doc)

        return final_docs
    
    @staticmethod
    def merge_small_chunks(docs, min_size=PDF_MIN_CHUNK_SIZE):
        merged = []
        buffer = None

        for doc in docs:
            if buffer is None:
                buffer = doc
                continue

            if len(buffer.page_content) < min_size:
                buffer = Document(
                    page_content=buffer.page_content + "\n" + doc.page_content,
                    metadata=buffer.metadata
                )
            else:
                merged.append(buffer)
                buffer = doc

        if buffer:
            merged.append(buffer)

        return merged