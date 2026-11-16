"""Startup synchronization service between filesystem manifest and PostgreSQL.

Ensures that existing uploaded PDFs, chunks, and ChromaDB vector statuses
are faithfully and idempotently reflected in the PostgreSQL DocumentModel table.
"""

import json
import logging
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import SessionLocal
from app.models.document import DocumentModel

logger = logging.getLogger(__name__)


def sync_documents_manifest_to_db(db: Optional[Session] = None) -> Dict[str, int]:
    """Idempotently synchronize documents from data/documents.json into PostgreSQL.

    Reconciliation rules:
    - Never overwrite existing PostgreSQL records with incomplete metadata.
    - If a document is in manifest but missing from PostgreSQL:
      Inspect disk and ChromaDB to verify actual chunk count, total pages, and vector presence.
      Insert a new DocumentModel record with verified statuses.
    - If a document already exists in PostgreSQL:
      Reconcile statuses (e.g. upgrade 'pending' to 'completed' if chunks/vectors actually exist),
      preserving custom title and timestamps.
    - If manifest is corrupted or missing:
      Log error/warning safely without raising an unhandled exception or blocking startup.
    - Never delete or recreate ChromaDB collections or vectors.

    Returns:
        Dict[str, int]: Summary counts: {"synced": N, "updated": N, "skipped": N, "errors": N}
    """
    stats = {"synced": 0, "updated": 0, "skipped": 0, "errors": 0}

    metadata_file = settings.METADATA_FILE
    if not metadata_file.exists():
        logger.info("Startup sync: manifest file '%s' does not exist; skipping sync.", metadata_file)
        return stats

    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        logger.error("Startup sync: failed to read metadata manifest at '%s': %s", metadata_file, exc)
        stats["errors"] += 1
        return stats

    documents_dict = manifest.get("documents", {})
    if not isinstance(documents_dict, dict) or not documents_dict:
        logger.info("Startup sync: no documents found in manifest.")
        return stats

    vector_store = None

    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        for doc_id, doc_meta in documents_dict.items():
            try:
                # 1. Check physical PDF
                stored_filename = doc_meta.get("stored_filename", f"{doc_id}.pdf")
                pdf_path = (settings.UPLOAD_DIR / stored_filename).resolve()
                if not pdf_path.exists():
                    logger.warning("Startup sync: PDF file '%s' for doc '%s' missing from disk.", pdf_path, doc_id)

                file_size = pdf_path.stat().st_size if pdf_path.exists() else doc_meta.get("size_bytes", 0)

                # 2. Check chunks JSON to determine actual processing status and chunk/page counts
                chunk_file = (settings.CHUNKS_DIR / f"{doc_id}.json").resolve()
                total_chunks = 0
                total_pages = 0
                processing_status = "pending"

                if chunk_file.exists():
                    try:
                        with open(chunk_file, "r", encoding="utf-8") as cf:
                            chunk_data = json.load(cf)
                        if isinstance(chunk_data, list):
                            chunks_list = chunk_data
                        elif isinstance(chunk_data, dict):
                            chunks_list = chunk_data.get("chunks", [])
                        else:
                            chunks_list = []

                        total_chunks = len(chunks_list)
                        if chunks_list:
                            total_pages = max(
                                (
                                    c.get("page_number", c.get("metadata", {}).get("page_number", 1))
                                    for c in chunks_list
                                ),
                                default=1,
                            )
                        processing_status = "completed" if total_chunks > 0 else "pending"
                    except Exception as chunk_exc:
                        logger.warning("Startup sync: error reading chunk file '%s': %s", chunk_file, chunk_exc)

                # 3. Check ChromaDB to determine actual indexing status
                indexing_status = "pending"
                if processing_status == "completed":
                    if vector_store is None:
                        try:
                            from app.rag.vectorstore import get_vector_store_service
                            vector_store = get_vector_store_service()
                        except Exception as vs_exc:
                            logger.warning("Startup sync: could not initialize vector store service: %s", vs_exc)

                    if vector_store is not None:
                        try:
                            col = vector_store._get_collection()
                            existing_vecs = col.get(
                                where={"document_id": doc_id},
                                limit=1,
                            )
                            if existing_vecs and existing_vecs.get("ids"):
                                indexing_status = "completed"
                        except Exception as cv_exc:
                            logger.warning("Startup sync: error querying ChromaDB for doc '%s': %s", doc_id, cv_exc)

                # 4. Check PostgreSQL
                existing_doc = db.get(DocumentModel, doc_id)
                if existing_doc is None:
                    # Insert new record
                    new_doc = DocumentModel(
                        id=doc_id,
                        title=doc_meta.get("filename", stored_filename),
                        filename=doc_meta.get("filename", stored_filename),
                        stored_filename=stored_filename,
                        file_path=str(pdf_path),
                        file_size=file_size,
                        content_type=doc_meta.get("content_type", "application/pdf"),
                        sha256_hash=doc_meta.get("sha256_hash"),
                        processing_status=processing_status,
                        indexing_status=indexing_status,
                        total_pages=total_pages,
                        total_chunks=total_chunks,
                    )
                    db.add(new_doc)
                    stats["synced"] += 1
                    logger.info("Startup sync: created DocumentModel for doc '%s' (%s).", doc_id, doc_meta.get("filename"))
                else:
                    # Update existing record only if state has progressed
                    changed = False
                    if not existing_doc.sha256_hash and doc_meta.get("sha256_hash"):
                        existing_doc.sha256_hash = doc_meta["sha256_hash"]
                        changed = True
                    if existing_doc.processing_status != "completed" and processing_status == "completed":
                        existing_doc.processing_status = "completed"
                        existing_doc.total_chunks = total_chunks
                        existing_doc.total_pages = total_pages
                        changed = True
                    if existing_doc.indexing_status != "completed" and indexing_status == "completed":
                        existing_doc.indexing_status = "completed"
                        changed = True

                    if changed:
                        stats["updated"] += 1
                        logger.info("Startup sync: reconciled DocumentModel for doc '%s'.", doc_id)
                    else:
                        stats["skipped"] += 1

            except Exception as item_exc:
                logger.error("Startup sync: failed processing document '%s': %s", doc_id, item_exc)
                stats["errors"] += 1

        db.commit()
    except Exception as commit_exc:
        db.rollback()
        logger.error("Startup sync: database commit failed: %s", commit_exc)
        stats["errors"] += 1
    finally:
        if own_session:
            db.close()

    logger.info("Startup sync completed: %s", stats)
    return stats

