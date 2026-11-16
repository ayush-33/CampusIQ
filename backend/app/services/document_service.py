"""Document management service.

Handles secure PDF storage, streaming size validation, PDF header signature verification,
atomic metadata persistence, listing, and safe deletion.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
import uuid

from fastapi import UploadFile

from app.core.config import settings
from app.schemas.document import DocumentMetadata


class DocumentError(Exception):
    """Base exception for document service operations."""
    pass


class InvalidFileError(DocumentError):
    """Raised when an uploaded file fails validation (not a PDF, invalid header, or empty)."""
    pass


class FileTooLargeError(DocumentError):
    """Raised when an uploaded file exceeds the configured maximum size limit."""
    pass


class DocumentNotFoundError(DocumentError):
    """Raised when a requested document ID does not exist in the manifest."""
    pass


class MetadataCorruptedError(DocumentError):
    """Raised when the metadata manifest file contains invalid JSON or unexpected schema."""
    pass


class DocumentService:
    """Manages document uploads, disk storage, and metadata persistence."""

    def __init__(
        self,
        upload_dir: Optional[Path] = None,
        metadata_file: Optional[Path] = None,
        max_size_bytes: Optional[int] = None,
        chunks_dir: Optional[Path] = None,
        vector_store_service: Optional[Any] = None,
    ) -> None:
        self.upload_dir = (upload_dir or settings.UPLOAD_DIR).resolve()
        self.metadata_file = (metadata_file or settings.METADATA_FILE).resolve()
        self.max_size_bytes = (
            max_size_bytes if max_size_bytes is not None else settings.MAX_UPLOAD_SIZE_BYTES
        )
        self.chunks_dir = (chunks_dir or settings.CHUNKS_DIR).resolve()
        self._vector_store_service = vector_store_service

        # Ensure storage, metadata, and chunk directories exist
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    @property
    def vector_store_service(self):
        """Lazily resolves the VectorStoreService instance."""
        if self._vector_store_service is None:
            from app.rag.vectorstore import get_vector_store_service

            self._vector_store_service = get_vector_store_service()
        return self._vector_store_service

    def _read_manifest(self) -> Dict[str, Any]:
        """Reads the persistent metadata manifest.

        Returns:
            dict: The manifest dictionary containing a 'documents' key.

        Raises:
            MetadataCorruptedError: If the manifest file exists but contains invalid JSON
                or unexpected structure.
        """
        if not self.metadata_file.exists():
            return {"documents": {}}

        try:
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MetadataCorruptedError(
                f"Metadata manifest at '{self.metadata_file}' is corrupted or contains invalid JSON."
            ) from exc

        if not isinstance(data, dict) or "documents" not in data or not isinstance(data["documents"], dict):
            raise MetadataCorruptedError(
                f"Metadata manifest at '{self.metadata_file}' has an invalid structure."
            )

        return data

    def _write_manifest_atomic(self, manifest: Dict[str, Any]) -> None:
        """Writes the metadata manifest atomically using a temporary file and atomic replace.

        This guarantees that an interrupted write cannot corrupt the existing manifest.
        """
        target_dir = self.metadata_file.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        # Create temporary file in the same directory to allow atomic os.replace across filesystem boundaries
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_dir,
            delete=False,
            encoding="utf-8",
            suffix=".tmp",
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(manifest, tmp, indent=2, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())

        # Atomically replace destination file
        os.replace(tmp_path, self.metadata_file)

    async def save_document(self, file: UploadFile) -> DocumentMetadata:
        """Validates and stores an uploaded PDF file, recording its metadata.

        Args:
            file: FastAPI UploadFile stream from multipart form-data.

        Returns:
            DocumentMetadata: Public metadata of the saved document.

        Raises:
            InvalidFileError: If file lacks a .pdf extension, is empty, or lacks %PDF- header.
            FileTooLargeError: If file exceeds self.max_size_bytes while streaming.
        """
        raw_filename = file.filename or ""
        clean_filename = Path(raw_filename).name.strip()

        # 1. Filename validation: must have .pdf extension (case-insensitive)
        if not clean_filename or not clean_filename.lower().endswith(".pdf"):
            raise InvalidFileError("Only PDF documents with a valid .pdf extension are allowed.")

        # 2. Generate unique document ID and safe storage path
        document_id = uuid.uuid4().hex
        stored_filename = f"{document_id}.pdf"
        destination_path = self.upload_dir / stored_filename

        total_bytes = 0
        chunk_size = 64 * 1024  # 64 KiB chunks for streaming I/O
        is_first_chunk = True
        hasher = hashlib.sha256()

        try:
            with open(destination_path, "wb") as out_file:
                while True:
                    chunk = await file.read(chunk_size)
                    if not chunk:
                        break

                    # Validate PDF signature on the very first chunk
                    if is_first_chunk:
                        is_first_chunk = False
                        if not chunk.startswith(b"%PDF-"):
                            raise InvalidFileError(
                                "File content is not a valid PDF document (missing '%PDF-' signature)."
                            )

                    total_bytes += len(chunk)
                    if total_bytes > self.max_size_bytes:
                        raise FileTooLargeError(
                            f"File size exceeds maximum allowed limit of {self.max_size_bytes} bytes "
                            f"({self.max_size_bytes // (1024 * 1024)} MiB)."
                        )

                    hasher.update(chunk)
                    out_file.write(chunk)

            # Reject empty files
            if total_bytes == 0:
                raise InvalidFileError("Uploaded PDF file is empty (0 bytes).")

            sha256_hash = hasher.hexdigest()

            # 3. Create metadata record
            uploaded_at = datetime.now(timezone.utc).isoformat()
            content_type = file.content_type or "application/pdf"

            record = {
                "id": document_id,
                "filename": clean_filename,
                "stored_filename": stored_filename,
                "content_type": content_type,
                "size_bytes": total_bytes,
                "uploaded_at": uploaded_at,
                "sha256_hash": sha256_hash,
            }

            # 4. Atomic metadata update
            manifest = self._read_manifest()
            manifest["documents"][document_id] = record
            self._write_manifest_atomic(manifest)

            return DocumentMetadata(
                id=document_id,
                filename=clean_filename,
                content_type=content_type,
                size_bytes=total_bytes,
                uploaded_at=uploaded_at,
                sha256_hash=sha256_hash,
            )

        except Exception:
            # Clean up partial/newly created file on any validation, sizing, or persistence failure
            if destination_path.exists():
                try:
                    destination_path.unlink()
                except OSError:
                    pass
            raise

    def list_documents(self) -> List[DocumentMetadata]:
        """Lists all uploaded documents from the persistent metadata manifest.

        Returns:
            List[DocumentMetadata]: Document metadata records sorted by upload time (newest first).
        """
        manifest = self._read_manifest()
        documents_dict = manifest.get("documents", {})

        results: List[DocumentMetadata] = []
        for doc in documents_dict.values():
            results.append(
                DocumentMetadata(
                    id=doc["id"],
                    filename=doc["filename"],
                    content_type=doc["content_type"],
                    size_bytes=doc["size_bytes"],
                    uploaded_at=doc["uploaded_at"],
                    sha256_hash=doc.get("sha256_hash"),
                )
            )

        # Sort newest first
        results.sort(key=lambda d: d.uploaded_at, reverse=True)
        return results

    def get_document(self, document_id: str) -> Optional[DocumentMetadata]:
        """Retrieves public metadata for a single document.

        Args:
            document_id: The unique document identifier.

        Returns:
            DocumentMetadata if found, None otherwise.
        """
        manifest = self._read_manifest()
        doc = manifest.get("documents", {}).get(document_id)
        if not doc:
            return None
        return DocumentMetadata(
            id=doc["id"],
            filename=doc["filename"],
            content_type=doc["content_type"],
            size_bytes=doc["size_bytes"],
            uploaded_at=doc["uploaded_at"],
            sha256_hash=doc.get("sha256_hash"),
        )

    def get_document_by_sha256(self, sha256_hash: str) -> Optional[DocumentMetadata]:
        """Retrieves public metadata for a document by its SHA-256 content hash.

        Args:
            sha256_hash: 64-character hexadecimal SHA-256 hash.

        Returns:
            DocumentMetadata if found, None otherwise.
        """
        manifest = self._read_manifest()
        for doc in manifest.get("documents", {}).values():
            if doc.get("sha256_hash") == sha256_hash:
                return DocumentMetadata(
                    id=doc["id"],
                    filename=doc["filename"],
                    content_type=doc["content_type"],
                    size_bytes=doc["size_bytes"],
                    uploaded_at=doc["uploaded_at"],
                    sha256_hash=doc.get("sha256_hash"),
                )
        return None

    def get_document_record(self, document_id: str) -> Dict[str, Any]:
        """Retrieves the raw internal metadata record for a document.

        Args:
            document_id: The unique document identifier.

        Returns:
            Dict[str, Any]: Internal dictionary containing stored_filename, original filename, etc.

        Raises:
            DocumentNotFoundError: If the document ID does not exist in the manifest.
        """
        manifest = self._read_manifest()
        record = manifest.get("documents", {}).get(document_id)
        if not record:
            raise DocumentNotFoundError(f"Document with ID '{document_id}' not found.")
        return record

    def get_document_path(self, document_id: str) -> Path:
        """Resolves and validates the trusted absolute disk path of a stored PDF.

        Args:
            document_id: The unique document identifier.

        Returns:
            Path: Absolute filesystem path to the verified stored PDF file.

        Raises:
            DocumentNotFoundError: If the document is not found or the physical file is missing.
            DocumentError: If path traversal is detected.
        """
        record = self.get_document_record(document_id)
        stored_filename = record.get("stored_filename", f"{document_id}.pdf")
        target_path = (self.upload_dir / stored_filename).resolve()

        if target_path.parent != self.upload_dir:
            raise DocumentError("Security violation: path traversal detected in stored filename.")

        if not target_path.exists():
            raise DocumentNotFoundError(
                f"Stored PDF file for document '{document_id}' is missing from disk."
            )

        return target_path

    def delete_document(self, document_id: str) -> bool:
        """Deletes a document's stored file and removes its metadata record.

        Args:
            document_id: The unique document identifier to delete.

        Returns:
            bool: True if deletion succeeded.

        Raises:
            DocumentNotFoundError: If document_id is not in the manifest.
        """
        manifest = self._read_manifest()
        docs = manifest.get("documents", {})

        if document_id not in docs:
            raise DocumentNotFoundError(f"Document with ID '{document_id}' not found.")

        record = docs[document_id]
        stored_filename = record.get("stored_filename", f"{document_id}.pdf")
        target_path = (self.upload_dir / stored_filename).resolve()

        # Prevent path traversal: target PDF must reside strictly within upload_dir
        if target_path.parent != self.upload_dir:
            raise DocumentError("Security violation: path traversal detected in stored filename.")

        # Resolve associated chunk file and enforce directory confinement
        chunk_filename = f"{document_id}.json"
        target_chunk_path = (self.chunks_dir / chunk_filename).resolve()
        if target_chunk_path.parent != self.chunks_dir:
            raise DocumentError("Security violation: path traversal detected in chunk path.")

        # 1. Remove associated vectors from ChromaDB vector store
        try:
            self.vector_store_service.delete_document_vectors(document_id)
        except Exception as exc:
            raise DocumentError(
                f"Vector store error: failed to delete vectors for document '{document_id}'."
            ) from exc

        # 2. Remove physical PDF file if it exists
        if target_path.exists():
            try:
                target_path.unlink()
            except OSError as exc:
                raise DocumentError(
                    f"Filesystem error: failed to delete stored document file: {exc}"
                ) from exc

        # 3. Remove associated chunk file if it exists (safe for unprocessed documents)
        if target_chunk_path.exists():
            try:
                target_chunk_path.unlink()
            except OSError as exc:
                raise DocumentError(
                    f"Filesystem error: failed to delete document chunk file: {exc}"
                ) from exc

        # 4. Atomically remove metadata record after vector and file deletions succeed
        del docs[document_id]
        self._write_manifest_atomic(manifest)
        return True


# Global default service instance for FastAPI dependency injection
default_document_service = DocumentService()


def get_document_service() -> DocumentService:
    """FastAPI dependency provider for DocumentService."""
    return default_document_service
