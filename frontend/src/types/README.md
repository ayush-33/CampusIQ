# CampusIQ Frontend Types

This directory contains TypeScript type definitions aligned with the backend FastAPI Pydantic schemas:

- `document.ts`: Types for document metadata, lists, uploads, processing, and indexing summaries.
- `retrieval.ts`: Types for semantic vector search requests and result items with cosine similarity scores.
- `answer.ts`: Types for grounded question answering (`AskRequest`, `AskResponse`, and verified `CitationItem`).
- `api.ts`: Common API response shapes, validation errors, and health check models.

All types strictly mirror backend data models without invented flags or fabricated states.
