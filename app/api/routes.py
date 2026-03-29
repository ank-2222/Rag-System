from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from app.db.chroma_connection import get_collection
from app.services.ingest_file import ingest_pdf_to_chroma
from app.schemas.models import QueryRequest
from app.services.query_service import query_rag_stream

router = APIRouter()


def _validate_pdf(file: UploadFile):
    if file.content_type not in ["application/pdf", "application/octet-stream"]:
        raise HTTPException(status_code=415, detail="Only PDF files are supported")


@router.post("/ingest")
async def ingest_pdf(
    file: UploadFile = File(...),
    collection=Depends(get_collection),
):
    """Extract PDF → chunk by headers → flatten tables → embed with Gemini → store in Chroma."""
    _validate_pdf(file)
    try:
        raw = await file.read()
        result = ingest_pdf_to_chroma(collection, file.filename or "document.pdf", raw)
        return {
            "status": "indexed",
            "collection": "policies",
            "file": file.filename or "document.pdf",
            "details": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query")
async def query(
    request: QueryRequest,
    collection=Depends(get_collection),
):
    """RAG query endpoint — streams answer tokens via SSE."""
    return StreamingResponse(
        query_rag_stream(request.question, request.session_id, collection),
        media_type="text/event-stream",
    )
