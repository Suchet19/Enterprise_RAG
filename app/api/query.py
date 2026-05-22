from typing import Any, Dict

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.llm.generator import generate_answer
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.router import route_query

from app.auth.rbac import (
    get_allowed_access,
    get_current_user,
)

router = APIRouter()


class QueryRequest(BaseModel):
    question: str


@router.post("/query")
def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    allowed_access = get_allowed_access(user["role"])

    routed_department = route_query(request.question)

    results = hybrid_search(
        db,
        request.question,
        allowed_access=allowed_access,
        top_k=5
    )

    if not results:
        return {
            "answer": "No accessible documents found."
        }

    answer = generate_answer(
        request.question,
        results
    )

    citations = []

    for doc in results:
        citations.append({
            "title": doc.title,
            "department": doc.department,
            "access_level": doc.access_level
        })

    return {
        "user": user["username"],
        "role": user["role"],
        "route": routed_department,
        "answer": answer,
        "citations": citations
    }