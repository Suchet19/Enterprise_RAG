from fastapi import FastAPI
from app.database import engine, Base
from app.models import Document

Base.metadata.create_all(bind=engine)

app= FastAPI(
    title="Enterprise RAG API",
    version="1.0.0",
)

@app.get("/")
def health():
    return {"status": "running", "service": "Enterprise RAG API"}