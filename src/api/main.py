
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generation.rag_pipeline import ask_question


# Create FastAPI application
app = FastAPI(
    title="Industrial RAG Assistant API",
    description="API for querying industrial technical documentation.",
    version="1.0.0"
)


# Define the request structure
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Technical question about industrial documentation."
    )


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Industrial RAG Assistant API is running!",
        "status": "success"
    }


# Health-check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Question-answering endpoint
@app.post("/ask")
def ask(request: QuestionRequest):

    try:
        # Execute the existing RAG pipeline
        result = ask_question(
            question=request.question,
            top_k=5
        )

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(error)}"
        )
