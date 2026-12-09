from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from pathlib import Path
import os
from openai import OpenAI
from dotenv import load_dotenv
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

from wine_rag.config import Settings
from wine_rag.embeddings import Embedder
from wine_rag.filters import WineFilters
from wine_rag.rag import RagAnswer, answer_question
from wine_rag.retrieval import WineRetriever

# Load .env file from the repository root (for local development)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI(
    title="Wine RAG API", 
    description="Secure Wine recommendation system using RAG with SSL/HTTPS",
    docs_url="/docs" if os.getenv("ENVIRONMENT") != "production" else None,
    redoc_url="/redoc" if os.getenv("ENVIRONMENT") != "production" else None
)

# 🔒 SECURITY MIDDLEWARE IMPLEMENTATION
# Trusted host validation
app.add_middleware(
    TrustedHostMiddleware, 
    allowed_hosts=[
        "rg1.bravesand-0daa5720.eastus.azurecontainerapps.io", 
        "localhost", 
        "127.0.0.1",
        "*.azurecontainerapps.io"
    ]
)

# CORS with secure configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://rg1.bravesand-0daa5720.eastus.azurecontainerapps.io",
        "https://localhost:8000" if os.getenv("ENVIRONMENT") != "production" else ""
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

# 🛡️ SECURITY HEADERS MIDDLEWARE
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Add comprehensive security headers for HTTPS/SSL security"""
    response = await call_next(request)
    
    # SSL/HTTPS Security Headers
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains; preload"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    
    # Custom security info header
    response.headers["X-Security-Features"] = "HTTPS-Enforced-By-Azure,HSTS-Enabled,SSL-Termination"
    
    return response

# 🔐 API KEY AUTHENTICATION - FIXED VERSION
async def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    """Verify API key for secure access to protected endpoints"""
    expected_api_key = os.getenv("API_KEY")
    
    # Force API key requirement in production
    if not expected_api_key:
        if os.getenv("ENVIRONMENT") == "production":
            raise HTTPException(
                status_code=500,
                detail="Server misconfiguration: API key not configured"
            )
        else:
            # Development mode - skip API key check
            return True
    
    if not x_api_key or x_api_key != expected_api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Include X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"}
        )
    return True

# Request/Response models
# `message` alone is still a valid request; the other fields are optional.
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    filters: Optional[WineFilters] = None
    retrieval_mode: Optional[Literal["lexical", "vector", "hybrid"]] = None

class Source(BaseModel):
    id: str
    name: str
    grape: str
    region: str
    variety: str
    rating: Optional[float]
    score: Optional[float]

class RetrievalInfo(BaseModel):
    mode: str
    filter: Optional[str]
    result_count: int

class ChatResponse(BaseModel):
    response: str
    sources: List[Source] = []
    cited_source_ids: List[str] = []
    retrieval: Optional[RetrievalInfo] = None

# Initialize clients
def initialize_clients(settings: Settings):
    try:
        if not all([settings.openai_api_key, settings.search_api_key]):
            raise ValueError("Missing required environment variables")

        # Azure OpenAI v1 endpoint, used for both chat and embeddings
        client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)

        # Initialize Azure AI Search client
        search_client = SearchClient(
            endpoint=settings.search_endpoint,
            index_name=settings.search_index_name,
            credential=AzureKeyCredential(settings.search_api_key)
        )

        embedder = None
        if settings.embedding_deployment:
            embedder = Embedder(client, settings.embedding_deployment, settings.embedding_dimensions)
        retriever = WineRetriever(search_client, embedder, top_k=settings.top_k, vector_k=settings.vector_k)

        return client, search_client, retriever
    except Exception as e:
        print(f"Error initializing clients: {e}")
        raise

# Initialize clients at startup
settings = Settings.from_env()
try:
    openai_client, search_client, retriever = initialize_clients(settings)
    print("✅ Clients initialized successfully!")
except Exception as e:
    print(f"❌ Failed to initialize clients: {e}")
    openai_client, search_client, retriever = None, None, None

def ai_RAG_chat(user_message: str, filters: Optional[WineFilters] = None,
                retrieval_mode: Optional[str] = None) -> RagAnswer:
    """Retrieve wines (lexical, vector or hybrid) and answer from them."""
    if not openai_client or not retriever:
        raise HTTPException(status_code=500, detail="Clients not properly initialized")

    mode = retrieval_mode or settings.retrieval_mode
    if mode in ("vector", "hybrid") and retriever.embedder is None:
        raise HTTPException(
            status_code=400,
            detail=f"Retrieval mode '{mode}' requires EMBEDDING_DEPLOYMENT to be configured."
        )

    try:
        return answer_question(openai_client, settings.chat_deployment, retriever, user_message, mode, filters)
    except HttpResponseError as e:
        print(f"Azure AI Search error in RAG chat: {e.status_code}")
        if e.status_code == 400:
            raise HTTPException(
                status_code=400,
                detail="Azure AI Search rejected the query. Grape/region filters and vector or hybrid "
                       "retrieval need the hybrid index (see README)."
            )
        raise HTTPException(status_code=500, detail="RAG processing failed: search request error")
    except Exception as e:
        print(f"Error in RAG chat: {type(e).__name__}")
        raise HTTPException(status_code=500, detail=f"RAG processing failed: {str(e)}")

def to_chat_response(answer: RagAnswer) -> ChatResponse:
    return ChatResponse(
        response=answer.response,
        sources=[
            Source(id=h.id, name=h.name, grape=h.grape, region=h.region,
                   variety=h.variety, rating=h.rating, score=h.score)
            for h in answer.sources
        ],
        cited_source_ids=answer.cited_ids,
        retrieval=RetrievalInfo(
            mode=answer.retrieval.mode,
            filter=answer.retrieval.filter,
            result_count=len(answer.retrieval.hits)
        )
    )

async def run_rag(request: ChatRequest) -> ChatResponse:
    try:
        answer = await run_in_threadpool(ai_RAG_chat, request.message, request.filters, request.retrieval_mode)
        return to_chat_response(answer)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 🌐 PUBLIC ROUTES (No authentication required)
@app.get("/")
async def root():
    return {
        "message": "🔒 Secure Wine RAG API is running with HTTPS/SSL!", 
        "status": "healthy",
        "security": {
            "https_enforced": "Azure Container Apps handles HTTPS redirect",
            "ssl_termination": "Azure Container Apps",
            "security_headers": "enabled",
            "api_authentication": "enabled" if os.getenv("API_KEY") else "disabled"
        }
    }

@app.get("/health")
async def health_check():
    """Public health check endpoint"""
    return {
        "status": "healthy",
        "security_status": "🔒 HTTPS/SSL Enabled by Azure Container Apps",
        "ssl_info": {
            "https_enforced": "Azure Container Apps handles HTTPS redirect automatically",
            "hsts_enabled": True,
            "ssl_termination": "Azure Container Apps manages SSL certificates",
            "security_headers": "Custom security headers implemented"
        },
        "openai_client": "initialized" if openai_client else "failed",
        "search_client": "initialized" if search_client else "failed",
        "retrieval": {
            "default_mode": settings.retrieval_mode,
            "index": settings.search_index_name,
            "embedding_deployment": settings.embedding_deployment or "not set",
            "embedding_dimensions": settings.embedding_dimensions,
            "top_k": settings.top_k
        },
        "environment": {
            "OPENAI_API_KEY": "set" if os.getenv("OPENAI_API_KEY") else "missing",
            "SEARCH_SERVICE_NAME": os.getenv("SEARCH_SERVICE_NAME", "not set"),
            "SEARCH_API_KEY": "set" if os.getenv("SEARCH_API_KEY") else "missing",
            "SEARCH_INDEX_NAME": os.getenv("SEARCH_INDEX_NAME", "not set"),
            "API_KEY_CONFIGURED": "yes" if os.getenv("API_KEY") else "no"
        }
    }

@app.get("/security-test")
async def security_test():
    """Test endpoint to verify security configuration"""
    return {
        "api_key_in_env": "yes" if os.getenv("API_KEY") else "no",
        "api_key_value": os.getenv("API_KEY", "NOT_SET")[:10] + "..." if os.getenv("API_KEY") else "NOT_SET",
        "environment": os.getenv("ENVIRONMENT", "NOT_SET"),
        "all_env_vars": {
            key: "***" if "key" in key.lower() or "secret" in key.lower() else value 
            for key, value in os.environ.items() 
            if key.startswith(("API_", "OPENAI_", "SEARCH_", "ENVIRONMENT"))
        }
    }

# 🔐 PROTECTED ROUTES (Require API key authentication)
@app.post("/ask", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
async def ask_question(request: ChatRequest):
    """Secure endpoint requiring API key authentication"""
    return await run_rag(request)

@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
async def chat(request: ChatRequest):
    """Alternative secure chat endpoint"""
    return await ask_question(request)

# 🔧 DEVELOPMENT/TESTING ROUTE (Public for easy testing)
@app.post("/ask-public", response_model=ChatResponse)
async def ask_question_public(request: ChatRequest):
    """Public endpoint for testing (no API key required)"""
    return await run_rag(request)

if __name__ == "__main__":
    import uvicorn
    # For local development
    uvicorn.run(app, host="0.0.0.0", port=8000)