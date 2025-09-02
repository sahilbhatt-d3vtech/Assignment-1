import os
import torch
from sentence_transformers import SentenceTransformer
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from elasticsearch import Elasticsearch, exceptions
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Elasticsearch settings
INDEX_NAME = "products"

# Initialize model and Elasticsearch
device = "cuda" if torch.cuda.is_available() else "cpu"
es = Elasticsearch("http://localhost:9200", api_key=os.getenv("ES_API_KEY", None))
model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder="MiniLMModel").to(device)

# Create FastAPI app
app = FastAPI()

class SearchRequest(BaseModel):
    query: str
    top_n: int = Field(default=10, ge=1, le=100)

class KeywordSearchRequest(SearchRequest):
    fields: List[str] = Field(
        default=["name", "terms", "section"],
        description="Fields to search in"
    )

class BoostedSearchRequest(KeywordSearchRequest):
    price_weight: float = Field(default=0.1, ge=0, le=1)
    category_boost: Dict[str, float] = Field(
        default_factory=dict,
        description="Dictionary of category:boost_value pairs"
    )

class HybridSearchRequest(SearchRequest):
    keyword_fields: List[str] = Field(
        default=["name", "terms", "section", "description"],
        description="Fields for keyword search"
    )
    semantic_boost: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="Weight for semantic search (1.0 means only semantic, 0.0 means only keyword)"
    )

class Product(BaseModel):
    id: int
    name: str
    description: str
    price: float
    currency: str
    terms: str
    section: str
    embedding: List[float]
    _score: Optional[float] = None

class SearchResponse(BaseModel):
    results: List[Product]
    total: int

class ErrorResponse(BaseModel):
    detail: str

def get_embedding(text: str) -> List[float]:
    """Get embedding for a single text using SentenceTransformer."""
    return model.encode(text)

def format_results(response: Dict[str, Any]) -> SearchResponse:
    """Format Elasticsearch response to SearchResponse."""
    hits = response.get("hits", {}).get("hits", [])
    return SearchResponse(
        results=[
            Product(
                **hit["_source"],
                _score=hit.get("_score", 0)
            )
            for hit in hits
        ],
        total=response["hits"]["total"]["value"]
    )

# Health check
@app.get("/")
async def health_check():
    return {"status": "healthy!"}

# 1. Basic keyword search
@app.post("/search/keyword", response_model=SearchResponse, responses={400: {"model": ErrorResponse}})
async def keyword_search(request: KeywordSearchRequest):
    """
    Perform a keyword search across name, terms, and section fields.
    """
    # Build the multi_match query for keyword search
    query = {
        "query": {
            "bool": {
                "should": [
                    {"match": {field: {"query": request.query, "boost": 1.0}}}
                    for field in request.fields
                ],
                "minimum_should_match": 1
            }
        },
        "size": request.top_n
    }
    
    try:
        response = es.search(index=INDEX_NAME, body=query)
        return format_results(response)
    except exceptions.ElasticsearchException as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

# 2. Enhanced keyword search with boosting
@app.post("/search/boosted", response_model=SearchResponse, responses={400: {"model": ErrorResponse}})
async def boosted_search(request: BoostedSearchRequest):
    """
    Enhanced keyword search with numerical and categorical boosting.
    """
    # Base query with keyword matching
    query = {
        "query": {
            "function_score": {
                "query": {
                    "bool": {
                        "should": [
                            {"match": {field: {"query": request.query, "boost": 1.0}}}
                            for field in request.fields
                        ],
                        "minimum_should_match": 1
                    }
                },
                "functions": [
                    # Price-based scoring (lower price gets higher score)
                    {
                        "exp": {
                            "price": {
                                "origin": "0",
                                "scale": 100,
                                "decay": 0.5
                            }
                        },
                        "weight": request.price_weight
                    }
                ],
                "score_mode": "sum",
                "boost_mode": "sum"
            }
        },
        "size": request.top_n
    }
    
    # Add category and section boosting if specified
    if request.category_boost:
        for category, boost in request.category_boost.items():
            # Add boost for terms (e.g., 'jackets')
            query["query"]["function_score"]["functions"].append({
                "filter": {"term": {"terms": category}},
                "weight": boost
            })
            # Add boost for section (MAN/WOMAN)
            if category.upper() in ["MAN", "WOMAN"]:
                query["query"]["function_score"]["functions"].append({
                    "filter": {"term": {"section": category.upper()}},
                    "weight": boost
                })
    
    try:
        response = es.search(index=INDEX_NAME, body=query)
        return format_results(response)
    except exceptions.ElasticsearchException as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

# 3. Hybrid search (keyword + semantic)
@app.post("/search/hybrid", response_model=SearchResponse, responses={400: {"model": ErrorResponse}})
async def hybrid_search(request: HybridSearchRequest):
    """
    Hybrid search combining keyword and semantic search.
    """
    # Get semantic embedding for the query
    query_embedding = get_embedding(request.query)
    k = request.semantic_boost
    
    query = {
        "query": {
            "script_score": {
                "query": {
                    "bool": {
                        "should": [
                            # Keyword matching (1 - k weight)
                            {
                                "multi_match": {
                                    "query": request.query,
                                    "fields": request.keyword_fields,
                                    "boost": 1 - k
                                }
                            }
                        ]
                    }
                },
                "script": {
                    "source": "_score * (1 - params.k) + (cosineSimilarity(params.query_vector, 'embedding') + 1.0) * params.k",
                    "params": {
                        "query_vector": query_embedding,
                        "k": k
                    }
                }
            }
        },
        "size": request.top_n
    }
    
    try:
        response = es.search(index=INDEX_NAME, body=query)
        return format_results(response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)