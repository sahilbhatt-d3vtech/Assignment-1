# Product Search API with Elasticsearch and FastAPI

A high-performance search API that provides multiple search capabilities (keyword, semantic, and hybrid search) for product data using Elasticsearch and FastAPI.

## 🚀 Features

- **Keyword Search**: Traditional text-based search across product fields
- **Boosted Search**: Enhanced search with field boosting and custom weights
- **Hybrid Search**: Combines keyword and semantic search for better results
- **RESTful API**: Built with FastAPI for high performance and automatic documentation
- **Vector Search**: Utilizes Sentence Transformers for semantic search capabilities

## 🛠 Prerequisites

- Docker and Docker Compose
- Python 3.12+
- uv package manager (install via `pip install uv`)

## 🚀 Setup

1. **Clone the repository**
   ```bash
   git clone <your-repository-url>
   cd Assignment-1
   ```

2. **Set up Elasticsearch**
   Run the following command to start Elasticsearch using Docker Compose:
   ```bash
   curl -fsSL https://elastic.co/start-local | sh
   ```
   This will start Elasticsearch and Kibana in the background.

3. **Set up Python environment**
   ```bash
   uv venv
   .venv\Scripts\activate  # On Windows
   # or
   source .venv/bin/activate  # On Unix/macOS
   ```

4. **Install dependencies**
   ```bash
   uv pip install -e .
   ```

5. **Environment Variables**
   Create a `.env` file in the project root with the following variables:
   ```
   ES_API_KEY=your_elasticsearch_api_key
   ```

## 🏃 Running the Application

1. **Start the FastAPI server**
   ```bash
   python main.py
   ```

2. **Access the API documentation**
   Open your browser and go to:
   - Interactive API docs: http://localhost:8000/docs
   - Alternative API docs: http://localhost:8000/redoc

## 🌐 API Endpoints

### 1. Health Check
- `GET /health` - Check if the API is running

### 2. Search Endpoints

#### Keyword Search
- `POST /search/keyword` - Basic keyword search
  ```json
  {
    "query": "cotton cloths",
    "top_n": 5,
    "fields": ["name", "terms", "section"]
  }
  ```

#### Boosted Search
- `POST /search/boosted` - Search with field boosting
  ```json
  {
    "query": "cotton cloths",
    "top_n": 5,
    "fields": ["name", "terms"],
    "price_weight": 0.0,
    "category_boost": {"jackets": 1.0, "t-shirts": 2.0, "MAN": 1.0}
  }
  ```

#### Hybrid Search
- `POST /search/hybrid` - Combined keyword and semantic search
  ```json
  {
    "query": "cool sneakers",  
    "top_n": 5,
    "semantic_boost": 1.0, // 0.0 0.5 1.0
    "keyword_fields": ["name", "description", "terms"]
  }
  ```

## 📂 Project Structure

```
.
├── config/               # Configuration files
│   └── index_mapping.json
├── data/                # Data files
│   ├── processed_data.csv
│   └── raw_data.csv
├── data_ingesion/       # Data processing scripts
│   ├── main.py
│   └── operations.pkl
├── MiniLMModel/         # Saved ML models
├── notebooks/           # Jupyter notebooks for exploration
│   ├── data_preprocess.ipynb
│   └── es_exploration.ipynb
├── .env                # Environment variables
├── main.py             # Main FastAPI application
├── pyproject.toml      # Project dependencies
└── README.md           # This file
```

## 📝 Example Usage

### Using cURL

```bash
# Basic keyword search
curl -X 'POST' \
  'http://localhost:8000/search/keyword' \
  -H 'Content-Type: application/json' \
  -d '{"query": "cotton cloths", "top_n": 5}'

# Hybrid search with semantic boost
curl -X 'POST' \
  'http://localhost:8000/search/hybrid' \
  -H 'Content-Type: application/json' \
  -d '{"query": "cool sneakers", "semantic_boost": 1.0}'
```

### Using Python

```python
import requests

# Keyword search
response = requests.post(
    "http://localhost:8000/search/keyword",
    json={"query": "cotton cloths", "top_n": 5}
)
print(response.json())
```

## 📚 Documentation

For more detailed documentation, visit the interactive API documentation at http://localhost:8000/docs when the server is running.