import os
import json
import pickle
import pandas as pd
from elasticsearch import Elasticsearch, exceptions
import torch
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm
from dotenv import load_dotenv
load_dotenv(override=True)


# Elasticsearch settings
INDEX_NAME = "products"


# Initialization
device = "cuda" if torch.cuda.is_available() else "cpu"
es = Elasticsearch("http://localhost:9200", api_key=os.getenv("ES_API_KEY", None))
model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder="MiniLMModel").to(device)


def get_embedding(text):
    """
    Get embedding for a single text using SentenceTransformer.
    """
    return model.encode(text)


def create_index():
    """
    Create index with specified mapping. If index exists, it will be deleted first.
    """
    # Load mapping from config file
    with open("config/index_mapping.json") as f:
        mapping = json.load(f)
    try:
        # Delete index if it exists
        if es.indices.exists(index=INDEX_NAME):
            es.indices.delete(index=INDEX_NAME)
            print(f"Deleted existing index '{INDEX_NAME}'")
        
        # Create new index
        es.indices.create(index=INDEX_NAME, body=mapping)
        print(f"Created new index '{INDEX_NAME}' with mapping.")
        
    except exceptions.ConnectionError:
        print("Failed to connect to Elasticsearch. Ensure it is running.")
        raise


def index_data():
    """
    Read product data and index into Elasticsearch with embeddings.
    """
    if not es.ping():
        print("Elasticsearch is not available. Exiting.")
        return

    # Create index
    create_index()

    if os.path.exists("data_ingesion/operations.pkl"):
        with open("data_ingesion/operations.pkl", "rb") as f:
            operations = pickle.load(f)
            response = es.bulk(operations=operations, refresh=True)
            if response.body["errors"]:
                with open("data_ingesion/error.json", "w") as f:
                    json.dump(response.body, f)
                print("Error occurred. Check error.json for details.")
            else:
                print("Data indexing completed.")
            return
    
    df = pd.read_csv("data/processed_data.csv")

    total_docs = len(df)
    operations = []
    
    # Process documents one by one
    for _, row in tqdm(df.iterrows(), total=total_docs, desc="Indexing documents"):
        try:
            # Prepare text for embedding
            text = f"{row['name']} | {row['description']}"
            
            # Get embedding for this document
            embedding = get_embedding(text)
            
            # Prepare document
            document = {
                "id": row["index"],
                "name": row["name"],
                "description": row["description"],
                "price": float(row["price"]),
                "currency": row["currency"],
                "terms": row["terms"],
                "section": row["section"],
                "embedding": embedding
            }
            operations.append({"index": {"_index": INDEX_NAME}})
            operations.append(document)
            
                
        except Exception as e:
            print(f"Error processing document {row['index']}: {str(e)}")

    if operations:
        print("Storing operations with pickle")
        with open("data_ingesion/operations.pkl", "wb") as f:
            pickle.dump(operations, f)
        
        response = es.bulk(operations=operations, refresh=True)
        if response.body["errors"]:
            with open("data_ingesion/error.json", "w") as f:
                json.dump(response.body, f)
            print("Error occurred. Check error.json for details.")
        else:
            print("Data indexing completed.")


if __name__ == "__main__":
    index_data()