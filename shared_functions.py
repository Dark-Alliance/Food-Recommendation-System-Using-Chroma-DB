"""Shared retrieval layer for the food recommendation demos.

Chroma runs in memory. Each script rebuilds the collection from FoodDataSet.json,
so nothing is written to disk and there is no database to configure.

The embedding model is all-MiniLM-L6-v2 (sentence-transformers). The first run
downloads it from Hugging Face and needs a network connection. Later runs use
the local cache.

To keep vectors on disk instead, replace the client below with:
    client = chromadb.PersistentClient(path="chroma_db")
and add chroma_db/ to .gitignore. Do not commit that folder.
"""

import sys
from pathlib import Path
import json
from typing import List, Dict, Optional

import chromadb
from chromadb.utils import embedding_functions

# Windows consoles often default to cp1252, which crashes on the emoji prints
# used by the demo scripts. The Skills Network IDE was UTF-8 already.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

# Folder that contains this file and FoodDataSet.json, independent of the
# directory you launch Python from.
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "FoodDataSet.json"

# In-memory client. The collection disappears when the process exits.
# Requires chromadb 1.0 or newer (the collection `configuration` argument).
client = chromadb.Client()

def resolve_data_path(file_path: Optional[str] = None) -> str:
    """Return a readable path to the food JSON.

    `./FoodDataSet.json` only works when the shell's current folder is the
    project folder. If that relative path is missing, this falls back to the
    copy that sits next to this module.
    """
    if not file_path:
        return str(DEFAULT_DATA_PATH)

    candidate = Path(file_path)
    if candidate.is_file():
        return str(candidate)

    beside_script = PROJECT_DIR / candidate.name
    if beside_script.is_file():
        return str(beside_script)

    return str(candidate)

def load_food_data(file_path: Optional[str] = None) -> List[Dict]:
    """Load food data from JSON file"""
    file_path = resolve_data_path(file_path)
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            food_data = json.load(file)

        # Ensure each item has required fields and normalize the structure
        for i, item in enumerate(food_data):
            # Normalize food_id to string
            if 'food_id' not in item:
                item['food_id'] = str(i + 1)
            else:
                item['food_id'] = str(item['food_id'])

            # Ensure required fields exist
            if 'food_ingredients' not in item:
                item['food_ingredients'] = []
            if 'food_description' not in item:
                item['food_description'] = ''
            if 'cuisine_type' not in item:
                item['cuisine_type'] = 'Unknown'
            if 'food_calories_per_serving' not in item:
                item['food_calories_per_serving'] = 0

            # Extract taste features from nested food_features if available
            if 'food_features' in item and isinstance(item['food_features'], dict):
                taste_features = []
                for key, value in item['food_features'].items():
                    if value:
                        taste_features.append(str(value))
                item['taste_profile'] = ', '.join(taste_features)
            else:
                item['taste_profile'] = ''

        print(f"Successfully loaded {len(food_data)} food items from {file_path}")
        return food_data

    except Exception as e:
        print(f"Error loading food data: {e}")
        return []

def create_similarity_search_collection(collection_name: str, collection_metadata: dict = None):
    """Create ChromaDB collection with sentence transformer embeddings"""
    try:
        # Try to delete existing collection to start fresh
        client.delete_collection(collection_name)
    except:
        pass

    # Local embedding model. First call downloads all-MiniLM-L6-v2 from
    # Hugging Face (about 90 MB) into the sentence-transformers cache.
    # Install with: pip install sentence-transformers
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # Create new collection
    return client.create_collection(
        name=collection_name,
        metadata=collection_metadata,
        configuration={
	        "hnsw": {"space": "cosine"},
	        "embedding_function": sentence_transformer_ef
	    }
    )

def populate_similarity_collection(collection, food_items: List[Dict]):
    """Populate collection with food data and generate embeddings"""
    documents = []
    metadatas = []
    ids = []

    # Create unique IDs to avoid duplicates
    used_ids = set()

    for i, food in enumerate(food_items):
        # Create comprehensive text for embedding using rich JSON structure
        text = f"Name: {food['food_name']}. "
        text += f"Description: {food.get('food_description', '')}. "
        text += f"Ingredients: {', '.join(food.get('food_ingredients', []))}. "
        text += f"Cuisine: {food.get('cuisine_type', 'Unknown')}. "
        text += f"Cooking method: {food.get('cooking_method', '')}. "

        # Add taste profile from food_features
        taste_profile = food.get('taste_profile', '')
        if taste_profile:
            text += f"Taste and features: {taste_profile}. "

        # Add health benefits if available
        health_benefits = food.get('food_health_benefits', '')
        if health_benefits:
            text += f"Health benefits: {health_benefits}. "

        # Add nutritional information
        if 'food_nutritional_factors' in food:
            nutrition = food['food_nutritional_factors']
            if isinstance(nutrition, dict):
                nutrition_text = ', '.join([f"{k}: {v}" for k, v in nutrition.items()])
                text += f"Nutrition: {nutrition_text}."

        # Generate unique ID to avoid duplicates
        base_id = str(food.get('food_id', i))
        unique_id = base_id
        counter = 1
        while unique_id in used_ids:
            unique_id = f"{base_id}_{counter}"
            counter += 1
        used_ids.add(unique_id)

        documents.append(text)
        ids.append(unique_id)
        metadatas.append({
            "name": food["food_name"],
            "cuisine_type": food.get("cuisine_type", "Unknown"),
            "ingredients": ", ".join(food.get("food_ingredients", [])),
            "calories": food.get("food_calories_per_serving", 0),
            "description": food.get("food_description", ""),
            "cooking_method": food.get("cooking_method", ""),
            "health_benefits": food.get("food_health_benefits", ""),
            "taste_profile": food.get("taste_profile", "")
        })

    # Add all data to collection
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Added {len(food_items)} food items to collection")

def _format_search_hit(result_id: str, metadata: Dict, distance: float) -> Dict:
    """Turn one Chroma hit into the dict the demo scripts and RAG prompt expect.

    Ingredients, cooking method, health benefits, and taste are stored on the
    collection. They have to come back here or the RAG prompt cannot cite them.
    """
    return {
        'food_id': result_id,
        'food_name': metadata.get('name', ''),
        'food_description': metadata.get('description', ''),
        'cuisine_type': metadata.get('cuisine_type', 'Unknown'),
        'food_calories_per_serving': metadata.get('calories', 0),
        'food_ingredients': metadata.get('ingredients', ''),
        'cooking_method': metadata.get('cooking_method', ''),
        'food_health_benefits': metadata.get('health_benefits', ''),
        'taste_profile': metadata.get('taste_profile', ''),
        'similarity_score': 1 - distance,
        'distance': distance,
    }

def perform_similarity_search(collection, query: str, n_results: int = 5) -> List[Dict]:
    """Perform similarity search and return formatted results"""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )

        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return []

        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append(
                _format_search_hit(
                    results['ids'][0][i],
                    results['metadatas'][0][i],
                    results['distances'][0][i],
                )
            )

        return formatted_results

    except Exception as e:
        print(f"Error in similarity search: {e}")
        return []

def perform_filtered_similarity_search(collection, query: str, cuisine_filter: str = None, 
                                     max_calories: int = None, n_results: int = 5) -> List[Dict]:
    """Perform filtered similarity search with metadata constraints"""
    where_clause = None

    # Build filters list
    filters = []
    if cuisine_filter:
        filters.append({"cuisine_type": cuisine_filter})

    if max_calories:
        filters.append({"calories": {"$lte": max_calories}})

    # Construct where clause based on number of filters
    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}

    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause
        )

        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return []

        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append(
                _format_search_hit(
                    results['ids'][0][i],
                    results['metadatas'][0][i],
                    results['distances'][0][i],
                )
            )

        return formatted_results
    except Exception as e:
        print(f"Error in filtered search: {e}")
        return []

