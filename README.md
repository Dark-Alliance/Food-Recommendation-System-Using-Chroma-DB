# Food Recommendation System Using ChromaDB & RAG

A local Retrieval-Augmented Generation (RAG) and semantic search project built over a curated dataset of 185 dishes (`FoodDataSet.json`). Originally created in the Coursera Skills Network IDE for the **IBM RAG and Agentic AI** course, this repository has been adapted so every retrieval script runs locally out of the box, with optional IBM Granite generation via `ibm-watsonx-ai`.

## What This Project Demonstrates

- **Vector Indexing & Semantic Search:** Embeds dish names, descriptions, ingredients, cuisine types, cooking methods, taste profiles, health benefits, and nutritional factors into an in-memory **ChromaDB** collection (`cosine` HNSW space) using `all-MiniLM-L6-v2` (`sentence-transformers`).
- **Metadata Filtering:** Combines vector similarity with structured `where` filters for `cuisine_type` and maximum `calories` per serving.
- **Retrieval-Augmented Generation (RAG):** Retrieves the top matching dishes from ChromaDB, formats structured context (`prepare_context_for_llm`), and generates conversational recommendations and side-by-side query comparisons with **IBM Granite** (`ibm/granite-4-h-small`)—falling back cleanly to a retrieved-dish summary when watsonx.ai credentials are not set.
- **System Comparison:** Benchmarks interactive similarity search, metadata-filtered search, and a RAG-style recommendation flow on the same query.

## How Retrieval and Generation Fit Together

1. **Data Loading & Normalization (`shared_functions.py`):**
   - `load_food_data()` resolves `FoodDataSet.json` relative to the project directory (`PROJECT_DIR`), normalizes `food_id` values (with deduplication in `populate_similarity_collection()`), and flattens `food_features` into `taste_profile`.
2. **Local Vector Retrieval (`shared_functions.py`):**
   - `create_similarity_search_collection()` creates an in-memory `chromadb.Client()` collection configured with `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` and cosine distance.
   - `perform_similarity_search()` and `perform_filtered_similarity_search()` return ranked hits with `similarity_score`, `cuisine_type`, `food_calories_per_serving`, `food_ingredients`, `cooking_method`, `food_health_benefits`, and `taste_profile`.
3. **Context Assembly & Generation (`enhanced_rag_chatbot.py`):**
   - `connect_llm()` checks `WATSONX_APIKEY` and `WATSONX_PROJECT_ID` from environment variables.
   - When configured and `ibm-watsonx-ai` is installed, `generate_llm_rag_response()` sends the top 3 retrieved dishes to `ModelInference` (`ibm/granite-4-h-small`).
   - When credentials or the package are absent (or if an API call fails), `generate_fallback_response()` produces a concise recommendation directly from the retrieved Chroma hits so the chatbot remains runnable locally without cloud credentials.

## Project Files

| File | Purpose |
| --- | --- |
| `shared_functions.py` | Shared data loader, in-memory ChromaDB setup, embedding pipeline, and similarity/filtered search helpers |
| `interactive_search.py` | Interactive CLI for basic natural-language similarity search with search history and related suggestions |
| `advanced_search.py` | Menu-driven CLI supporting basic search, cuisine filter, calorie filter, combined filters, and preset demos |
| `enhanced_rag_chatbot.py` | RAG chatbot with `compare` mode, optional IBM Granite (`watsonx.ai`) generation, and local fallback replies |
| `system_comparison.py` | Runs all three approaches on `"chocolate dessert"` and compares results and response times (Section 3 uses a local template reply; live Granite lives in `enhanced_rag_chatbot.py`) |
| `FoodDataSet.json` | Dataset of 185 dishes with ingredients, calories, cuisine, cooking method, taste features, health benefits, and nutrition |
| `requirements.txt` | Core Python dependencies (`chromadb>=1.0.0`, `sentence-transformers`) and commented optional `ibm-watsonx-ai` |
| `.env.example` | Template of environment variables for enabling IBM watsonx.ai |
| `.gitignore` | Excludes virtual environments, `__pycache__/`, `.env`, local Chroma persistence folders, and IDE files |

## Local Setup

### Prerequisites

- **Python 3.10+** (verified syntax on Python 3.11)
- **Internet access on first run:** Chroma downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) from Hugging Face into your local `sentence-transformers` cache. Subsequent runs use the cached model.

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs `chromadb>=1.0.0` and `sentence-transformers`, which are enough to run all four demo scripts locally.

### 3. (Optional) Enable IBM Granite Generation via watsonx.ai

In the original Coursera Skills Network lab, `enhanced_rag_chatbot.py` initialized `ModelInference` at import time using `project_id="skills-network"` and `verify=False` without an API key. That lab-only configuration is commented out because `"skills-network"` only works inside the Skills Network proxy.

To enable live IBM Granite responses locally:

1. Install the watsonx.ai SDK:
   ```bash
   pip install ibm-watsonx-ai
   ```
2. In IBM Cloud, create an API key and a watsonx.ai project, and copy your project ID from the project settings.
3. Set the environment variables in the same terminal session before running `enhanced_rag_chatbot.py` (see `.env.example` for reference):

**Windows (PowerShell):**

```powershell
$env:WATSONX_APIKEY = "your-ibm-cloud-api-key"
$env:WATSONX_PROJECT_ID = "your-watsonx-project-id"
# Optional overrides:
# $env:WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
# $env:WATSONX_MODEL_ID = "ibm/granite-4-h-small"
```

**macOS / Linux:**

```bash
export WATSONX_APIKEY="your-ibm-cloud-api-key"
export WATSONX_PROJECT_ID="your-watsonx-project-id"
# Optional overrides:
# export WATSONX_URL="https://us-south.ml.cloud.ibm.com"
# export WATSONX_MODEL_ID="ibm/granite-4-h-small"
```

> **Note:** `enhanced_rag_chatbot.py` reads these values directly from `os.environ` (it does not load a `.env` file automatically). Never commit real API keys to git.

## How to Run Each Script

All scripts resolve `FoodDataSet.json` relative to `shared_functions.py`, so they can be launched from any directory, and each rebuilds its in-memory Chroma collection on startup.

### 1. Interactive Similarity Search

```bash
python interactive_search.py
```

Type natural-language food queries (e.g., `chocolate dessert`, `Italian food`, `low calorie`), or use `history`, `help`, and `quit`.

### 2. Advanced Filtered Search

```bash
python advanced_search.py
```

Provides a numbered menu (`1`–`7`) for:
1. Basic similarity search
2. Cuisine-filtered search (e.g., Italian, Thai, Mexican, Indian, Japanese)
3. Calorie-filtered search (maximum calories per serving)
4. Combined cuisine + calorie filters
5. Preset demonstration queries
6. Help / 7. Exit

### 3. Enhanced RAG Food Chatbot

```bash
python enhanced_rag_chatbot.py
```

Runs in **IBM Granite mode** when `WATSONX_APIKEY` and `WATSONX_PROJECT_ID` are set and valid, or **local retrieval mode** otherwise. Supports natural-language queries plus `compare` (side-by-side comparison of two food queries), `help`, and `quit`.

### 4. System Comparison Benchmark

```bash
python system_comparison.py
```

Runs the test query `"chocolate dessert"` across interactive similarity search, advanced basic + cuisine-filtered search (`Indian`), and a template RAG-style reply, printing match scores and execution times for each.

## Notes on Local Execution

- **Windows UTF-8 Output:** `shared_functions.py` reconfigures `sys.stdout` and `sys.stderr` to UTF-8 so emoji output in the CLI scripts renders cleanly on Windows consoles.
- **In-Memory Vector Store:** Chroma runs via `chromadb.Client()` in memory so no database setup is required. To persist vectors to disk instead, switch to `chromadb.PersistentClient(path="chroma_db")` in `shared_functions.py` (`chroma_db/` is already ignored in `.gitignore`).
