# API Reference

Complete API reference for the Clinical Trials RAG system.

## Table of Contents

1. [Python API](#python-api)
2. [Command Line Interface](#command-line-interface)
3. [Data Formats](#data-formats)
4. [Qdrant Schema](#qdrant-schema)
5. [External APIs](#external-apis)

---

## Python API

### scripts.update_clinical_trials

#### ClinicalTrialsUpdater

```python
class ClinicalTrialsUpdater:
    """Handles downloading and storing clinical trials data."""
```

##### Constructor

```python
def __init__(self, data_dir: Path)
```

**Parameters:**
- `data_dir` (Path): Directory to store downloaded data and Qdrant database

**Raises:**
- `OSError`: If directory cannot be created

**Example:**
```python
from pathlib import Path
from scripts.update_clinical_trials import ClinicalTrialsUpdater

updater = ClinicalTrialsUpdater(Path("/mnt/d/data/ctgov"))
```

##### fetch_studies

```python
def fetch_studies(
    self,
    query: Optional[str] = None,
    max_studies: Optional[int] = None,
    page_size: int = DEFAULT_PAGE_SIZE
) -> list
```

**Parameters:**
- `query` (Optional[str]): Search query (e.g., "cancer", "diabetes"). `None` fetches all studies.
- `max_studies` (Optional[int]): Maximum number of studies to fetch. `None` fetches all available.
- `page_size` (int): Number of results per API request. Default: 1000, Max: 1000.

**Returns:**
- `list`: List of study dictionaries from ClinicalTrials.gov API

**Raises:**
- `requests.exceptions.RequestException`: On API connection or HTTP errors

**Example:**
```python
studies = updater.fetch_studies(
    query="cancer",
    max_studies=100,
    page_size=1000
)
print(f"Fetched {len(studies)} studies")
```

##### save_studies

```python
def save_studies(self, studies: list, query: Optional[str] = None) -> Path
```

**Parameters:**
- `studies` (list): List of study dictionaries to save
- `query` (Optional[str]): Query string to include in filename

**Returns:**
- `Path`: Path to the saved JSON file

**Side Effects:**
- Creates timestamped JSON file in `data_dir`
- Updates `latest.json` with same content

**Example:**
```python
filepath = updater.save_studies(studies, query="diabetes")
print(f"Saved to: {filepath}")
```

##### update

```python
def update(
    self,
    query: Optional[str] = None,
    max_studies: Optional[int] = None,
    page_size: int = DEFAULT_PAGE_SIZE
) -> Path
```

**Parameters:**
- `query` (Optional[str]): Search query
- `max_studies` (Optional[int]): Maximum number of studies
- `page_size` (int): Results per API request

**Returns:**
- `Path`: Path to saved JSON file

**Side Effects:**
- Fetches studies from API
- Saves to JSON
- Indexes in Qdrant with embeddings

**Example:**
```python
filepath = updater.update(
    query="alzheimer",
    max_studies=500
)
```

---

### app

#### ClinicalTrialsAgent

```python
class ClinicalTrialsAgent:
    """RAG Agent for answering questions about clinical trials."""
```

##### Constructor

```python
def __init__(
    self,
    data_dir: Path,
    model_cache_dir: Optional[Path] = None
)
```

**Parameters:**
- `data_dir` (Path): Directory containing Qdrant database
- `model_cache_dir` (Optional[Path]): Directory to cache models. Default: `/mnt/d/models`

**Raises:**
- `SystemExit`: If Qdrant database not found or collection doesn't exist

**Side Effects:**
- Sets HuggingFace cache environment variables
- Creates model cache directory
- Downloads models on first run (~7GB for Phi-3)

**Example:**
```python
from pathlib import Path
from app import ClinicalTrialsAgent

agent = ClinicalTrialsAgent(
    data_dir=Path("/mnt/d/data/ctgov"),
    model_cache_dir=Path("/mnt/d/models")
)
```

##### search_studies

```python
def search_studies(
    self,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[dict] = None
) -> List
```

**Parameters:**
- `query` (str): Natural language search query
- `top_k` (int): Number of results to return. Default: 5
- `filters` (Optional[dict]): Metadata filters. Keys must match payload fields.

**Returns:**
- `List`: List of Qdrant `ScoredPoint` objects with attributes:
  - `id` (int): Point ID
  - `score` (float): Similarity score (0.0 to 1.0)
  - `payload` (dict): Study metadata and full data

**Filter Format:**
```python
filters = {
    "overall_status": "RECRUITING",
    "study_type": "INTERVENTIONAL"
}
```

**Example:**
```python
results = agent.search_studies(
    query="immunotherapy for lung cancer",
    top_k=10,
    filters={"overall_status": "RECRUITING"}
)

for result in results:
    print(f"{result.payload['nct_id']}: {result.score:.3f}")
```

##### format_context

```python
def format_context(self, search_results: List) -> str
```

**Parameters:**
- `search_results` (List): Results from `search_studies()`

**Returns:**
- `str`: Formatted context string for LLM

**Example:**
```python
results = agent.search_studies("cancer trials", top_k=5)
context = agent.format_context(results)
print(context)
```

##### answer_question

```python
def answer_question(
    self,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[dict] = None
) -> tuple[str, List]
```

**Parameters:**
- `question` (str): User's question in natural language
- `top_k` (int): Number of studies to retrieve. Default: 5
- `filters` (Optional[dict]): Metadata filters

**Returns:**
- `tuple[str, List]`: Tuple of (answer_text, search_results)
  - `answer_text` (str): Generated answer from LLM
  - `search_results` (List): Qdrant search results used

**Example:**
```python
answer, results = agent.answer_question(
    question="What phase 3 cancer trials are recruiting?",
    top_k=5,
    filters={"phases": "PHASE3", "overall_status": "RECRUITING"}
)

print(f"Answer: {answer}")
print(f"Based on {len(results)} studies")
```

##### display_results

```python
def display_results(self, answer: str, search_results: List) -> None
```

**Parameters:**
- `answer` (str): Generated answer text
- `search_results` (List): Search results to display

**Returns:**
- `None`

**Side Effects:**
- Prints formatted output to terminal using Rich library

**Example:**
```python
answer, results = agent.answer_question("What trials are available?")
agent.display_results(answer, results)
```

##### interactive_mode

```python
def interactive_mode(self) -> None
```

**Parameters:**
- None

**Returns:**
- `None`

**Behavior:**
- Enters REPL loop
- Processes questions interactively
- Exits on "quit", "exit", or "q"

**Example:**
```python
agent = ClinicalTrialsAgent(Path("/mnt/d/data/ctgov"))
agent.interactive_mode()
```

##### single_query_mode

```python
def single_query_mode(self, question: str) -> None
```

**Parameters:**
- `question` (str): Question to answer

**Returns:**
- `None`

**Side Effects:**
- Displays results to terminal
- Exits with code 0 (success) or 1 (error)

**Example:**
```python
agent = ClinicalTrialsAgent(Path("/mnt/d/data/ctgov"))
agent.single_query_mode("What trials are recruiting?")
```

---

## Command Line Interface

### update-clinical-trials

Downloads and indexes clinical trial data.

```bash
uv run update-clinical-trials [OPTIONS]
```

**Options:**

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--query`, `-q` | str | None | Search query (e.g., "cancer", "diabetes") |
| `--max-studies`, `-m` | int | None | Maximum number of studies to fetch |
| `--data-dir`, `-d` | str | `/mnt/d/data/ctgov` | Directory to store data |
| `--page-size`, `-p` | int | 1000 | Page size for API requests (max: 1000) |

**Examples:**

```bash
# Download 100 cancer studies
uv run update-clinical-trials --query "cancer" --max-studies 100

# Download all diabetes studies
uv run update-clinical-trials --query "diabetes"

# Custom data directory
uv run update-clinical-trials \
    --query "heart disease" \
    --data-dir "/mnt/e/trials" \
    --max-studies 500
```

**Output:**
```
2025-10-29 16:59:15,022 - INFO - Data directory: /mnt/d/data/ctgov
2025-10-29 16:59:15,022 - INFO - Initializing Qdrant at /mnt/d/data/ctgov/qdrant
2025-10-29 16:59:26,290 - INFO - Creating Qdrant collection: clinical_trials
2025-10-29 16:59:26,410 - INFO - Collection created with vector size: 384
2025-10-29 16:59:26,410 - INFO - Starting data fetch - Query: 'cancer', Max: 100
2025-10-29 16:59:28,170 - INFO - Retrieved 1000 studies (total: 1000)
2025-10-29 16:59:28,170 - INFO - Reached max_studies limit: 100
2025-10-29 16:59:37,841 - INFO - Indexing complete. 100 studies indexed in Qdrant
```

### app

Interactive RAG agent for querying clinical trials.

```bash
uv run app [OPTIONS]
```

**Options:**

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--data-dir`, `-d` | str | `/mnt/d/data/ctgov` | Directory containing Qdrant database |
| `--query`, `-q` | str | None | Single question (enters interactive mode if omitted) |
| `--top-k`, `-k` | int | 5 | Number of studies to retrieve |
| `--model-cache-dir`, `-m` | str | `/mnt/d/models` | Directory to cache models |

**Examples:**

```bash
# Interactive mode
uv run app

# Single question
uv run app --query "What immunotherapy trials are recruiting?"

# Custom settings
uv run app \
    --data-dir "/mnt/e/trials" \
    --model-cache-dir "/mnt/e/models" \
    --top-k 10 \
    --query "Find phase 3 cancer trials"
```

**Output:**
```
Loading Qdrant database from /mnt/d/data/ctgov/qdrant...
✓ Loaded collection with 100 studies
Loading embedding model: all-MiniLM-L6-v2...
✓ Embedding model loaded
Loading local LLM: microsoft/Phi-3-mini-4k-instruct...
✓ Local LLM loaded

Searching for relevant studies...
✓ Found 5 relevant studies
Generating answer with local LLM...

┌─────────────────────────────────────────┐
│              Answer                     │
│                                         │
│  Based on the retrieved studies...      │
│                                         │
└─────────────────────────────────────────┘

Source Studies
┌───────────────┬──────────────────┬────────────┬────────┐
│ NCT ID        │ Title            │ Status     │ Score  │
├───────────────┼──────────────────┼────────────┼────────┤
│ NCT12345678   │ Example Trial... │ RECRUITING │ 0.876  │
└───────────────┴──────────────────┴────────────┴────────┘
```

---

## Data Formats

### Study JSON Format

**File**: `clinical_trials_{query}_{timestamp}.json` or `latest.json`

```json
{
  "metadata": {
    "download_timestamp": "20251029_162624",
    "query": "cancer",
    "total_studies": 100,
    "api_version": "v2"
  },
  "studies": [
    {
      "protocolSection": {
        "identificationModule": {
          "nctId": "NCT12345678",
          "orgStudyIdInfo": { "id": "STUDY-001" },
          "organization": { "fullName": "Example Hospital" },
          "briefTitle": "Short title",
          "officialTitle": "Full official title"
        },
        "statusModule": {
          "statusVerifiedDate": "2024-01",
          "overallStatus": "RECRUITING",
          "startDateStruct": { "date": "2024-01-01" },
          "primaryCompletionDateStruct": { "date": "2025-12-31" },
          "enrollmentInfo": { "count": 500, "type": "ESTIMATED" }
        },
        "descriptionModule": {
          "briefSummary": "Brief summary text...",
          "detailedDescription": "Detailed description text..."
        },
        "conditionsModule": {
          "conditions": ["Cancer", "Lung Cancer"]
        },
        "designModule": {
          "studyType": "INTERVENTIONAL",
          "phases": ["PHASE2", "PHASE3"],
          "designInfo": { "allocation": "RANDOMIZED" }
        },
        "armsInterventionsModule": {
          "interventions": [
            {
              "type": "DRUG",
              "name": "Drug A",
              "description": "Description..."
            }
          ]
        }
      }
    }
  ]
}
```

### Qdrant Point Payload

**Collection**: `clinical_trials`

```python
{
    "nct_id": "NCT12345678",
    "title": "Example Clinical Trial Title",
    "conditions": ["Cancer", "Lung Cancer", "Non-Small Cell Lung Cancer"],
    "overall_status": "RECRUITING",
    "study_type": "INTERVENTIONAL",
    "phases": ["PHASE2", "PHASE3"],
    "enrollment": 500,
    "start_date": "2024-01-01",
    "study_text": "Title: Example... | Summary: Brief... | Conditions: Cancer...",
    "raw_study": {
        # Full protocolSection dictionary from API
    }
}
```

**Vector**: `float[384]` - Embedding from all-MiniLM-L6-v2

---

## Qdrant Schema

### Collection Configuration

```python
from qdrant_client.models import VectorParams, Distance

collection_config = {
    "name": "clinical_trials",
    "vectors_config": VectorParams(
        size=384,              # Embedding dimension
        distance=Distance.COSINE  # Similarity metric
    )
}
```

### Point Structure

```python
from qdrant_client.models import PointStruct

point = PointStruct(
    id=0,                      # Sequential integer ID
    vector=[0.1, 0.2, ...],    # 384-dimensional float array
    payload={                  # Metadata dictionary
        "nct_id": str,
        "title": str,
        "conditions": list[str],
        "overall_status": str,
        "study_type": str,
        "phases": list[str],
        "enrollment": int,
        "start_date": str,
        "study_text": str,
        "raw_study": dict
    }
)
```

### Search Query

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

results = client.search(
    collection_name="clinical_trials",
    query_vector=[0.1, 0.2, ...],  # 384-dim query vector
    query_filter=Filter(
        must=[
            FieldCondition(
                key="overall_status",
                match=MatchValue(value="RECRUITING")
            )
        ]
    ),
    limit=5
)
```

### Available Filter Fields

| Field | Type | Example Values | Description |
|-------|------|----------------|-------------|
| `nct_id` | str | "NCT12345678" | ClinicalTrials.gov identifier |
| `title` | str | "Cancer Study" | Study title |
| `conditions` | list[str] | ["Cancer"] | Medical conditions |
| `overall_status` | str | "RECRUITING" | Study status |
| `study_type` | str | "INTERVENTIONAL" | Study type |
| `phases` | list[str] | ["PHASE2"] | Trial phases |
| `enrollment` | int | 500 | Participant count |
| `start_date` | str | "2024-01-01" | Start date |

**Status Values:**
- `RECRUITING`
- `NOT_YET_RECRUITING`
- `ACTIVE_NOT_RECRUITING`
- `COMPLETED`
- `SUSPENDED`
- `TERMINATED`
- `WITHDRAWN`

**Study Types:**
- `INTERVENTIONAL`
- `OBSERVATIONAL`
- `EXPANDED_ACCESS`

**Phases:**
- `EARLY_PHASE1`
- `PHASE1`
- `PHASE2`
- `PHASE3`
- `PHASE4`
- `NA` (Not Applicable)

---

## External APIs

### ClinicalTrials.gov API v2

**Base URL**: `https://clinicaltrials.gov/api/v2/studies`

**Documentation**: https://clinicaltrials.gov/data-api/api

#### GET /studies

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `query.term` | string | No | Search query (e.g., "cancer") |
| `pageSize` | integer | No | Results per page (max: 1000, default: 10) |
| `pageToken` | string | No | Pagination token from previous response |
| `format` | string | No | Response format ("json" or "csv", default: "json") |

**Response Format:**

```json
{
  "studies": [
    {
      "protocolSection": { /* study data */ }
    }
  ],
  "nextPageToken": "eyJhbGc...",
  "totalCount": 50000
}
```

**Example Request:**

```bash
curl -X GET \
  "https://clinicaltrials.gov/api/v2/studies?query.term=cancer&pageSize=1000&format=json"
```

**Rate Limiting:**
- No official rate limit documented
- Recommended: 1 request per second
- Use `pageSize=1000` for efficiency

**Error Codes:**

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (invalid parameters) |
| 429 | Too Many Requests (rate limited) |
| 500 | Internal Server Error |

---

## Environment Variables

### HuggingFace Cache

Set automatically by `ClinicalTrialsAgent.__init__()`:

```bash
HF_HOME=/mnt/d/models
TRANSFORMERS_CACHE=/mnt/d/models/transformers
HF_DATASETS_CACHE=/mnt/d/models/datasets
```

**Purpose:**
- Cache downloaded models locally
- Avoid re-downloading on every run
- Share cache across projects

**Manual Override:**

```bash
export HF_HOME=/custom/path
uv run app
```

---

## Error Codes

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (see stderr for details) |

### Python Exceptions

| Exception | When Raised | How to Handle |
|-----------|-------------|---------------|
| `requests.exceptions.RequestException` | API call fails | Retry with backoff |
| `OSError` | Directory creation fails | Check permissions |
| `SystemExit(1)` | Required resource missing | Run setup steps |
| `torch.cuda.OutOfMemoryError` | GPU memory exhausted | Use CPU or smaller batch |

---

## Constants

### Configuration Values

```python
# Data ingestion
API_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_DATA_DIR = Path("/mnt/d/data/ctgov")
DEFAULT_PAGE_SIZE = 1000
MAX_PAGE_SIZE = 1000

# RAG agent
DEFAULT_MODEL_CACHE_DIR = Path("/mnt/d/models")
QDRANT_COLLECTION_NAME = "clinical_trials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "microsoft/Phi-3-mini-4k-instruct"
DEFAULT_TOP_K = 5
```

### Model Specifications

| Model | Parameters | Dimensions | Max Tokens | Size |
|-------|------------|------------|------------|------|
| all-MiniLM-L6-v2 | 22.7M | 384 | 256 | ~90MB |
| Phi-3-mini-4k-instruct | 3.8B | 3072 | 4096 | ~7GB |

---

## Type Definitions

### TypeScript-Style Definitions

```typescript
// Study from API
interface Study {
  protocolSection: {
    identificationModule: {
      nctId: string;
      briefTitle: string;
      officialTitle: string;
    };
    statusModule: {
      overallStatus: string;
      startDateStruct: { date: string };
      enrollmentInfo: { count: number };
    };
    descriptionModule: {
      briefSummary: string;
      detailedDescription?: string;
    };
    conditionsModule: {
      conditions: string[];
    };
    designModule: {
      studyType: string;
      phases?: string[];
    };
  };
}

// Qdrant payload
interface StudyPayload {
  nct_id: string;
  title: string;
  conditions: string[];
  overall_status: string;
  study_type: string;
  phases: string[];
  enrollment: number;
  start_date: string;
  study_text: string;
  raw_study: Study;
}

// Search result
interface SearchResult {
  id: number;
  score: number;
  payload: StudyPayload;
}
```

---

## Versioning

### API Versions

| Component | Version | Stability |
|-----------|---------|-----------|
| ClinicalTrials.gov API | v2 | Stable |
| Qdrant Client | 1.7.0+ | Stable |
| Transformers | 4.36+ | Stable |
| Sentence Transformers | 2.2.0+ | Stable |

### Breaking Changes

When upgrading, check:
1. Qdrant collection schema changes
2. Model API changes
3. ClinicalTrials.gov API updates

### Migration Guide

**From v1 to v2** (if applicable):
```bash
# Backup data
cp -r /mnt/d/data/ctgov /mnt/d/data/ctgov.backup

# Re-index with new schema
rm -rf /mnt/d/data/ctgov/qdrant
uv run update-clinical-trials --query "cancer" --max-studies 1000
```
