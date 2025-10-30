# Component Documentation

## Overview

This document provides detailed documentation for each component in the Clinical Trials RAG system. Each section includes purpose, implementation details, dependencies, and usage examples.

## Table of Contents

1. [Data Ingestion Components](#data-ingestion-components)
2. [RAG Agent Components](#rag-agent-components)
3. [Configuration](#configuration)
4. [Utilities](#utilities)

---

## Data Ingestion Components

### ClinicalTrialsUpdater

**File**: `scripts/update_clinical_trials.py`

**Purpose**: Downloads clinical trial data from ClinicalTrials.gov API v2, processes it, and indexes it in Qdrant vector database.

#### Class Definition

```python
class ClinicalTrialsUpdater:
    def __init__(self, data_dir: Path)
    def fetch_studies(self, query: Optional[str], max_studies: Optional[int], page_size: int) -> list
    def save_studies(self, studies: list, query: Optional[str]) -> Path
    def update(self, query: Optional[str], max_studies: Optional[int], page_size: int) -> Path
    def _initialize_collection(self) -> None
    def _prepare_study_text(self, study: dict) -> str
    def _index_studies(self, studies: list) -> None
```

#### Initialization

```python
def __init__(self, data_dir: Path):
    """
    Initialize the updater.

    Args:
        data_dir: Directory to store downloaded data and Qdrant database

    Side Effects:
        - Creates data directory if it doesn't exist
        - Initializes Qdrant client (local storage)
        - Loads sentence-transformers embedding model
        - Creates Qdrant collection if it doesn't exist
    """
```

**Dependencies**:
- `qdrant_client.QdrantClient`: Vector database client
- `sentence_transformers.SentenceTransformer`: Embedding model
- `requests`: HTTP client for API calls

**State**:
- `self.data_dir`: Path to data storage
- `self.qdrant_client`: Qdrant database connection
- `self.embedding_model`: Loaded sentence transformer model

#### Methods

##### fetch_studies()

```python
def fetch_studies(
    self,
    query: Optional[str] = None,
    max_studies: Optional[int] = None,
    page_size: int = DEFAULT_PAGE_SIZE
) -> list:
    """
    Fetch studies from ClinicalTrials.gov API.

    Args:
        query: Search query (e.g., "cancer", "diabetes")
               None = fetch all studies
        max_studies: Maximum number to fetch
                    None = fetch all available
        page_size: Results per API request (max 1000)

    Returns:
        List of study dictionaries from API

    Raises:
        requests.exceptions.RequestException: On API failure

    Implementation:
        - Uses pagination with nextPageToken
        - Respects max_studies limit
        - Logs progress every page
        - Handles rate limiting gracefully
    """
```

**API Integration**:
- Endpoint: `https://clinicaltrials.gov/api/v2/studies`
- Format: JSON
- Pagination: Token-based
- Rate Limit: Not specified (handled by client)

**Example**:
```python
updater = ClinicalTrialsUpdater("/mnt/d/data/ctgov")
studies = updater.fetch_studies(
    query="cancer",
    max_studies=100,
    page_size=1000
)
# Returns list of 100 cancer study dictionaries
```

##### save_studies()

```python
def save_studies(self, studies: list, query: Optional[str] = None) -> Path:
    """
    Save studies to JSON files.

    Args:
        studies: List of study dictionaries
        query: Optional query string for filename

    Returns:
        Path to saved file

    Side Effects:
        - Creates timestamped JSON file
        - Updates latest.json symlink
        - Logs save location

    File Format:
        {
            "metadata": {
                "download_timestamp": "20251029_162624",
                "query": "cancer",
                "total_studies": 100,
                "api_version": "v2"
            },
            "studies": [...]
        }
    """
```

##### _prepare_study_text()

```python
def _prepare_study_text(self, study: dict) -> str:
    """
    Prepare comprehensive text from study for embedding.

    Args:
        study: Study record from API

    Returns:
        Combined text string suitable for embedding

    Extraction Logic:
        1. Extract title (official or brief)
        2. Extract brief summary
        3. Extract detailed description
        4. Extract conditions list
        5. Extract intervention names
        6. Extract study phases
        7. Extract overall status

    Format:
        "Title: {title} | Summary: {summary} | Description: {desc} |
         Conditions: {cond1, cond2} | Interventions: {int1, int2} |
         Phases: {phase1, phase2} | Status: {status}"

    Why This Format:
        - Preserves field boundaries with " | "
        - Maintains semantic relationships
        - Optimized for all-MiniLM-L6-v2 encoder
        - Balances context and clarity
    """
```

**Field Extraction Paths**:
```
Title: study["protocolSection"]["identificationModule"]["officialTitle"]
Summary: study["protocolSection"]["descriptionModule"]["briefSummary"]
Conditions: study["protocolSection"]["conditionsModule"]["conditions"]
Status: study["protocolSection"]["statusModule"]["overallStatus"]
```

##### _index_studies()

```python
def _index_studies(self, studies: list) -> None:
    """
    Index studies in Qdrant with embeddings.

    Args:
        studies: List of study records

    Side Effects:
        - Generates embeddings for each study
        - Uploads vectors to Qdrant in batches
        - Logs progress

    Process:
        1. For each study:
           a. Prepare text (_prepare_study_text)
           b. Generate 384-dim embedding
           c. Extract metadata
           d. Create PointStruct
        2. Batch upload every 100 points
        3. Upload remaining points

    Error Handling:
        - Logs warnings for failed studies
        - Continues processing remaining studies
        - Does not halt on individual failures

    Performance:
        - ~100ms per embedding (GPU)
        - ~10ms per Qdrant upload
        - Batching reduces network overhead
    """
```

**Qdrant Point Structure**:
```python
PointStruct(
    id=idx,                    # Sequential integer
    vector=[float] * 384,      # Embedding vector
    payload={
        "nct_id": str,
        "title": str,
        "conditions": [str],
        "overall_status": str,
        "study_type": str,
        "phases": [str],
        "enrollment": int,
        "start_date": str,
        "study_text": str,     # For display
        "raw_study": dict       # Full API response
    }
)
```

#### Configuration Constants

```python
API_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_DATA_DIR = Path("/mnt/d/data/ctgov")
DEFAULT_PAGE_SIZE = 1000
MAX_PAGE_SIZE = 1000
QDRANT_COLLECTION_NAME = "clinical_trials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
```

#### Usage Example

```python
from pathlib import Path
from scripts.update_clinical_trials import ClinicalTrialsUpdater

# Initialize
updater = ClinicalTrialsUpdater(data_dir=Path("/mnt/d/data/ctgov"))

# Update with query
updater.update(
    query="diabetes",
    max_studies=500,
    page_size=1000
)

# Result:
# - 500 diabetes studies downloaded
# - Saved to clinical_trials_diabetes_20251029_123456.json
# - Indexed in Qdrant with embeddings
# - Ready for semantic search
```

---

## RAG Agent Components

### ClinicalTrialsAgent

**File**: `app.py`

**Purpose**: Interactive agent that answers questions about clinical trials using RAG (Retrieval-Augmented Generation).

#### Class Definition

```python
class ClinicalTrialsAgent:
    def __init__(self, data_dir: Path, model_cache_dir: Optional[Path] = None)
    def search_studies(self, query: str, top_k: int, filters: Optional[dict]) -> List
    def format_context(self, search_results: List) -> str
    def answer_question(self, question: str, top_k: int, filters: Optional[dict]) -> tuple[str, List]
    def display_results(self, answer: str, search_results: List) -> None
    def interactive_mode(self) -> None
    def single_query_mode(self, question: str) -> None
```

#### Initialization

```python
def __init__(self, data_dir: Path, model_cache_dir: Optional[Path] = None):
    """
    Initialize the RAG agent.

    Args:
        data_dir: Directory containing Qdrant database
        model_cache_dir: Directory to cache models (default: /mnt/d/models)

    Initialization Steps:
        1. Set up directories
        2. Configure HuggingFace cache paths
        3. Load Qdrant database
        4. Load embedding model (all-MiniLM-L6-v2)
        5. Load LLM (Phi-3-mini-4k-instruct)

    First Run:
        - Downloads Phi-3 model (~7GB)
        - Downloads embedding model (~90MB)
        - Caches for future use

    Subsequent Runs:
        - Loads from cache instantly

    GPU Detection:
        - Automatically detects CUDA
        - Falls back to CPU if no GPU
        - Adjusts dtype (FP16/FP32) accordingly
    """
```

**State Variables**:
```python
self.data_dir: Path                          # Data location
self.model_cache_dir: Path                   # Model cache
self.qdrant_client: QdrantClient            # Vector DB connection
self.embedding_model: SentenceTransformer    # Encoder
self.device: str                             # "cuda" or "cpu"
self.tokenizer: AutoTokenizer                # Phi-3 tokenizer
self.llm_model: AutoModelForCausalLM        # Phi-3 model
```

#### Methods

##### search_studies()

```python
def search_studies(
    self,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[dict] = None
) -> List:
    """
    Search for relevant clinical trials.

    Args:
        query: Natural language question
        top_k: Number of results (default: 5)
        filters: Optional metadata filters
                 Example: {"overall_status": "RECRUITING"}

    Returns:
        List of Qdrant search results with:
        - result.score: Similarity score (0-1)
        - result.payload: Study metadata + full data

    Process:
        1. Encode query → 384-dim vector
        2. Build Qdrant filter (if provided)
        3. Search with cosine similarity
        4. Return top-K results sorted by score

    Performance:
        - Encoding: ~50ms
        - Search: ~5-10ms
        - Total: <100ms
    """
```

**Filter Examples**:
```python
# Single filter
filters = {"overall_status": "RECRUITING"}

# Multiple filters (AND logic)
filters = {
    "overall_status": "RECRUITING",
    "study_type": "INTERVENTIONAL"
}
```

##### format_context()

```python
def format_context(self, search_results: List) -> str:
    """
    Format search results into context for LLM.

    Args:
        search_results: Results from Qdrant search

    Returns:
        Formatted string with all study details

    Format:
        Study 1:
        NCT ID: NCT12345678
        Title: Example Trial
        Status: RECRUITING
        Conditions: Cancer, Lung Cancer
        Phases: PHASE2, PHASE3
        Enrollment: 500
        Start Date: 2024-01-01

        Study Text:
        [Full prepared text for context]

        Relevance Score: 0.876

        =====================================

        Study 2:
        ...

    Purpose:
        - Provides structured context to LLM
        - Includes relevance scores
        - Maintains study boundaries
        - Preserves all important metadata
    """
```

##### answer_question()

```python
def answer_question(
    self,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[dict] = None
) -> tuple[str, List]:
    """
    Answer a question using RAG.

    Args:
        question: User's question
        top_k: Number of studies to retrieve
        filters: Optional metadata filters

    Returns:
        Tuple of (answer_text, search_results)

    Process:
        1. Search for relevant studies
        2. Format context
        3. Build prompt with system + user messages
        4. Generate answer with Phi-3
        5. Extract answer from full response

    Prompt Structure:
        System: Expert medical research assistant
                Guidelines for answering

        User:   Question: {question}

                Clinical Trial Data:
                {formatted_studies}

                Instructions: Cite NCT IDs, be precise

    Generation Parameters:
        - max_new_tokens: 1024
        - temperature: 0.7
        - top_p: 0.9
        - do_sample: True

    Performance:
        - Retrieval: ~100ms
        - Generation: ~3-5s (GPU), ~10-20s (CPU)
    """
```

##### display_results()

```python
def display_results(self, answer: str, search_results: List) -> None:
    """
    Display answer and sources in terminal.

    Args:
        answer: Generated answer text
        search_results: Retrieved studies

    Output Format:
        ┌─────────────────────────────────┐
        │          Answer                 │
        │                                 │
        │  [Markdown formatted answer]    │
        │                                 │
        └─────────────────────────────────┘

        Source Studies
        ┌───────────────┬─────────────────┬──────────┬────────┐
        │ NCT ID        │ Title           │ Status   │ Score  │
        ├───────────────┼─────────────────┼──────────┼────────┤
        │ NCT12345678   │ Example Trial.. │ RECRUIT.. │ 0.876  │
        └───────────────┴─────────────────┴──────────┴────────┘

    Uses Rich library for:
        - Colored output
        - Markdown rendering
        - Table formatting
        - Progress indicators
    """
```

##### interactive_mode()

```python
def interactive_mode(self) -> None:
    """
    Run agent in interactive REPL mode.

    Behavior:
        - Displays welcome message
        - Enters question loop
        - Processes each question
        - Displays results
        - Exits on 'quit', 'exit', or 'q'

    Error Handling:
        - Catches exceptions per question
        - Logs errors
        - Continues running
        - Graceful exit

    Example Session:
        Clinical Trials RAG Agent
        Ask questions about clinical trials.

        Your question: What are recruiting cancer trials?

        Searching for relevant studies...
        ✓ Found 5 relevant studies
        Generating answer with local LLM...

        [Answer displayed]
        [Sources table]

        Your question: _
    """
```

##### single_query_mode()

```python
def single_query_mode(self, question: str) -> None:
    """
    Process a single question and exit.

    Args:
        question: Question to answer

    Behavior:
        - Answers question
        - Displays results
        - Exits with code 0 (success) or 1 (error)

    Use Case:
        - Scripting
        - Automation
        - Quick queries

    Example:
        $ uv run app --query "What trials are recruiting?"
        [Answer and sources displayed]
        $ echo $?
        0
    """
```

#### Configuration Constants

```python
DEFAULT_DATA_DIR = Path("/mnt/d/data/ctgov")
DEFAULT_MODEL_CACHE_DIR = Path("/mnt/d/models")
QDRANT_COLLECTION_NAME = "clinical_trials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "microsoft/Phi-3-mini-4k-instruct"
DEFAULT_TOP_K = 5
```

#### CLI Interface

```python
def main():
    """Command-line interface for the agent."""

    parser = argparse.ArgumentParser(
        description="Clinical Trials RAG Agent"
    )

    # Arguments
    --data-dir, -d        Data directory (default: /mnt/d/data/ctgov)
    --query, -q          Single question to answer
    --top-k, -k          Number of studies to retrieve (default: 5)
    --model-cache-dir, -m Model cache directory (default: /mnt/d/models)

    # Modes
    - Interactive: No --query provided
    - Single query: --query provided
```

#### Usage Examples

**Interactive Mode**:
```bash
$ uv run app
Loading Qdrant database...
✓ Loaded collection with 100 studies
Loading embedding model...
✓ Embedding model loaded
Loading local LLM...
✓ Local LLM loaded

Your question: What are the latest cancer treatments?
[Answer displayed]
```

**Single Query Mode**:
```bash
$ uv run app --query "What phase 3 trials are recruiting?" --top-k 10
[Answer with top 10 studies]
```

**Custom Directories**:
```bash
$ uv run app \
    --data-dir "/mnt/e/clinical_data" \
    --model-cache-dir "/mnt/e/models" \
    --query "Find diabetes trials"
```

**Programmatic Usage**:
```python
from pathlib import Path
from app import ClinicalTrialsAgent

# Initialize
agent = ClinicalTrialsAgent(
    data_dir=Path("/mnt/d/data/ctgov"),
    model_cache_dir=Path("/mnt/d/models")
)

# Ask question
answer, results = agent.answer_question(
    question="What are recruiting cancer trials?",
    top_k=5,
    filters={"overall_status": "RECRUITING"}
)

# Process results
print(f"Answer: {answer}")
for result in results:
    print(f"- {result.payload['nct_id']}")
    print(f"  Score: {result.score}")
```

---

## Configuration

### Environment Variables

The system uses environment variables for HuggingFace model caching:

```bash
HF_HOME=/mnt/d/models
TRANSFORMERS_CACHE=/mnt/d/models/transformers
HF_DATASETS_CACHE=/mnt/d/models/datasets
```

These are set automatically by `ClinicalTrialsAgent.__init__()`.

### Directory Structure

```
/mnt/d/
├── data/ctgov/
│   ├── qdrant/
│   │   ├── collection/
│   │   ├── meta.json
│   │   └── storage.sqlite
│   ├── clinical_trials_cancer_20251029.json
│   └── latest.json
└── models/
    ├── transformers/
    │   ├── models--sentence-transformers--all-MiniLM-L6-v2/
    │   └── models--microsoft--Phi-3-mini-4k-instruct/
    └── datasets/
```

### Model Cache

Models are cached locally to avoid re-downloading:

| Model | Size | Location |
|-------|------|----------|
| all-MiniLM-L6-v2 | ~90MB | models/transformers/models--sentence-transformers--all-MiniLM-L6-v2/ |
| Phi-3-mini-4k-instruct | ~7GB | models/transformers/models--microsoft--Phi-3-mini-4k-instruct/ |

---

## Utilities

### Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
```

**Log Levels Used**:
- `INFO`: Normal operations, progress updates
- `WARNING`: Non-critical issues, skipped items
- `ERROR`: Critical failures, exceptions

**Key Log Messages**:
```
INFO: Data directory: /mnt/d/data/ctgov
INFO: Loading embedding model: all-MiniLM-L6-v2
INFO: Collection created with vector size: 384
INFO: Retrieved 1000 studies (total: 1000)
INFO: Indexed 100/100 studies
```

### Error Handling

**Network Errors** (`requests.exceptions.RequestException`):
```python
try:
    response = requests.get(API_BASE_URL, params=params)
    response.raise_for_status()
except requests.exceptions.RequestException as e:
    logger.error(f"Error fetching data: {e}")
    raise
```

**File System Errors**:
```python
try:
    self.data_dir.mkdir(parents=True, exist_ok=True)
except OSError as e:
    logger.error(f"Cannot create directory: {e}")
    sys.exit(1)
```

**Model Loading Errors**:
```python
try:
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
except Exception as e:
    console.print(f"[bold red]Error loading model:[/bold red] {e}")
    sys.exit(1)
```

### Terminal UI (Rich)

The system uses the Rich library for beautiful terminal output:

**Console Output**:
```python
from rich.console import Console

console = Console()
console.print("[cyan]Loading model...[/cyan]")
console.print("[green]✓[/green] Model loaded")
console.print("[bold red]Error:[/bold red] Failed")
```

**Markdown Rendering**:
```python
from rich.markdown import Markdown

answer_md = Markdown(answer_text)
console.print(answer_md)
```

**Tables**:
```python
from rich.table import Table

table = Table(title="Source Studies")
table.add_column("NCT ID", style="cyan")
table.add_column("Title", style="white")
table.add_row("NCT12345", "Example Trial")
console.print(table)
```

**Panels**:
```python
from rich.panel import Panel

console.print(Panel(
    "Welcome message",
    title="Clinical Trials RAG Agent",
    border_style="cyan"
))
```

---

## Dependencies

### Core Dependencies

```toml
[project]
dependencies = [
    "requests>=2.31.0",      # HTTP client
    "pandas>=2.1.0",         # Data manipulation
    "numpy>=1.26.0",         # Numerical operations
    "qdrant-client>=1.7.0",  # Vector database
    "sentence-transformers>=2.2.0",  # Embeddings
    "rich>=13.0.0",          # Terminal UI
    "accelerate>=0.20.0",    # Model acceleration
]
```

### Implicit Dependencies

Via `transformers` and `sentence-transformers`:
- `torch>=2.0.0` (PyTorch)
- `tokenizers>=0.13.0`
- `safetensors>=0.3.0`
- `huggingface-hub>=0.14.0`

### Development Dependencies

```toml
[project.optional-dependencies]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
]
```

---

## Testing

### Manual Testing

**Test Data Ingestion**:
```bash
uv run update-clinical-trials --query "test" --max-studies 10
```

**Test Query**:
```bash
uv run app --query "What studies are available?"
```

### Validation

**Check Qdrant Collection**:
```python
from qdrant_client import QdrantClient

client = QdrantClient(path="/mnt/d/data/ctgov/qdrant")
info = client.get_collection("clinical_trials")
print(f"Points: {info.points_count}")
print(f"Vector size: {info.config.params.vectors.size}")
```

**Check Embeddings**:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
embedding = model.encode("test query")
print(f"Shape: {embedding.shape}")  # Should be (384,)
```

---

## Performance Optimization

### Batch Processing

```python
# Good: Batch operations
points = []
for study in studies:
    points.append(create_point(study))
    if len(points) >= 100:
        qdrant_client.upsert(points=points)
        points = []

# Bad: Individual operations
for study in studies:
    point = create_point(study)
    qdrant_client.upsert(points=[point])  # Slow!
```

### GPU Utilization

```python
# Automatic GPU detection
device = "cuda" if torch.cuda.is_available() else "cpu"

# Use appropriate dtype
dtype = torch.float16 if device == "cuda" else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
    device_map="auto"  # Automatic device placement
)
```

### Memory Management

```python
# Use no_grad for inference
with torch.no_grad():
    outputs = model.generate(**inputs)

# Clear cache periodically
if device == "cuda":
    torch.cuda.empty_cache()
```

---

## Maintenance

### Updating Data

```bash
# Incremental update
uv run update-clinical-trials --query "cancer" --max-studies 1000

# Full refresh
rm -rf /mnt/d/data/ctgov/qdrant
uv run update-clinical-trials --max-studies 100000
```

### Updating Models

```bash
# Clear cache
rm -rf /mnt/d/models/transformers/models--microsoft--Phi-3-mini-4k-instruct

# Next run will download latest version
uv run app
```

### Monitoring Disk Usage

```bash
# Check data size
du -sh /mnt/d/data/ctgov

# Check model cache size
du -sh /mnt/d/models

# Check specific components
du -sh /mnt/d/data/ctgov/qdrant
du -sh /mnt/d/data/ctgov/*.json
```
