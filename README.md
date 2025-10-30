# Clinical Trials Data Analysis

This project analyzes clinical trial data from ClinicalTrials.gov using Python, uv, and Qdrant vector database. Designed to run under WSL (Windows Subsystem for Linux) or native Linux.

## Features

- **Data Download**: Fetch clinical trial data from ClinicalTrials.gov API v2
- **Vector Search**: Automatic indexing in Qdrant vector database with embeddings
- **Semantic Search**: Find relevant trials using natural language queries
- **Local LLM**: Uses Microsoft Phi-3 for AI-powered answers (no API key required!)
- **Rich Metadata**: Filter by conditions, phases, status, and more

## Documentation

For detailed information about the system:

- **[Architecture Documentation](ARCHITECTURE.md)**: System design, data flow, and technical decisions
- **[Component Documentation](COMPONENTS.md)**: Detailed API documentation for all components
- **[API Reference](API_REFERENCE.md)**: Complete Python and CLI API reference

## Prerequisites

- WSL or Linux environment
- Python 3.10+
- uv package manager

## Setup

Install dependencies using uv:

```bash
uv sync
```

**Note:** The first time you run the app, it will download the Phi-3 model (~7GB). This is a one-time download.

## Data Update Script

The `scripts/update_clinical_trials.py` script downloads clinical trial data from the ClinicalTrials.gov API v2, stores it in `/mnt/d/data/ctgov` (accessible from both WSL and Windows), and automatically indexes it in Qdrant vector database.

### Usage

Download all clinical trials (warning: this may take a while):
```bash
uv run update-clinical-trials
```

Download studies matching a specific query:
```bash
uv run update-clinical-trials --query "cancer"
```

Limit the number of studies downloaded:
```bash
uv run update-clinical-trials --query "diabetes" --max-studies 1000
```

Custom data directory:
```bash
uv run update-clinical-trials --data-dir "/mnt/d/my_clinical_data"
```

### Command-line Options

- `--query, -q`: Search query (e.g., "cancer", "diabetes", "COVID-19")
- `--max-studies, -m`: Maximum number of studies to fetch (default: all available)
- `--data-dir, -d`: Directory to store data (default: `/mnt/d/data/ctgov`)
- `--page-size, -p`: Page size for API requests (default: 1000, max: 1000)

### Output

The script saves data in two formats:

**JSON Files:**
1. Timestamped file: `clinical_trials_<query>_<timestamp>.json`
2. Latest file: `latest.json` (always points to most recent download)

Each file contains:
- Metadata (download timestamp, query, total studies, API version)
- Study records from ClinicalTrials.gov

**Qdrant Vector Database:**
- Location: `/mnt/d/data/ctgov/qdrant/`
- Collection: `clinical_trials`
- Embedings: Generated using `all-MiniLM-L6-v2` model (384 dimensions)
- Stored metadata: NCT ID, title, conditions, status, phases, enrollment, dates
- Full study data included in payload for retrieval

## RAG Agent App

The `app.py` provides an interactive AI agent powered by **Microsoft Phi-3** (running locally) that answers questions about clinical trials using Retrieval-Augmented Generation (RAG). No API keys required!

### Quick Start

First, download some clinical trial data:
```bash
uv run update-clinical-trials --query "cancer" --max-studies 500
```

Then start the interactive agent:
```bash
uv run app
```

### Usage Modes

**Interactive Mode (default):**
```bash
uv run app
```

Ask questions in natural language:
- "What are the latest immunotherapy trials for lung cancer?"
- "Show me recruiting studies for diabetes"
- "Which phase 3 trials have the most enrollment?"

**Single Query Mode:**
```bash
uv run app --query "What trials are studying alzheimer's disease?"
```

**Custom Options:**
```bash
# Use different data directory
uv run app --data-dir "/mnt/d/my_data"

# Retrieve more studies for context
uv run app --top-k 10

# Use custom model cache directory
uv run app --model-cache-dir "/mnt/e/ml_models"
```

### How It Works

1. **Semantic Search**: Your question is converted to an embedding vector
2. **Retrieval**: Qdrant finds the most relevant clinical trials based on semantic similarity
3. **Context Assembly**: Retrieved studies are formatted with key metadata
4. **AI Generation**: Local Phi-3 model analyzes the studies and generates a comprehensive answer
5. **Source Attribution**: Shows which studies were used with NCT IDs and relevance scores

### Example Questions

**General Information:**
- "What are the most common conditions being studied?"
- "Summarize the immunotherapy trials"
- "What interventions are being tested for heart disease?"

**Specific Queries:**
- "Which trials are recruiting for breast cancer in Phase 2?"
- "What are the enrollment numbers for diabetes studies?"
- "Find completed studies about COVID-19 treatments"

**Comparative:**
- "Compare phase 1 vs phase 3 cancer trials"
- "What's the difference between interventional and observational studies?"

### Command-line Options

- `--data-dir, -d`: Directory containing Qdrant database (default: `/mnt/d/data/ctgov`)
- `--query, -q`: Ask a single question and exit
- `--top-k, -k`: Number of studies to retrieve for context (default: 5)
- `--model-cache-dir, -m`: Directory to cache downloaded models (default: `/mnt/d/models`)

## API Information

This project uses the ClinicalTrials.gov API v2:
- API Endpoint: https://clinicaltrials.gov/api/v2/studies
- Documentation: https://clinicaltrials.gov/data-api/api

## Project Structure

```
claude-does-dallas/
├── scripts/
│   ├── __init__.py
│   └── update_clinical_trials.py    # Data download & indexing script
├── app.py                            # RAG agent application
├── pyproject.toml                    # Project configuration
├── .env.example                      # Environment variables template
└── README.md                         # This file
```

## Data Storage

Data is stored in `/mnt/d/data/ctgov/` which maps to `D:\data\ctgov\` in Windows, making it accessible from both WSL and Windows applications.

**Directory Structure:**
```
/mnt/d/
├── data/ctgov/
│   ├── qdrant/                      # Qdrant vector database storage
│   ├── clinical_trials_*.json       # Timestamped downloads
│   └── latest.json                  # Most recent download
└── models/                          # Cached AI models (Phi-3, embeddings)
    ├── transformers/                # HuggingFace model cache
    └── datasets/                    # HuggingFace datasets cache
```

## Using Qdrant for RAG

The Qdrant vector database enables semantic search and RAG (Retrieval-Augmented Generation) applications.

### Example: Semantic Search

```python
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Initialize
client = QdrantClient(path="/mnt/d/data/ctgov/qdrant")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Search for relevant studies
query = "immunotherapy for lung cancer"
query_vector = model.encode(query).tolist()

results = client.search(
    collection_name="clinical_trials",
    query_vector=query_vector,
    limit=5
)

# Access results
for result in results:
    print(f"NCT ID: {result.payload['nct_id']}")
    print(f"Title: {result.payload['title']}")
    print(f"Score: {result.score}\n")
```

### Example: Hybrid Search with Filters

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Search only recruiting studies for specific condition
results = client.search(
    collection_name="clinical_trials",
    query_vector=query_vector,
    query_filter=Filter(
        must=[
            FieldCondition(
                key="overall_status",
                match=MatchValue(value="RECRUITING")
            )
        ]
    ),
    limit=10
)
```

### Available Metadata Fields for Filtering

- `nct_id`: NCT identifier (e.g., "NCT12345678")
- `title`: Study title
- `conditions`: List of conditions being studied
- `overall_status`: Current status (RECRUITING, COMPLETED, etc.)
- `study_type`: Type of study (INTERVENTIONAL, OBSERVATIONAL, etc.)
- `phases`: List of study phases (PHASE1, PHASE2, etc.)
- `enrollment`: Number of participants
- `start_date`: Study start date
- `study_text`: Full text used for embedding
- `raw_study`: Complete study data from API

## WSL Tips

- Access Windows files from WSL: `/mnt/c/`, `/mnt/d/`, etc.
- Access WSL files from Windows: `\\wsl$\Ubuntu\home\user\...`
- The default data directory works seamlessly in both environments

## Complete Workflow

1. **Download & Index Data:**
   ```bash
   uv run update-clinical-trials --query "your topic" --max-studies 500
   ```

2. **Ask Questions:**
   ```bash
   uv run app
   ```

3. **Get AI-Powered Answers:**
   The agent retrieves relevant studies and generates comprehensive answers with source attribution.

## Advanced Usage

### Python API

You can also use the components programmatically:

```python
from app import ClinicalTrialsAgent
from pathlib import Path

# Initialize agent
agent = ClinicalTrialsAgent(data_dir=Path("/mnt/d/data/ctgov"))

# Ask a question
answer, results = agent.answer_question(
    "What are the latest immunotherapy trials?",
    top_k=5
)

print(answer)
for result in results:
    print(f"- {result.payload['nct_id']}: {result.payload['title']}")
```

### Custom Filters

Add filters to narrow down results:

```python
# Filter by status
filters = {"overall_status": "RECRUITING"}
answer, results = agent.answer_question(
    "What diabetes trials are available?",
    filters=filters
)
```

## Troubleshooting

**"Qdrant database not found"**
- Run the data update script first to download and index trials

**"Collection not found"**
- The Qdrant database exists but is empty
- Re-run the update script to index data

**Out of memory errors**
- The Phi-3 model requires ~8GB GPU memory or ~16GB RAM
- You can reduce memory usage by using CPU mode (slower but works on any system)
- First run will download the model (~7GB)

## Contributing

This project uses:
- `uv` for dependency management
- `ruff` for linting
- `black` for code formatting
- `pytest` for testing

## License

MIT License
