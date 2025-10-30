# Clinical Trials RAG System - Architecture Documentation

## Table of Contents
1. [System Overview](#system-overview)
2. [Architecture Design](#architecture-design)
3. [Data Flow](#data-flow)
4. [Technology Stack](#technology-stack)
5. [Component Interactions](#component-interactions)
6. [Design Decisions](#design-decisions)

## System Overview

This is a **Retrieval-Augmented Generation (RAG)** system for querying clinical trial data from ClinicalTrials.gov. The system combines semantic search with local language model inference to provide intelligent answers about clinical trials without requiring external API services.

### Key Features
- **Data Acquisition**: Automated download and storage of clinical trial data
- **Vector Indexing**: Semantic embedding and storage in Qdrant vector database
- **Semantic Search**: Natural language query processing using sentence transformers
- **Local AI**: Offline question-answering using Microsoft Phi-3 model
- **Hybrid Storage**: Combines structured data (JSON) with vector embeddings

## Architecture Design

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Clinical Trials RAG System                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐  │
│  │   Data       │      │   Vector     │      │   Query      │  │
│  │   Ingestion  │─────▶│   Database   │◀─────│   Engine     │  │
│  │   Layer      │      │   (Qdrant)   │      │              │  │
│  └──────────────┘      └──────────────┘      └──────────────┘  │
│         │                     │                      │           │
│         │                     │                      │           │
│  ┌──────▼──────┐      ┌──────▼──────┐      ┌───────▼──────┐  │
│  │ ClinicalTrials│     │  Embedding  │      │   LLM        │  │
│  │ .gov API     │      │  Model      │      │  (Phi-3)     │  │
│  │   v2         │      │(all-MiniLM) │      │              │  │
│  └──────────────┘      └─────────────┘      └──────────────┘  │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### System Layers

#### 1. Data Ingestion Layer
**Purpose**: Acquire and prepare clinical trial data for indexing

**Components**:
- `ClinicalTrialsUpdater` class in `scripts/update_clinical_trials.py`
- Handles API pagination and rate limiting
- Performs data validation and cleaning
- Stores both raw JSON and indexed vectors

**Responsibilities**:
- Query ClinicalTrials.gov API v2
- Parse and extract relevant fields
- Generate embeddings for semantic search
- Index data in Qdrant vector database
- Persist raw data as JSON backups

#### 2. Storage Layer
**Purpose**: Dual storage strategy for flexibility and performance

**Components**:
- **Qdrant Vector Database**: Semantic search and similarity matching
  - Location: `/mnt/d/data/ctgov/qdrant/`
  - Collection: `clinical_trials`
  - Vector dimension: 384 (from all-MiniLM-L6-v2)
  - Distance metric: Cosine similarity

- **JSON Files**: Backup and data recovery
  - Timestamped files: `clinical_trials_{query}_{timestamp}.json`
  - Latest snapshot: `latest.json`
  - Full metadata preservation

**Data Model**:
```python
{
    "nct_id": str,           # NCT identifier
    "title": str,            # Study title
    "conditions": [str],     # Medical conditions
    "overall_status": str,   # RECRUITING, COMPLETED, etc.
    "study_type": str,       # INTERVENTIONAL, OBSERVATIONAL
    "phases": [str],         # PHASE1, PHASE2, PHASE3, etc.
    "enrollment": int,       # Number of participants
    "start_date": str,       # Study start date
    "study_text": str,       # Combined text for embedding
    "raw_study": dict        # Full API response
}
```

#### 3. Embedding Layer
**Purpose**: Convert text to semantic vectors for similarity search

**Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Size**: 22.7M parameters
- **Vector Dimension**: 384
- **Speed**: ~3500 sentences/second on GPU
- **Use Case**: Fast, efficient semantic similarity

**Process**:
```
Text → Tokenization → Model Encoding → 384-dim Vector → Qdrant
```

**Text Preparation**:
- Combines: title + summary + description + conditions + interventions
- Separates fields with " | " delimiter
- Preserves context and relationships

#### 4. Query Processing Layer
**Purpose**: Handle user questions and retrieve relevant context

**Flow**:
1. **Query Embedding**: Convert question to 384-dim vector
2. **Semantic Search**: Find top-K similar studies in Qdrant
3. **Context Assembly**: Format retrieved studies for LLM
4. **Filtering** (optional): Apply metadata filters (status, phase, etc.)

**Search Parameters**:
- Default top-K: 5 studies
- Configurable via `--top-k` flag
- Optional filters on: status, conditions, phases, dates

#### 5. Language Model Layer
**Purpose**: Generate human-readable answers from retrieved context

**Model**: `microsoft/Phi-3-mini-4k-instruct`
- **Size**: 3.8B parameters
- **Context Window**: 4096 tokens
- **Quantization**: FP16 on GPU, FP32 on CPU
- **Inference**: Local, no API calls

**Prompt Structure**:
```
System Prompt: Expert medical research assistant role
User Prompt: Question + Retrieved Studies + Instructions
```

**Generation Parameters**:
- max_new_tokens: 1024
- temperature: 0.7
- top_p: 0.9
- do_sample: True

## Data Flow

### Indexing Flow (Update Script)

```
1. User runs: uv run update-clinical-trials --query "cancer" --max-studies 100
                                    ↓
2. ClinicalTrialsUpdater initializes
   - Creates data directory
   - Initializes Qdrant client
   - Loads embedding model
                                    ↓
3. Fetch studies from API
   - Paginated requests (1000 per page)
   - JSON parsing and validation
                                    ↓
4. Save raw JSON
   - Timestamped file
   - Latest snapshot
                                    ↓
5. Generate embeddings
   - For each study:
     * Prepare comprehensive text
     * Encode with sentence transformer
     * Create 384-dim vector
                                    ↓
6. Index in Qdrant
   - Batch upload (100 at a time)
   - Store vectors + metadata + raw data
                                    ↓
7. Complete
   - Report statistics
   - Ready for queries
```

### Query Flow (App)

```
1. User runs: uv run app --query "What are recruiting cancer trials?"
                                    ↓
2. ClinicalTrialsAgent initializes
   - Load Qdrant database
   - Load embedding model
   - Load Phi-3 LLM (first run: download ~7GB)
                                    ↓
3. Process question
   - Encode question → 384-dim vector
                                    ↓
4. Search Qdrant
   - Cosine similarity search
   - Retrieve top-5 studies
   - Extract metadata + full text
                                    ↓
5. Assemble context
   - Format retrieved studies
   - Include: NCT ID, title, status, conditions, etc.
   - Add relevance scores
                                    ↓
6. Generate answer with Phi-3
   - Apply chat template
   - Pass context to LLM
   - Generate response (max 1024 tokens)
                                    ↓
7. Display results
   - Markdown formatted answer
   - Source table with NCT IDs
   - Relevance scores
```

## Technology Stack

### Core Technologies

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| Language | Python | 3.10+ | Main implementation |
| Package Manager | uv | Latest | Fast dependency management |
| Vector DB | Qdrant | 1.7.0+ | Semantic search |
| Embeddings | sentence-transformers | 2.2.0+ | Text vectorization |
| LLM | HuggingFace Transformers | Latest | Local inference |
| CLI | Rich | 13.0.0+ | Beautiful terminal UI |
| Data Processing | Pandas | 2.1.0+ | Data manipulation |
| HTTP | Requests | 2.31.0+ | API calls |

### Model Specifications

**Embedding Model: all-MiniLM-L6-v2**
- Source: sentence-transformers
- Parameters: 22.7M
- Dimensions: 384
- Max Tokens: 256
- Speed: ~3500 sentences/sec (GPU)

**Language Model: Phi-3-mini-4k-instruct**
- Source: Microsoft
- Parameters: 3.8B
- Context: 4096 tokens
- Quantization: FP16/FP32
- Size: ~7GB

### Infrastructure

**Development Environment**:
- Platform: WSL2 (Windows Subsystem for Linux)
- OS: Linux kernel 6.6+
- Python: 3.10.12
- CUDA: Support for GPU acceleration

**Storage Layout**:
```
/mnt/d/
├── data/ctgov/           # Clinical trials data
│   ├── qdrant/          # Vector database
│   └── *.json           # Raw backups
└── models/              # Cached AI models
    ├── transformers/    # HuggingFace models
    └── datasets/        # HuggingFace datasets
```

## Component Interactions

### Initialization Sequence

```
App Start
    ↓
Load Configuration
    ↓
Initialize Qdrant Client ──→ Connect to vector DB
    ↓
Load Embedding Model ──→ Download if needed (cached)
    ↓
Load LLM (Phi-3) ──→ Download if needed (~7GB, cached)
    ↓
Ready for Queries
```

### Query Execution

```
User Question
    ↓
Embedding Model ──→ Question Vector (384-dim)
    ↓
Qdrant Search ──→ Top-K Similar Studies
    ↓
Context Builder ──→ Format Studies for LLM
    ↓
Phi-3 LLM ──→ Generate Answer
    ↓
Rich Display ──→ Terminal Output
```

## Design Decisions

### Why Qdrant?
- **Local-first**: No cloud dependencies
- **Performance**: Fast cosine similarity search
- **Features**: Rich filtering and hybrid search
- **Scalability**: Handles millions of vectors
- **Python-friendly**: Excellent SDK

### Why Phi-3?
- **Size**: 3.8B params - fits in consumer RAM
- **Quality**: Strong performance for size
- **Context**: 4K tokens - enough for medical text
- **Speed**: Reasonable inference on GPU/CPU
- **Local**: No API costs or privacy concerns

### Why all-MiniLM-L6-v2?
- **Fast**: 3500 sentences/sec on GPU
- **Accurate**: Good semantic understanding
- **Small**: 384 dimensions (vs 768 or 1536)
- **Efficient**: Low memory footprint
- **Mature**: Well-tested and documented

### Dual Storage Strategy
**Why JSON + Qdrant?**
1. **JSON**: Full data preservation, easy backup, human-readable
2. **Qdrant**: Fast semantic search, efficient filtering
3. **Recovery**: Can rebuild Qdrant from JSON if needed
4. **Analysis**: JSON files for offline analysis

### Batch Processing
- **API Pagination**: 1000 studies per request (max allowed)
- **Embedding Batches**: Process individually for accuracy
- **Qdrant Uploads**: Batch of 100 for efficiency
- **Balance**: Speed vs memory usage

### Local vs Cloud LLM
**Decision**: Local Phi-3
- **Privacy**: Medical data stays local
- **Cost**: No API fees
- **Availability**: Works offline
- **Control**: Full model control
- **Trade-off**: Slightly slower, less powerful than GPT-4/Claude

## Performance Characteristics

### Indexing Performance
- **API Fetch**: ~2 seconds per 1000 studies
- **Embedding**: ~100ms per study
- **Qdrant Index**: ~10ms per study
- **Total**: ~100 studies indexed in ~15 seconds

### Query Performance
- **Embedding**: ~50ms
- **Qdrant Search**: ~5-10ms
- **LLM Inference**: ~3-5 seconds (GPU), ~10-20 seconds (CPU)
- **Total Response**: ~3-5 seconds

### Resource Requirements
- **Storage**: ~10MB per 1000 studies (JSON + vectors)
- **RAM**: 4-8GB for models + data
- **GPU**: Optional, 8GB VRAM recommended
- **Disk**: ~7GB for Phi-3, ~100MB for embeddings

## Extensibility

### Adding New Data Sources
1. Implement fetcher in `scripts/`
2. Map fields to standard schema
3. Use same embedding pipeline
4. Index in Qdrant

### Swapping Components
- **Different LLM**: Change `LLM_MODEL` constant
- **Different Embeddings**: Change `EMBEDDING_MODEL` constant
- **Different Vector DB**: Implement adapter interface

### Scaling
- **More Data**: Qdrant scales to millions of vectors
- **Better Models**: Swap to larger models if GPU allows
- **Distributed**: Qdrant supports clustering

## Security Considerations

- **Data Privacy**: All processing local, no external calls
- **Model Trust**: Models from verified sources (HuggingFace, Microsoft)
- **Input Validation**: Sanitize user queries
- **File Permissions**: Proper directory access controls
- **Dependencies**: Regular security updates via uv

## Monitoring and Debugging

### Logging
- Level: INFO
- Format: Timestamp - Level - Message
- Location: Console output
- Key Events: Downloads, indexing, queries, errors

### Error Handling
- API failures: Retry with backoff
- Model loading: Clear error messages
- Query errors: Graceful degradation
- Storage errors: Data integrity checks

## Future Enhancements

### Potential Improvements
1. **Caching**: Cache recent queries
2. **Reranking**: Add cross-encoder reranking
3. **Hybrid Search**: Combine keyword + semantic
4. **Metadata Filters**: Advanced query filters
5. **Streaming**: Stream LLM responses
6. **Web UI**: Add Gradio/Streamlit interface
7. **API Server**: FastAPI REST endpoint
8. **Monitoring**: Add metrics and telemetry
