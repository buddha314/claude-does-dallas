#!/usr/bin/env python3
"""
ClinicalTrials.gov Data Update Script

This script downloads clinical trial data from the ClinicalTrials.gov API v2
and stores it in /mnt/d/data/ctgov for analysis.

Usage:
    uv run update-clinical-trials [--query "cancer"] [--max-studies 1000]
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


# Configuration
API_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_DATA_DIR = Path("/mnt/d/data/ctgov")
DEFAULT_PAGE_SIZE = 1000
MAX_PAGE_SIZE = 1000
QDRANT_COLLECTION_NAME = "clinical_trials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast, efficient model (384 dimensions)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ClinicalTrialsUpdater:
    """Handles downloading and storing clinical trials data."""

    def __init__(self, data_dir: Path):
        """
        Initialize the updater.

        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Data directory: {self.data_dir}")

        # Initialize Qdrant client (local storage in same directory)
        qdrant_path = self.data_dir / "qdrant"
        logger.info(f"Initializing Qdrant at {qdrant_path}")
        self.qdrant_client = QdrantClient(path=str(qdrant_path))

        # Initialize embedding model
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        # Initialize collection
        self._initialize_collection()

    def _initialize_collection(self):
        """Initialize Qdrant collection for clinical trials."""
        try:
            # Check if collection exists
            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]

            if QDRANT_COLLECTION_NAME not in collection_names:
                logger.info(f"Creating Qdrant collection: {QDRANT_COLLECTION_NAME}")
                # Get embedding dimension from model
                vector_size = self.embedding_model.get_sentence_embedding_dimension()

                self.qdrant_client.create_collection(
                    collection_name=QDRANT_COLLECTION_NAME,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                logger.info(f"Collection created with vector size: {vector_size}")
            else:
                logger.info(f"Collection '{QDRANT_COLLECTION_NAME}' already exists")
        except Exception as e:
            logger.error(f"Error initializing collection: {e}")
            raise

    def _prepare_study_text(self, study: dict) -> str:
        """
        Prepare comprehensive text from study for embedding.

        Args:
            study: Study record from API

        Returns:
            Combined text for embedding
        """
        text_parts = []

        # Navigate nested structure safely
        protocol = study.get("protocolSection", {})
        identification = protocol.get("identificationModule", {})
        description = protocol.get("descriptionModule", {})
        conditions = protocol.get("conditionsModule", {})
        interventions = protocol.get("armsInterventionsModule", {})
        status = protocol.get("statusModule", {})

        # Add title
        if title := identification.get("officialTitle") or identification.get("briefTitle"):
            text_parts.append(f"Title: {title}")

        # Add brief summary
        if brief_summary := description.get("briefSummary"):
            text_parts.append(f"Summary: {brief_summary}")

        # Add detailed description
        if detailed_desc := description.get("detailedDescription"):
            text_parts.append(f"Description: {detailed_desc}")

        # Add conditions
        if condition_list := conditions.get("conditions"):
            text_parts.append(f"Conditions: {', '.join(condition_list)}")

        # Add interventions
        if intervention_list := interventions.get("interventions"):
            intervention_names = [i.get("name", "") for i in intervention_list if i.get("name")]
            if intervention_names:
                text_parts.append(f"Interventions: {', '.join(intervention_names)}")

        # Add study phase
        if phases := protocol.get("designModule", {}).get("phases"):
            text_parts.append(f"Phases: {', '.join(phases)}")

        # Add overall status
        if overall_status := status.get("overallStatus"):
            text_parts.append(f"Status: {overall_status}")

        return " | ".join(text_parts)

    def _index_studies(self, studies: list):
        """
        Index studies in Qdrant with embeddings.

        Args:
            studies: List of study records
        """
        logger.info(f"Indexing {len(studies)} studies in Qdrant...")

        points = []
        batch_size = 100

        for idx, study in enumerate(studies):
            try:
                # Prepare text for embedding
                study_text = self._prepare_study_text(study)

                # Generate embedding
                embedding = self.embedding_model.encode(study_text).tolist()

                # Extract metadata for filtering
                protocol = study.get("protocolSection", {})
                identification = protocol.get("identificationModule", {})
                conditions_module = protocol.get("conditionsModule", {})
                status = protocol.get("statusModule", {})

                # Create payload with searchable metadata
                payload = {
                    "nct_id": identification.get("nctId"),
                    "title": identification.get("officialTitle") or identification.get("briefTitle"),
                    "conditions": conditions_module.get("conditions", []),
                    "overall_status": status.get("overallStatus"),
                    "study_type": protocol.get("designModule", {}).get("studyType"),
                    "phases": protocol.get("designModule", {}).get("phases", []),
                    "enrollment": status.get("enrollmentInfo", {}).get("count"),
                    "start_date": status.get("startDateStruct", {}).get("date"),
                    "study_text": study_text,
                    "raw_study": study  # Store full study for retrieval
                }

                # Create point
                point = PointStruct(
                    id=idx,
                    vector=embedding,
                    payload=payload
                )
                points.append(point)

                # Upload in batches
                if len(points) >= batch_size:
                    self.qdrant_client.upsert(
                        collection_name=QDRANT_COLLECTION_NAME,
                        points=points
                    )
                    logger.info(f"Indexed {idx + 1}/{len(studies)} studies")
                    points = []

            except Exception as e:
                logger.warning(f"Error indexing study {idx}: {e}")
                continue

        # Upload remaining points
        if points:
            self.qdrant_client.upsert(
                collection_name=QDRANT_COLLECTION_NAME,
                points=points
            )

        logger.info(f"Indexing complete. {len(studies)} studies indexed in Qdrant")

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
            max_studies: Maximum number of studies to fetch (None = all)
            page_size: Number of results per page (max 1000)

        Returns:
            List of study records
        """
        all_studies = []
        page_token = None
        page_size = min(page_size, MAX_PAGE_SIZE)

        logger.info(f"Starting data fetch - Query: '{query or 'ALL'}', Max: {max_studies or 'unlimited'}")

        while True:
            params = {
                "pageSize": page_size,
                "format": "json"
            }

            if query:
                params["query.term"] = query

            if page_token:
                params["pageToken"] = page_token

            try:
                logger.info(f"Fetching page (studies collected: {len(all_studies)})")
                response = requests.get(API_BASE_URL, params=params, timeout=30)
                response.raise_for_status()

                data = response.json()
                studies = data.get("studies", [])
                all_studies.extend(studies)

                logger.info(f"Retrieved {len(studies)} studies (total: {len(all_studies)})")

                # Check if we've reached max_studies
                if max_studies and len(all_studies) >= max_studies:
                    all_studies = all_studies[:max_studies]
                    logger.info(f"Reached max_studies limit: {max_studies}")
                    break

                # Check for next page
                page_token = data.get("nextPageToken")
                if not page_token:
                    logger.info("No more pages available")
                    break

            except requests.exceptions.RequestException as e:
                logger.error(f"Error fetching data: {e}")
                raise

        logger.info(f"Fetch complete. Total studies: {len(all_studies)}")
        return all_studies

    def save_studies(self, studies: list, query: Optional[str] = None):
        """
        Save studies to disk.

        Args:
            studies: List of study records
            query: Optional query string to include in filename
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create filename
        if query:
            safe_query = "".join(c if c.isalnum() else "_" for c in query)
            filename = f"clinical_trials_{safe_query}_{timestamp}.json"
        else:
            filename = f"clinical_trials_all_{timestamp}.json"

        filepath = self.data_dir / filename

        # Save data
        logger.info(f"Saving {len(studies)} studies to {filepath}")

        output_data = {
            "metadata": {
                "download_timestamp": timestamp,
                "query": query,
                "total_studies": len(studies),
                "api_version": "v2"
            },
            "studies": studies
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Data saved successfully")

        # Also save a "latest" symlink/copy for easy access
        latest_path = self.data_dir / "latest.json"
        with open(latest_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Latest data also saved to {latest_path}")

        return filepath

    def update(
        self,
        query: Optional[str] = None,
        max_studies: Optional[int] = None,
        page_size: int = DEFAULT_PAGE_SIZE
    ):
        """
        Perform a complete update: fetch, save, and index data.

        Args:
            query: Search query
            max_studies: Maximum number of studies to fetch
            page_size: Number of results per page
        """
        studies = self.fetch_studies(query, max_studies, page_size)
        filepath = self.save_studies(studies, query)

        # Index studies in Qdrant
        if studies:
            self._index_studies(studies)

        logger.info(f"Update complete: {len(studies)} studies saved to {filepath} and indexed in Qdrant")
        return filepath


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Update clinical trials data from ClinicalTrials.gov"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        help="Search query (e.g., 'cancer', 'diabetes')"
    )
    parser.add_argument(
        "--max-studies",
        "-m",
        type=int,
        help="Maximum number of studies to fetch (default: all)"
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help=f"Directory to store data (default: {DEFAULT_DATA_DIR})"
    )
    parser.add_argument(
        "--page-size",
        "-p",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=f"Page size for API requests (default: {DEFAULT_PAGE_SIZE}, max: {MAX_PAGE_SIZE})"
    )

    args = parser.parse_args()

    # Create updater and run
    updater = ClinicalTrialsUpdater(data_dir=args.data_dir)
    updater.update(
        query=args.query,
        max_studies=args.max_studies,
        page_size=args.page_size
    )


if __name__ == "__main__":
    main()
