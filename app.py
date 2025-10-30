#!/usr/bin/env python3
"""
Clinical Trials RAG Agent

An intelligent agent that answers questions about clinical trials
using semantic search and a local LLM (Phi-3).

Usage:
    uv run app [--data-dir /path/to/data]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from sentence_transformers import SentenceTransformer

# Configuration
DEFAULT_DATA_DIR = Path("/mnt/d/data/ctgov")
DEFAULT_MODEL_CACHE_DIR = Path("/mnt/d/models")
QDRANT_COLLECTION_NAME = "clinical_trials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "microsoft/Phi-3-mini-4k-instruct"  # Small, efficient local model
DEFAULT_TOP_K = 5

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Rich console for beautiful output
console = Console()


class ClinicalTrialsAgent:
    """RAG Agent for answering questions about clinical trials."""

    def __init__(self, data_dir: Path, model_cache_dir: Optional[Path] = None):
        """
        Initialize the agent.

        Args:
            data_dir: Directory containing Qdrant database
            model_cache_dir: Directory to cache downloaded models (default: /mnt/d/models)
        """
        self.data_dir = Path(data_dir)
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else DEFAULT_MODEL_CACHE_DIR

        # Create model cache directory if it doesn't exist
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)

        # Set HuggingFace cache directory
        os.environ['HF_HOME'] = str(self.model_cache_dir)
        os.environ['TRANSFORMERS_CACHE'] = str(self.model_cache_dir / 'transformers')
        os.environ['HF_DATASETS_CACHE'] = str(self.model_cache_dir / 'datasets')

        console.print(f"[cyan]Model cache directory: {self.model_cache_dir}[/cyan]")

        qdrant_path = self.data_dir / "qdrant"

        if not qdrant_path.exists():
            console.print(f"[bold red]Error:[/bold red] Qdrant database not found at {qdrant_path}")
            console.print("\n[yellow]Run the data update script first:[/yellow]")
            console.print("  uv run update-clinical-trials --query 'cancer' --max-studies 100")
            sys.exit(1)

        # Initialize Qdrant client
        console.print(f"[cyan]Loading Qdrant database from {qdrant_path}...[/cyan]")
        self.qdrant_client = QdrantClient(path=str(qdrant_path))

        # Verify collection exists
        collections = self.qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]
        if QDRANT_COLLECTION_NAME not in collection_names:
            console.print(f"[bold red]Error:[/bold red] Collection '{QDRANT_COLLECTION_NAME}' not found")
            sys.exit(1)

        # Get collection info
        collection_info = self.qdrant_client.get_collection(QDRANT_COLLECTION_NAME)
        console.print(f"[green]✓[/green] Loaded collection with {collection_info.points_count} studies")

        # Initialize embedding model
        console.print(f"[cyan]Loading embedding model: {EMBEDDING_MODEL}...[/cyan]")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        console.print(f"[green]✓[/green] Embedding model loaded")

        # Initialize local LLM
        console.print(f"[cyan]Loading local LLM: {LLM_MODEL}...[/cyan]")
        console.print(f"[yellow]Note: First run will download the model (~7GB)[/yellow]")

        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        console.print(f"[cyan]Using device: {self.device}[/cyan]")

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager"  # Avoid flash attention cache issues
        )
        console.print(f"[green]✓[/green] Local LLM loaded\n")

    def search_studies(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        filters: Optional[dict] = None
    ) -> List[dict]:
        """
        Search for relevant clinical trials.

        Args:
            query: Natural language query
            top_k: Number of results to return
            filters: Optional metadata filters

        Returns:
            List of search results with metadata
        """
        # Generate query embedding
        query_vector = self.embedding_model.encode(query).tolist()

        # Build filter if provided
        query_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            query_filter = Filter(must=conditions)

        # Search Qdrant
        results = self.qdrant_client.search(
            collection_name=QDRANT_COLLECTION_NAME,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k
        )

        return results

    def format_context(self, search_results: List) -> str:
        """
        Format search results into context for the LLM.

        Args:
            search_results: Results from Qdrant search

        Returns:
            Formatted context string
        """
        context_parts = []

        for idx, result in enumerate(search_results, 1):
            payload = result.payload
            # Truncate study text to ~200 chars to fit within 4K context window
            study_text = payload.get('study_text', 'N/A')
            if len(study_text) > 300:
                study_text = study_text[:300] + "..."

            context = f"""
Study {idx}:
NCT ID: {payload.get('nct_id', 'N/A')}
Title: {payload.get('title', 'N/A')[:100]}...
Status: {payload.get('overall_status', 'N/A')}
Conditions: {', '.join(payload.get('conditions', [])[:3])}
Phases: {', '.join(payload.get('phases', []))}
Enrollment: {payload.get('enrollment', 'N/A')}

Study Text: {study_text}
"""
            context_parts.append(context)

        return "\n" + "="*80 + "\n".join(context_parts)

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
            Tuple of (answer, search_results)
        """
        # Search for relevant studies
        console.print(f"\n[cyan]Searching for relevant studies...[/cyan]")
        search_results = self.search_studies(question, top_k, filters)

        if not search_results:
            return "No relevant clinical trials found for your query.", []

        console.print(f"[green]✓[/green] Found {len(search_results)} relevant studies")
        console.print(f"[cyan]Generating answer with local LLM...[/cyan]\n")

        # Format context
        context = self.format_context(search_results)

        # Create prompt for local LLM
        system_prompt = """You are an expert medical research assistant specializing in clinical trials.
Your role is to help users understand clinical trial data by providing accurate, clear, and helpful answers
based on the retrieved studies.

Guidelines:
- Answer questions based on the provided clinical trial data
- Be precise and cite NCT IDs when referring to specific studies
- If the data doesn't contain enough information, say so clearly
- Use clear, professional language suitable for both medical professionals and patients
- When discussing multiple studies, organize your response clearly
- Include relevant details like study phase, status, and enrollment when helpful"""

        user_prompt = f"""Based on the following clinical trial studies, please answer this question:

Question: {question}

Clinical Trial Data:
{context}

Please provide a comprehensive answer based on the retrieved studies. If you reference specific studies,
include their NCT IDs."""

        # Format messages for Phi-3 chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Generate with local LLM
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=512,  # Reduced to avoid exceeding context length
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=False  # Disable caching to avoid compatibility issues
            )

        # Decode the response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just the assistant's answer (remove the prompt)
        if "<|assistant|>" in full_response:
            answer = full_response.split("<|assistant|>")[-1].strip()
        else:
            # Fallback: try to extract after the prompt
            answer = full_response[len(prompt):].strip()

        return answer, search_results

    def display_results(self, answer: str, search_results: List):
        """
        Display answer and search results in a beautiful format.

        Args:
            answer: LLM's answer
            search_results: Retrieved studies
        """
        # Display answer
        console.print(Panel(
            Markdown(answer),
            title="[bold green]Answer[/bold green]",
            border_style="green"
        ))

        # Display source studies
        console.print("\n")
        table = Table(title="Source Studies", show_header=True, header_style="bold cyan")
        table.add_column("NCT ID", style="cyan", width=15)
        table.add_column("Title", style="white", width=50)
        table.add_column("Status", style="yellow", width=15)
        table.add_column("Score", style="green", width=10)

        for result in search_results:
            payload = result.payload
            table.add_row(
                payload.get('nct_id', 'N/A'),
                payload.get('title', 'N/A')[:50] + "...",
                payload.get('overall_status', 'N/A'),
                f"{result.score:.3f}"
            )

        console.print(table)

    def interactive_mode(self):
        """Run the agent in interactive mode."""
        console.print(Panel(
            "[bold cyan]Clinical Trials RAG Agent[/bold cyan]\n\n"
            "Ask questions about clinical trials and get AI-powered answers.\n"
            "Type 'quit' or 'exit' to end the session.",
            border_style="cyan"
        ))

        while True:
            console.print("\n")
            question = Prompt.ask("[bold yellow]Your question[/bold yellow]")

            if question.lower() in ['quit', 'exit', 'q']:
                console.print("\n[cyan]Thanks for using Clinical Trials Agent! Goodbye![/cyan]")
                break

            if not question.strip():
                continue

            try:
                answer, results = self.answer_question(question)
                self.display_results(answer, results)
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {e}")
                logger.exception("Error processing question")

    def single_query_mode(self, question: str):
        """
        Process a single question and exit.

        Args:
            question: Question to answer
        """
        try:
            answer, results = self.answer_question(question)
            self.display_results(answer, results)
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            logger.exception("Error processing question")
            sys.exit(1)


def main():
    """Main entry point for the app."""
    parser = argparse.ArgumentParser(
        description="Clinical Trials RAG Agent - Ask questions about clinical trials"
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help=f"Directory containing Qdrant database (default: {DEFAULT_DATA_DIR})"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        help="Single question to answer (if not provided, enters interactive mode)"
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of studies to retrieve (default: {DEFAULT_TOP_K})"
    )
    parser.add_argument(
        "--model-cache-dir",
        "-m",
        type=str,
        default=str(DEFAULT_MODEL_CACHE_DIR),
        help=f"Directory to cache downloaded models (default: {DEFAULT_MODEL_CACHE_DIR})"
    )

    args = parser.parse_args()

    # Create agent
    agent = ClinicalTrialsAgent(
        data_dir=args.data_dir,
        model_cache_dir=args.model_cache_dir
    )

    # Run in appropriate mode
    if args.query:
        agent.single_query_mode(args.query)
    else:
        agent.interactive_mode()


if __name__ == "__main__":
    main()
