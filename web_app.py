#!/usr/bin/env python3
"""
Clinical Trials RAG Web Application

A web interface for the Clinical Trials RAG agent using Gradio.
Provides an intuitive UI for querying clinical trial data.

Usage:
    uv run web-app [--data-dir /path/to/data] [--port 7860]
"""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import gradio as gr
import pandas as pd

from app import ClinicalTrialsAgent, DEFAULT_DATA_DIR, DEFAULT_MODEL_CACHE_DIR

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ClinicalTrialsWebApp:
    """Web interface for the Clinical Trials RAG agent."""

    def __init__(self, data_dir: Path, model_cache_dir: Path):
        """
        Initialize the web app.

        Args:
            data_dir: Directory containing Qdrant database
            model_cache_dir: Directory to cache downloaded models
        """
        logger.info("Initializing Clinical Trials Web App...")
        self.agent = ClinicalTrialsAgent(data_dir, model_cache_dir)
        logger.info("Agent initialized successfully!")

    def query(
        self,
        question: str,
        top_k: int = 5,
        status_filter: str = "All"
    ) -> Tuple[str, pd.DataFrame]:
        """
        Process a query and return results.

        Args:
            question: User's question
            top_k: Number of studies to retrieve
            status_filter: Filter by study status

        Returns:
            Tuple of (answer, results_dataframe)
        """
        if not question.strip():
            return "Please enter a question.", pd.DataFrame()

        try:
            # Apply status filter if selected
            filters = None
            if status_filter != "All":
                filters = {"overall_status": status_filter}

            # Get answer from agent
            answer, results = self.agent.answer_question(
                question,
                top_k=top_k,
                filters=filters
            )

            # Convert results to DataFrame for display
            if results:
                df_data = []
                for result in results:
                    payload = result.payload
                    df_data.append({
                        "NCT ID": payload.get('nct_id', 'N/A'),
                        "Title": payload.get('title', 'N/A'),
                        "Status": payload.get('overall_status', 'N/A'),
                        "Conditions": ', '.join(payload.get('conditions', [])[:3]),
                        "Phases": ', '.join(payload.get('phases', [])),
                        "Enrollment": payload.get('enrollment', 'N/A'),
                        "Relevance": f"{result.score:.3f}"
                    })
                df = pd.DataFrame(df_data)
            else:
                df = pd.DataFrame()

            return answer, df

        except Exception as e:
            logger.exception("Error processing query")
            return f"Error: {str(e)}", pd.DataFrame()

    def create_interface(self) -> gr.Blocks:
        """
        Create the Gradio interface.

        Returns:
            Gradio Blocks interface
        """
        with gr.Blocks(
            title="Clinical Trials RAG Agent",
            theme=gr.themes.Soft()
        ) as interface:
            gr.Markdown(
                """
                # 🔬 Clinical Trials RAG Agent

                Ask questions about clinical trials and get AI-powered answers using semantic search and local LLM (Phi-3).

                **Example questions:**
                - What are the latest immunotherapy trials for lung cancer?
                - Show me recruiting studies for diabetes
                - Which phase 3 trials have the most enrollment?
                """
            )

            with gr.Row():
                with gr.Column(scale=3):
                    question_input = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask anything about clinical trials...",
                        lines=3
                    )

                with gr.Column(scale=1):
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=5,
                        step=1,
                        label="Number of Studies to Retrieve",
                        info="More studies provide broader context"
                    )

                    status_filter = gr.Dropdown(
                        choices=[
                            "All",
                            "RECRUITING",
                            "ACTIVE_NOT_RECRUITING",
                            "COMPLETED",
                            "TERMINATED",
                            "SUSPENDED",
                            "WITHDRAWN"
                        ],
                        value="All",
                        label="Filter by Status",
                        info="Optional: filter studies by status"
                    )

            submit_btn = gr.Button("🔍 Search", variant="primary", size="lg")

            gr.Markdown("---")

            with gr.Row():
                with gr.Column():
                    answer_output = gr.Markdown(
                        label="Answer",
                        value="*Your answer will appear here...*"
                    )

            with gr.Row():
                with gr.Column():
                    results_output = gr.Dataframe(
                        label="Source Studies",
                        wrap=True,
                        interactive=False
                    )

            # Examples
            gr.Examples(
                examples=[
                    ["What types of cancer are being studied?", 5, "All"],
                    ["What are recruiting trials for heart disease?", 5, "RECRUITING"],
                    ["Which completed trials studied COVID-19?", 10, "COMPLETED"],
                    ["What interventions are being tested for diabetes?", 5, "All"],
                    ["Show me phase 3 cancer immunotherapy trials", 5, "All"]
                ],
                inputs=[question_input, top_k_slider, status_filter]
            )

            # Connect the button
            submit_btn.click(
                fn=self.query,
                inputs=[question_input, top_k_slider, status_filter],
                outputs=[answer_output, results_output]
            )

            # Also trigger on Enter key
            question_input.submit(
                fn=self.query,
                inputs=[question_input, top_k_slider, status_filter],
                outputs=[answer_output, results_output]
            )

            gr.Markdown(
                """
                ---
                **About:** This application uses Qdrant vector database for semantic search
                and Microsoft Phi-3 (local LLM) for answer generation. All processing happens
                locally without external API calls.
                """
            )

        return interface

    def launch(self, port: int = 7860, share: bool = False):
        """
        Launch the web application.

        Args:
            port: Port to run the server on
            share: Whether to create a public link
        """
        interface = self.create_interface()
        interface.launch(
            server_port=port,
            share=share,
            show_error=True
        )


def main():
    """Main entry point for the web app."""
    parser = argparse.ArgumentParser(
        description="Clinical Trials RAG Web Application"
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help=f"Directory containing Qdrant database (default: {DEFAULT_DATA_DIR})"
    )
    parser.add_argument(
        "--model-cache-dir",
        "-m",
        type=str,
        default=str(DEFAULT_MODEL_CACHE_DIR),
        help=f"Directory to cache downloaded models (default: {DEFAULT_MODEL_CACHE_DIR})"
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=7860,
        help="Port to run the server on (default: 7860)"
    )
    parser.add_argument(
        "--share",
        "-s",
        action="store_true",
        help="Create a public share link"
    )

    args = parser.parse_args()

    # Create and launch the app
    web_app = ClinicalTrialsWebApp(
        data_dir=Path(args.data_dir),
        model_cache_dir=Path(args.model_cache_dir)
    )

    logger.info(f"Launching web app on port {args.port}...")
    web_app.launch(port=args.port, share=args.share)


if __name__ == "__main__":
    main()
