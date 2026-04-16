# Financial Analyst Agent AI Project

## Project Summary
This project showcase a multi-agent system designed to perform professional grade financial analysis leveraging technologies such as LangGraph, Retrieval-Augmented Generation (RAG), customised MCP servers, dynamic code execution, and domain-specific fine-tuned LLMs.

## Architecture

The system operates as a stateful graph where specialized agents collaborate:

1.  **Consultant Agent**: Uses a Qlora fine-tuned Llama 3 to interpret complex financial queries. The PEFT model was fine-tuned using messages crafted from CFA learning materials.
2.  **Planner Agent**: Devises a multi-step execution plan, determining the data requirements and code execution frameworks.
3.  **Data Researcher Agent**: Interface for multiple customised data retrieval MCP servers, including the SEC filings pgvector database (via RAG) and web searching capabilities via DDGS's library.
4.  **Coder Agent**: Utilizes smolagents's CodeAgent within a dockerized container to perform quantitative analysis (build and execute Python scripts).
5.  **Validator Agent**: Performs a cross-check of retrieved data against the initial plan to ensure accuracy.
6.  **Analyst Agent**: Synthesizes all findings using the initial fine-tuned LLM to deliver a final report.

[Image here]

## Tech Stack

-   **Workflow Orchestration:** LangGraph, Pydantic AI.
-   **Fine-Tuning:** QLoRA via HuggingFace TRL (for Windows) & MLX (for macOS).
-   **Database and data versioning:** PostgreSQL with `pgvector`, DVC.
-   **Infrastructure:** Docker, Ollama

## Running Instructions

### Prerequisites
- Docker
- Python 3.13+
- MLX/CUDA-compatible hardware for fine-tuning and inferences