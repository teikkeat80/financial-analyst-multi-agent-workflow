from google import genai
import time
import json
from pydantic import BaseModel, Field
from typing import List
import sys
import os
from dotenv import load_dotenv, find_dotenv

# Imports and run in data directory
file_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.abspath(os.path.join(file_dir, "../../data"))
os.makedirs(data_dir, exist_ok=True)
os.chdir(data_dir)

sys.path.append(os.path.abspath(os.path.join(file_dir, "../../")))

import config as cfg
from utils import process_toc, get_chunk, load_state, save_state

# Load dotenv
load_dotenv(find_dotenv())

# Initialize Gemini client
client = genai.Client()
gemini_model = "gemini-2.5-flash"

# Configure relative paths
CONTENT_DIR = "processed/content/"
TOC_DIR = "processed/toc/"

# Output Schemas
class Message(BaseModel):
    role: str = Field(..., description="Role of the speaker: 'system', 'user', or 'assistant'")
    content: str = Field(..., description="The content of the message.")

class FineTuningExample(BaseModel):
    messages: List[Message] = Field(..., description="A list of messages forming a conversation.")

class DatasetBatch(BaseModel):
    examples: List[FineTuningExample] = Field(..., description="A list of generated fine-tuning examples.")

# Generation Function
def generate(pdf_chunk_path, metadata, max_examples=10):
    
    # Upload chunk file
    sample_file = client.files.upload(file=pdf_chunk_path, config={"display_name": "CFA_Chunk"})
    while sample_file.state.name == "PROCESSING":
        time.sleep(1)
        sample_file = client.files.get(name=sample_file.name)

    # Design generator prompt
    prompt = f"""
    You are an expert Synthetic Data Generator for Financial AI.

    **Context:**
    We are fine-tuning a local LLM to act as a 'Senior Financial Analyst' with a Chartered Financial Analyst (CFA) title.
    This senior analyst will take queries from a user persona, and provide detailed explanations, step-by-step analytical frameworks (for a Python Developer Agent to implement), data interpretations, and investment insights etc., all based on CFA Institute guidelines and best practices.

    **Input Material:**
    The attached PDF "CFA_Chunk" contains CFA Level 1 content on the topic: {metadata["title"]}, 
    which falls under the parent section(s): {metadata["parent"]}

    **Task:**
    Generate {max(2, min(max_examples, (metadata["to"] - metadata["from"]) + 1))} (MAX {max_examples}) distinct training examples based STRICTLY on the attached PDF content.

    **Format Requirements:**
    Each example must follow the OpenAI Messages format:
    1. **System Message:** Define the generic persona: "You are a Senior CFA Analyst. Your responsibility is to interpret and handle user query about various topics in finance"
        and the persona responsibility details as relevant as the example generated (align with user message and assistant message), for example (continued from the generic persona statement):
        - "You should explain the financial concept in detail, using CFA definitions and CFA Institute guidelines where applicable."
        - "You must provide a step-by-step, structured analytical framework/modelling approaches for a 'Python Developer Agent' to execute. Do not write code."
        - "You have to interpret and extract important information from any financial data, including news, statements, or reports, if provided."
        - "Your responsibility is to provide investment insights with reasoning and strategic recommendations, if asked."

    2. **User Message:** A realistic query from a junior analyst, a client, a stakeholder, or a senior manager,  might ask for example:
       - "How do I calculate X given this balance sheet?"
       - "What does this news imply for inventory valuation?"
       - "Explain Time Value of Money."
       - "How to build a discounted cash flow (DCF) model?"
       - "What are the key considerations for portfolio diversification?"
       - "What are the steps to perform a fundamental analysis of a stock?"
       - "What are the risk metrics used to measure portfolio X and how to calculate these metrics?"
    
    3. **Assistant Message:** The response must:
        - Explain the financial concept using CFA definitions and proper reasoning.
        - Consistent with guidelines, principles, best practices etc. (e.g. accounting frameworks, CFA ethical guidelines)

       If applicable, the response must also:
        - Provide a step-by-step logic framework for the coder (e.g., "Step 1: Extract X column...", "Step 2: Apply formula Y...").
        - Provide calculation formulas.

       If relevant and given examples/data, the response should also include:
        - Describe where to extract the inputs for the analytical framework. If required and provided with data, extract those necessary inputs.
        - Interpret the data or results and provide investment insights or recommendations.
        - Provide rigorous analysis about market and economy conditions.

       The response must NOT:
        - Write any code (unless it is used for writing mathematical formulas).
    """

    response = client.models.generate_content(
        model=gemini_model,
        contents=[sample_file, prompt],
        config={
            "response_mime_type": "application/json",
            "response_json_schema": DatasetBatch.model_json_schema(),
        }
    )
    
    client.files.delete(name=sample_file.name)
    
    return json.loads(response.text)

# Main execution logic
if __name__ == "__main__":

    # Load TOC
    toc_files = sorted([f for f in os.listdir(TOC_DIR) if f.endswith(".csv")]) 
    
    state = load_state()
    with open(cfg.DATA_PATH, "a", encoding="utf-8") as output_file:
        
        for toc_file in toc_files:
            print(f"Processing file: {toc_file}")
            chunk_df = process_toc(os.path.join(TOC_DIR, toc_file))
            # Check state
            last_processed_idx = state.get(toc_file, -1)

            for idx, row in chunk_df.iterrows():
                if idx <= last_processed_idx:    # Skip already processed
                    continue

                metadata = {
                    "title": row["section title"],
                    "parent": row["parent"],
                    "from": int(row["from page"]),
                    "to": int(row["to page"])
                }

                chunk = get_chunk(
                    os.path.join(CONTENT_DIR, toc_file.replace(".csv", ".pdf")), 
                    metadata["from"], 
                    metadata["to"]
                )

                try:                  
                    examples_batch = generate(client, chunk, metadata)
                    print(f"Generated {len(examples_batch["examples"])} examples.")
                    
                    for example in examples_batch["examples"]:
                        output_file.write(json.dumps(example) + "\n")
                        output_file.flush()

                    state[toc_file] = idx
                    save_state(state)
                    time.sleep(5)

                except Exception as e:
                    print(f"Error processing file - {toc_file}, row - {idx}: {e}")