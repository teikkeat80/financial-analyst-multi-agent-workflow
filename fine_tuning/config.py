import os

# LLM Models
HF_BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MLX_BASE_MODEL_NAME = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
MLX_FT_MODEL_NAME = "mlx_CFA_llama3"
HF_FT_MODEL_NAME = "hf_CFA_llama3"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MLX_ADAPTER_PATH = os.path.join(BASE_DIR, "models", f"{MLX_FT_MODEL_NAME}_8b_lora")
HF_MODEL_FINAL_PATH = os.path.join(BASE_DIR, "models", f"{HF_FT_MODEL_NAME}_8b_lora")
HF_CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", f"{HF_FT_MODEL_NAME}_8b_lora_checkpoint")
DATA_PATH = os.path.join(BASE_DIR, "data", "data.jsonl")

# Create necessary directories if they don't exist
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
os.makedirs(os.path.dirname(os.path.join(BASE_DIR, "models")), exist_ok=True)