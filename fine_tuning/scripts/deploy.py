import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

import subprocess
from config import MLX_BASE_MODEL_NAME, MLX_ADAPTER_PATH, MLX_FT_MODEL_NAME

# DEPLOYMENT TO OLLAMA

# Prequisites:
# Install llama.cpp from 'git clone https://github.com/ggerganov/llama.cpp.git' and install requirements.txt in this repo
# Required transformers==5.2.0, the transformers version in requirements.txt is outdated! run 'pip install transformers==5.2.0' to update
# Start Ollama 

def run_deployment():
    fuse_cmd = [
        "python", "-m", "mlx_lm", "fuse",
        "--model", MLX_BASE_MODEL_NAME,
        "--adapter-path", MLX_ADAPTER_PATH,
        "--save-path", f"models/{MLX_FT_MODEL_NAME}",
        "--dequantize"
    ]
    subprocess.run(fuse_cmd)

    convert_cmd = [
        "python", "convert_hf_to_gguf.py", f"../models/{MLX_FT_MODEL_NAME}",
        "--outfile", f"../models/{MLX_FT_MODEL_NAME}.gguf",
        "--outtype", "q8_0"
    ]
    result = subprocess.run(convert_cmd, cwd="llama.cpp", check=True)
    if result.returncode != 0:
        return

    with open("models/Modelfile", "w") as f:
        f.write(f"FROM ./{MLX_FT_MODEL_NAME}.gguf")

    run_ollama_cmd = [
        "ollama", "create", MLX_FT_MODEL_NAME, "-f", "models/Modelfile"
    ]
    subprocess.run(run_ollama_cmd)

if __name__ == "__main__":
    run_deployment()