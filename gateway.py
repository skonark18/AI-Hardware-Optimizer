cat << 'EOF' > gateway.py
import subprocess
import time
import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from allocater import allocate

app = FastAPI(title="Hardware-Aware AI Gateway")

class ChatRequest(BaseModel):
    prompt: str
    model_name: str = "Qwen2.5-7B"

server_process = None
IS_DOCKER = os.path.exists("/.dockerenv")

if IS_DOCKER:
    LLAMA_SERVER_PATH = "llama-server"
    MODEL_BASE_DIR = "/app/models"
else:
    LLAMA_SERVER_PATH = "/home/skonark20/llama.cpp/build/bin/llama-server"
    MODEL_BASE_DIR = "/home/skonark20/llama.cpp/models"

def start_hardware_server(model_name):
    global server_process
    settings = allocate(model_name)
    model_path = os.path.join(MODEL_BASE_DIR, "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
    
    command = [
        LLAMA_SERVER_PATH,
        "-m", model_path,
        "-ngl", str(settings["gpu_layers"]),
        "-t", str(settings["threads"]),
        "-c", str(settings["context"]),
        "-b", str(settings["batch"]),
        "--port", "8080"
    ]
    
    if settings.get("flash_attention"):
        command.append("-fa")
    if not settings.get("memory_mapping"):
        command.append("--no-mmap")
        
    print(f"[GATEWAY] Spinning up engine via: {' '.join(command)}")
    server_process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)

@app.post("/v1/chat/completions")
async def generate_chat(request: ChatRequest):
    global server_process
    if server_process is None or server_process.poll() is not None:
        start_hardware_server(request.model_name)
        
    payload = {"prompt": request.prompt, "n_predict": 128}
    
    try:
        response = requests.post("http://127.0.0.1:8080/completion", json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Inference Engine Error: {str(e)}")
EOF