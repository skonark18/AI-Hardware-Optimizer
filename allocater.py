import re
import os
from detect import get_hardware_info

# ---------------------------------------
# Helper: Parse Parameter Size from Name
# ---------------------------------------
def _parse_params_from_name(model_name):
    """Extracts parameter count (e.g., '7B', '3B') from a model string."""
    match = re.search(r'(\d+(?:\.\d+)?)[Bb]', model_name)
    if match:
        return float(match.group(1))
    return 7.0  # Default fallback if parsing fails

# ---------------------------------------
# Estimate model requirements
# ---------------------------------------
def estimate_model_requirements(model_name):
    """
    Estimates memory requirements assuming a standard 4-bit (Q4_K_M) 
    quantization baseline.
    """
    params = _parse_params_from_name(model_name)
    
    # 1. Estimate Base Weights Size (Q4 uses ~0.55 GB per billion parameters)
    weight_size_gb = params * 0.55
    
    # 2. Context Window memory baseline scaling factor
    # For a 7B model, a 4096 context window takes roughly 0.5 GB to 1.0 GB of VRAM
    recommended_context = 4096 if params <= 8.0 else 2048
    kv_cache_estimate_gb = (params * 0.02) * (recommended_context / 1024)

    requirements = {
        "model": model_name,
        "param_count_b": params,
        "weight_size_gb": round(weight_size_gb, 2),
        "required_vram": round(weight_size_gb + kv_cache_estimate_gb + 0.5, 2), # including runtime context overhead
        "required_ram": round(weight_size_gb + 2.0, 2), # RAM fallback requirement
        "recommended_context": recommended_context
    }

    return requirements


# ---------------------------------------
# Allocate GPU Layers
# ---------------------------------------
def choose_gpu_layers(hardware, requirements):
    """
    Decides how many layers should be offloaded to the GPU (-ngl).
    A standard LLM typically has between 28 and 32 layers.
    """
    if not hardware.get("gpu_available", True):
        return 0

    # Retrieve memory constraints (Assuming get_hardware_info provides free_vram_gb)
    # Fallback to total VRAM minus a 1.5GB OS/WSL safety buffer if free_vram isn't explicitly tracked
    free_vram = hardware.get("free_vram_gb", hardware.get("total_vram_gb", 8.0) - 1.5)
    
    total_model_layers = 32 if requirements["param_count_b"] <= 8.0 else 40
    needed_vram = requirements["required_vram"]

    if free_vram >= needed_vram:
        # Fits completely in VRAM
        return total_model_layers
    elif free_vram <= 1.0:
        # VRAM severely starved, run fully on CPU
        return 0
    else:
        # Partial offloading calculation
        usable_ratio = (free_vram - 0.5) / requirements["weight_size_gb"]
        gpu_layers = int(total_model_layers * min(max(usable_ratio, 0.0), 1.0))
        return gpu_layers


# ---------------------------------------
# Allocate Threads
# ---------------------------------------
def choose_threads(hardware):
    """
    Decides the optimal CPU thread count for llama.cpp execution.
    For local inference, the sweet spot matches physical cores rather than 
    logical threads to prevent cache contention.
    """
    total_threads = hardware.get("cpu_threads", 16)
    
    # Assume standard hyperthreaded laptop CPU: physical cores = threads / 2
    physical_cores = max(1, total_threads // 2)
    
    # llama.cpp performace scales poorly beyond 8 threads on consumer architectures
    return min(8, physical_cores)


# ---------------------------------------
# Allocate Context Size
# ---------------------------------------
def choose_context(hardware, requirements):
    """
    Dynamically sizes context length based on hardware headroom.
    """
    free_vram = hardware.get("free_vram_gb", hardware.get("total_vram_gb", 8.0) - 1.5)
    
    # If the model fits safely with headroom, use the recommended context window
    if free_vram > requirements["required_vram"]:
        return requirements["recommended_context"]
    
    # If VRAM is constrained, down-scale context gracefully to preserve stability
    return 2048


# ---------------------------------------
# Batch Size
# ---------------------------------------
def choose_batch_size(hardware):
    """
    Decides optimal batch size (-b) for prompt processing.
    """
    # 512 is the universal optimal default for modern CUDA hardware acceleration
    if hardware.get("gpu_available", True):
        return 512
    return 256  # Smaller fallback chunk size for CPU-only inference


# ---------------------------------------
# Flash Attention
# ---------------------------------------
def use_flash_attention(hardware):
    """
    Decides whether flash attention should be enabled (-fa).
    RTX 5060 architectures natively benefit from accelerated memory throughput.
    """
    return True if hardware.get("gpu_available", True) else False


# ---------------------------------------
# Memory Mapping
# ---------------------------------------
def use_memory_mapping(hardware):
    """
    Decides whether memory mapping (mmap) should be enabled.
    """
    # Keep True; allows the OS to load weights dynamically and handles memory allocations gracefully
    return True


# ---------------------------------------
# Main Allocation Function
# ---------------------------------------
def allocate(model_name):
    hardware = get_hardware_info()
    requirements = estimate_model_requirements(model_name)

    allocation = {
        "gpu_layers": choose_gpu_layers(hardware, requirements),
        "threads": choose_threads(hardware),
        "context": choose_context(hardware, requirements),
        "batch": choose_batch_size(hardware),
        "flash_attention": use_flash_attention(hardware),
        "memory_mapping": use_memory_mapping(hardware)
    }

    return allocation


# ---------------------------------------
# Test
# ---------------------------------------
if __name__ == "__main__":
    settings = allocate("Qwen2.5-7B")
    print("\n🚀 --- Calculated Optimization Settings ---")
    for key, val in settings.items():
        print(f"{key.upper()}: {val}")