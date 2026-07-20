import psutil
import cpuinfo
from pynvml import *

def get_hardware_info():
    """
    Safely retrieves CPU, RAM, and GPU metrics.
    Designed for production: non-blocking and failure-resistant.
    """
    info = cpuinfo.get_cpu_info()
    ram = psutil.virtual_memory()

    # 1. Base Hardware Dictionary (CPU & RAM)
    # Aligning keys with what allocater.py explicitly expects
    hardware = {
        "cpu": info.get("brand_raw", "Unknown CPU"),
        "cpu_threads": psutil.cpu_count(logical=True) or 16,
        "cpu_cores": psutil.cpu_count(logical=False) or 8,
        
        # interval=None calculates delta since the last call instantly, 
        # avoiding application lockups.
        "cpu_usage": psutil.cpu_percent(interval=None),
        
        "ram_total_gb": round(ram.total / (1024**3), 2),
        "ram_used_gb": round(ram.used / (1024**3), 2),
        
        # GPU Defaults (Fallback if driver crashes/missing)
        "gpu_available": False,
        "gpu_name": "None",
        "total_vram_gb": 0.0,
        "used_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "gpu_usage": 0
    }

    # 2. GPU Detection (Wrapped for fault tolerance)
    try:
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)
        
        # nvmlDeviceGetName occasionally returns bytes in WSL/Linux. 
        # This safely forces it to a standard Python string.
        raw_name = nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode('utf-8') if isinstance(raw_name, bytes) else raw_name
        
        memory = nvmlDeviceGetMemoryInfo(handle)
        
        # Safely extract utilization, defaulting to 0 if the GPU is in a sleep state
        try:
            util = nvmlDeviceGetUtilizationRates(handle)
            gpu_usage = util.gpu
        except NVMLError:
            gpu_usage = 0
        
        hardware.update({
            "gpu_available": True,
            "gpu_name": gpu_name,
            "total_vram_gb": round(memory.total / (1024**3), 2),
            "used_vram_gb": round(memory.used / (1024**3), 2),
            "free_vram_gb": round(memory.free / (1024**3), 2),
            "gpu_usage": gpu_usage
        })
        
        nvmlShutdown()
        
    except NVMLError:
        # Silent failure allows the script to return the CPU-only dictionary
        pass
    except Exception:
        # Catch-all for unexpected OS-level driver disconnects
        pass

    return hardware

if __name__=="__main__":
    hardware = get_hardware_info()
    
    print("\n🚀 --- Hardware Probe Results ---")
    for key, value in hardware.items():
        # Cleanly align output for readability
        print(f"{key.ljust(15).upper()}: {value}")
    print("-" * 32 + "\n")