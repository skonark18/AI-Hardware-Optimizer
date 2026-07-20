import csv
import time
import psutil
from pynvml import *

# -----------------------------
# Benchmark Configuration
# -----------------------------

OUTPUT_FILE = "results/benchmark.csv"
INTERVAL = 1          # seconds
DURATION = 60         # total benchmark time (seconds)


# -----------------------------
# Initialize NVML (GPU Tracking)
# -----------------------------

try:
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    gpu_name = nvmlDeviceGetName(handle)
    print(f"[SYSTEM] NVML Initialized successfully for: {gpu_name}")
except NVMLError as e:
    print(f"[ERROR] Failed to initialize NVML: {e}")
    print("Ensure your NVIDIA drivers are active within WSL.")
    exit(1)


# -----------------------------
# Create CSV File & Profile Loop
# -----------------------------

# Ensure the results folder exists
import os
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

with open(OUTPUT_FILE, "w", newline="") as file:
    writer = csv.writer(file)

    # Write CSV Header row
    writer.writerow([
        "Time(s)",
        "CPU_Usage(%)",
        "RAM_Used(GB)",
        "GPU_Usage(%)",
        "VRAM_Used(GB)",
        "GPU_Temp(C)",
        "GPU_Power(W)"
    ])

    print(f"Benchmark Started (Tracking for {DURATION}s)...")
    print("=" * 80)

    start = time.time()

    while True:
        elapsed = round(time.time() - start, 2)

        if elapsed >= DURATION:
            break

        # -----------------------------
        # CPU Metrics
        # -----------------------------
        # interval=None calculates delta since the last loop iteration
        cpu = psutil.cpu_percent(interval=None)

        # -----------------------------
        # RAM Metrics
        # -----------------------------
        ram = psutil.virtual_memory()
        ram_used = round(ram.used / (1024**3), 2)

        # -----------------------------
        # GPU Infrastructure Metrics (Safe Parsing)
        # -----------------------------
        try:
            util = nvmlDeviceGetUtilizationRates(handle)
            gpu_usage = util.gpu
        except NVMLError:
            gpu_usage = 0

        try:
            memory = nvmlDeviceGetMemoryInfo(handle)
            vram_used = round(memory.used / (1024**3), 2)
        except NVMLError:
            vram_used = 0
            
        try:
            temperature = nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU)
        except NVMLError:
            temperature = 0

        try:
            # nvmlDeviceGetPowerUsage returns milliwatts (mW)
            raw_power = nvmlDeviceGetPowerUsage(handle)
            power = round(raw_power / 1000, 2)
        except NVMLError:
            power = 0

        # -----------------------------
        # Save & Print Row Data
        # -----------------------------
        writer.writerow([
            elapsed,
            cpu,
            ram_used,
            gpu_usage,
            vram_used,
            temperature,
            power
        ])
        
        # Explicitly force data out of memory buffer to SSD so crashes won't lose data
        file.flush() 

        print(
            f"{elapsed:6.2f}s | "
            f"CPU: {cpu:5.1f}% | "
            f"RAM: {ram_used:5.2f}GB | "
            f"GPU: {gpu_usage:3d}% | "
            f"VRAM: {vram_used:5.2f}GB | "
            f"TEMP: {temperature:3d}°C | "
            f"POWER: {power:6.2f}W"
        )

        time.sleep(INTERVAL)

print("=" * 80)
print(f"Benchmark Finished. Raw data exported cleanly to: {OUTPUT_FILE}")

nvmlShutdown()