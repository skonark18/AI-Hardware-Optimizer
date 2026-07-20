import subprocess
from allocater import allocate


# ---------------------------------------
# Model Path
# ---------------------------------------

MODEL_PATH = "/home/skonark20/llama.cpp/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"

LLAMA_CLI = "/home/skonark20/llama.cpp/build/bin/llama-cli"


# ---------------------------------------
# Build Command
# ---------------------------------------

def build_command(model_path, settings):

    command = [
        LLAMA_CLI,
        "-m", model_path,
        "-ngl", str(settings["gpu_layers"]),
        "-t", str(settings["threads"]),
        "-c", str(settings["context"]),
        "-b", str(settings["batch"]),
        "-cnv"  # Keeps the terminal session interactive
    ]

    if settings.get("flash_attention"):
        command.append("-fa")

    # llama.cpp uses mmap by default. 
    # Only pass the flag if we specifically want to disable it.
    if not settings.get("memory_mapping"):
        command.append("--no-mmap")

    return command


# ---------------------------------------
# Launch Model
# ---------------------------------------

def launch(command):

    print("\nLaunching Model...\n")
    
    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        print("\n\nSession terminated by user.")
    except subprocess.CalledProcessError as e:
        print(f"\nEngine crashed with exit code {e.returncode}.")


# ---------------------------------------
# Main Launcher
# ---------------------------------------

def main():

    print("Allocating Resources...\n")

    settings = allocate("Qwen2.5-7B")

    print(settings)

    command = build_command(MODEL_PATH, settings)

    print("\nCommand to Execute:\n")

    print(" ".join(command))

    launch(command)


# ---------------------------------------
# Entry Point
# ---------------------------------------

if __name__ == "__main__":
    main()