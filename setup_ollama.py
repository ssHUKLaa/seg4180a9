#!/usr/bin/env python3
"""
Install (if needed) and prepare Ollama model for local recipe generation.

Windows behavior:
- Checks for `ollama` command.
- If missing, tries installing with `winget install -e --id Ollama.Ollama`.
- Starts Ollama app and pulls the selected model.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time


def run_command(command: list[str], description: str) -> None:
    """Run a shell command and raise on failure."""
    print(f"[INFO] {description}: {' '.join(command)}")
    subprocess.run(command, check=True)


def ollama_exists() -> bool:
    """Return True if ollama command is available in PATH."""
    return shutil.which("ollama") is not None


def resolve_ollama_command() -> str | None:
    """Return executable path for Ollama, including common Windows install paths."""
    in_path = shutil.which("ollama")
    if in_path:
        return in_path

    if platform.system().lower() != "windows":
        return None

    candidates = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""), "Ollama", "ollama.exe"),
    ]

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    return None


def ensure_ollama_installed_windows() -> None:
    """Install Ollama on Windows via winget if not present."""
    if ollama_exists():
        print("[INFO] Ollama is already installed.")
        return

    if shutil.which("winget") is None:
        raise RuntimeError(
            "Ollama is not installed and winget is unavailable. "
            "Install Ollama manually from https://ollama.com/download/windows"
        )

    run_command(
        ["winget", "install", "-e", "--id", "Ollama.Ollama"],
        "Installing Ollama via winget",
    )


def start_ollama_windows(ollama_cmd: str) -> None:
    """Start Ollama process on Windows."""
    try:
        subprocess.Popen([ollama_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("[INFO] Started Ollama process.")
    except OSError:
        print("[WARN] Could not start Ollama process automatically. Continuing...")

    # Give Ollama a brief moment to initialize local API endpoint.
    time.sleep(3)


def pull_model(ollama_cmd: str, model: str) -> None:
    """Pull the selected Ollama model."""
    run_command([ollama_cmd, "pull", model], f"Pulling model '{model}'")


def main() -> int:
    parser = argparse.ArgumentParser(description="Install/configure Ollama and pull a model.")
    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Ollama model to pull (default: llama3.2:3b)",
    )
    args = parser.parse_args()

    os_name = platform.system().lower()

    try:
        if os_name == "windows":
            ensure_ollama_installed_windows()
            ollama_cmd = resolve_ollama_command()
            if not ollama_cmd:
                raise RuntimeError(
                    "Ollama appears to be installed, but executable was not found. "
                    "Try reopening your terminal and rerunning this script."
                )

            start_ollama_windows(ollama_cmd)
        else:
            ollama_cmd = resolve_ollama_command()
            if not ollama_cmd:
                raise RuntimeError(
                    "Ollama not found. Install it first from https://ollama.com/download "
                    "or your package manager, then rerun this script."
                )

        pull_model(ollama_cmd, args.model)
    except subprocess.CalledProcessError as exc:
        print(f"[ERROR] Command failed with exit code {exc.returncode}")
        return 1
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("[INFO] Setup complete. You can now run: python recipe_generator.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
