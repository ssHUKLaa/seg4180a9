#!/usr/bin/env python3
"""
Generate a personalized dinner recipe with a local LLM (Ollama).

Features:
- Collects user allergies and dietary preferences.
- Builds a long f-string prompt with instruction-based, example-based,
  and chain-of-thought style guidance.
- Sends one query to a local LLM through Ollama's HTTP API.
- Saves the full prompt/response pair to a timestamped .txt file.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
from urllib import error, request


def parse_comma_list(value: str) -> List[str]:
    """Parse a comma-separated string into a cleaned list."""
    if not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def to_pretty_list(items: List[str], default_text: str = "None") -> str:
    """Convert a list into a readable comma-separated string."""
    return ", ".join(items) if items else default_text


def build_prompt(
    allergy_list: List[str],
    dietary_preferences: List[str],
    disliked_ingredients: List[str],
    cuisine_preference: str,
) -> str:
    """Build the long f-string prompt template with injected user details."""

    allergies_text = to_pretty_list(allergy_list, "No stated allergies")
    preferences_text = to_pretty_list(dietary_preferences, "No specific diet requested")
    dislikes_text = to_pretty_list(disliked_ingredients, "No dislikes provided")
    cuisine_text = cuisine_preference.strip() or "Any cuisine"

    prompt = f"""
You are a professional home-chef assistant that creates safe, practical, and delicious dinner recipes.

# USER PROFILE (INJECTED)
- Allergies: {allergies_text}
- Dietary preferences: {preferences_text}
- Disliked ingredients: {dislikes_text}
- Preferred cuisine: {cuisine_text}

# TASK
Create ONE personalized dinner recipe that is aligned with the user profile.
The recipe must be feasible for a home cook and should serve 2-4 people.

# INSTRUCTION-BASED RULES (HARD CONSTRAINTS)
1. Never include ingredients that conflict with the listed allergies.
2. Respect every dietary preference (for example vegetarian, vegan, keto, gluten-free).
3. Avoid all listed disliked ingredients.
4. If constraints conflict, prioritize allergy safety first, then dietary preferences.
5. Use commonly available ingredients and realistic cooking steps.
6. Keep the full recipe concise and well-structured.
7. Output only the required sections shown in "OUTPUT FORMAT".

# EXAMPLE-BASED GUIDANCE
Example input profile:
- Allergies: peanuts, shellfish
- Dietary preferences: vegetarian, gluten-free
- Disliked ingredients: mushrooms
- Preferred cuisine: Mediterranean

Example style of output (structure only, not content to copy):
Recipe Name: Lemon Herb Chickpea Rice Bowl
Ingredients:
- ingredient 1
- ingredient 2
Instructions:
1. Step one...
2. Step two...
Safety Check:
- Confirm no peanuts, shellfish, or gluten sources.
- Confirm vegetarian compliance.

# CHAIN-OF-THOUGHT GUIDANCE
Think step-by-step internally before writing the final answer:
- Step A: Identify constraints from allergies, preferences, and dislikes.
- Step B: Draft a candidate ingredient list and remove risky items.
- Step C: Verify dietary compliance and practical cooking flow.
- Step D: Produce final structured recipe.
Do NOT reveal private reasoning. Only return the final answer format.

# OUTPUT FORMAT
Recipe Name: <name>
Ingredients:
- <ingredient 1>
- <ingredient 2>
- ...
Instructions:
1. <step 1>
2. <step 2>
3. ...
Safety Check:
- <brief verification line 1>
- <brief verification line 2>
""".strip()

    return prompt


def resolve_ollama_command() -> str | None:
    """Find the Ollama executable from PATH or common Windows install locations."""
    in_path = shutil.which("ollama")
    if in_path:
        return in_path

    if platform.system().lower() != "windows":
        return None

    local_appdata = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", "")
    candidates = [
        str(Path(local_appdata) / "Programs" / "Ollama" / "ollama.exe"),
        str(Path(program_files) / "Ollama" / "ollama.exe"),
    ]

    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate

    return None


def try_start_ollama() -> bool:
    """Attempt to start local Ollama process and wait briefly for startup."""
    ollama_cmd = resolve_ollama_command()
    if not ollama_cmd:
        return False

    try:
        subprocess.Popen([ollama_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False

    time.sleep(3)
    return True


def try_pull_model(model: str) -> bool:
    """Attempt to pull a missing model locally and report success/failure."""
    ollama_cmd = resolve_ollama_command()
    if not ollama_cmd:
        return False

    try:
        subprocess.run([ollama_cmd, "pull", model], check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def query_ollama(prompt: str, model: str = "llama3.2:3b") -> str:
    """Send prompt to local Ollama API and return model response text."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
        },
    }

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    req = request.Request(url, data=body, headers=headers, method="POST")

    def do_request(timeout_seconds: int = 300) -> str:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
            return data.get("response", "").strip() or "[No response text returned by model.]"

    try:
        return do_request()
    except error.HTTPError as exc:
        try:
            raw_error = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw_error = ""

        # Ollama commonly returns HTTP 404 with a message when the model is missing.
        if exc.code == 404 and "not found" in raw_error.lower() and "model" in raw_error.lower():
            if try_pull_model(model):
                try:
                    return do_request()
                except error.URLError:
                    pass

            raise RuntimeError(
                f"Model '{model}' is not available locally. "
                "Run setup_ollama.py or manually run 'ollama pull <model>' and try again."
            ) from exc

        raise RuntimeError(
            f"Ollama API error (HTTP {exc.code}). Response: {raw_error or exc.reason}"
        ) from exc
    except error.URLError as exc:
        # If Ollama is installed but not running, try one local startup + retry.
        if try_start_ollama():
            try:
                return do_request()
            except error.URLError:
                pass

        raise RuntimeError(
            "Could not reach Ollama at http://localhost:11434. "
            "Make sure Ollama is installed/running and the model is pulled. "
            "If you just installed Ollama, restart terminal and try again."
        ) from exc
    except TimeoutError as exc:
        # First local generations can be slow on CPU-only systems, so retry once with extra time.
        try:
            return do_request(timeout_seconds=600)
        except TimeoutError:
            pass

        raise RuntimeError(
            "Ollama request timed out while generating a response. "
            "This can happen on first run or slower hardware. "
            "Try a smaller model, shorten the prompt, or retry after model warm-up."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Received a non-JSON response from Ollama.") from exc


def save_prompt_response(prompt: str, response: str, output_dir: str = "outputs") -> Path:
    """Save prompt and response to a timestamped .txt file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"recipe_prompt_response_{timestamp}.txt"

    content = (
        "=== GENERATED PROMPT ===\n"
        f"{prompt}\n\n"
        "=== LLM RESPONSE ===\n"
        f"{response}\n"
    )

    out_file.write_text(content, encoding="utf-8")
    return out_file


def collect_inputs() -> Tuple[List[str], List[str], List[str], str, str]:
    """Read user profile inputs from terminal."""
    print("Enter your profile for a personalized dinner recipe.")

    allergies = parse_comma_list(
        input("Allergies (comma-separated, e.g., tree nuts, shellfish): ")
    )
    preferences = parse_comma_list(
        input("Dietary preferences (e.g., vegetarian, gluten-free): ")
    )
    dislikes = parse_comma_list(
        input("Disliked ingredients (optional): ")
    )
    cuisine = input("Preferred cuisine (optional, e.g., Indian, Mexican): ").strip()

    model = input("Ollama model name [default: llama3.2:3b]: ").strip() or "llama3.2:3b"

    return allergies, preferences, dislikes, cuisine, model


def main() -> None:
    allergies, preferences, dislikes, cuisine, model = collect_inputs()

    prompt = build_prompt(
        allergy_list=allergies,
        dietary_preferences=preferences,
        disliked_ingredients=dislikes,
        cuisine_preference=cuisine,
    )

    print("\nGenerating recipe...\n")
    response = query_ollama(prompt=prompt, model=model)

    print(response)

    output_file = save_prompt_response(prompt, response)
    print(f"\nSaved prompt + response to: {output_file}")


if __name__ == "__main__":
    main()
