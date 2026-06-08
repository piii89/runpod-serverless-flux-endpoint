import base64
import json
import os
import time
import random
from pathlib import Path
from typing import Any, Dict

import requests

RUNPOD_API_KEY = "PASTE_YOUR_RUNPOD_API_KEY_HERE"

ENDPOINT_ID = "japj9k4sdeqckb"

RUN_URL = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/run"
STATUS_URL = f"https://api.runpod.ai/v2/{ENDPOINT_ID}/status"

OUTPUT_DIR = Path("./output")
OUTPUT_FILENAME = "runpod_flux_result.jpg"

POLL_INTERVAL_SECONDS = 5
MAX_WAIT_SECONDS = 1800

DEFAULT_INPUT = {
    "prompt": "A cinematic cyberpunk samurai standing in a rainy city at night, neon reflections, dramatic lighting, detailed, sharp focus",
    "width": 512,
    "height": 512,
    "num_inference_steps": 8,
    "guidance_scale": 3.5,
    "max_sequence_length": 512,
    "seed": random.randint(0, 2_147_483_647)
}


def ask(field_name, default, cast=str):
    value = input(f"Enter {field_name}, or leave empty for default {default}:\n> ").strip()

    if not value:
        return default

    try:
        return cast(value)
    except ValueError:
        print(f"Invalid value for {field_name}. Using default {default}.")
        return default

def get_headers() -> Dict[str, str]:
    api_key = RUNPOD_API_KEY.strip()

    if not api_key or api_key == "PASTE_YOUR_RUNPOD_API_KEY_HERE":
        raise RuntimeError("Please add your RunPod API key to RUNPOD_API_KEY in request.py.")

    return {
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }


def get_unique_output_path(output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / filename

    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    counter = 1

    while True:
        candidate = output_dir / f"{stem} ({counter}){suffix}"

        if not candidate.exists():
            return candidate

        counter += 1


def save_base64_image(image_base64: str, output_path: Path) -> None:
    if image_base64.startswith("data:image"):
        image_base64 = image_base64.split(",", 1)[1]

    image_bytes = base64.b64decode(image_base64)

    with open(output_path, "wb") as file:
        file.write(image_bytes)


def submit_async_job(headers: Dict[str, str], payload: Dict[str, Any]) -> str:
    response = requests.post(RUN_URL, headers=headers, json=payload, timeout=60)

    if response.status_code >= 400:
        raise RuntimeError(
            f"RunPod /run request failed: {response.status_code}\n{response.text}"
        )

    data = response.json()
    job_id = data.get("id")

    if not job_id:
        raise RuntimeError(f"No job id returned:\n{json.dumps(data, indent=2)}")

    print(f"Submitted async job: {job_id}")
    return job_id


def poll_status(headers: Dict[str, str], job_id: str) -> Dict[str, Any]:
    started_at = time.time()

    while True:
        elapsed = int(time.time() - started_at)

        if elapsed > MAX_WAIT_SECONDS:
            raise TimeoutError(f"Job exceeded {MAX_WAIT_SECONDS} seconds.")

        response = requests.get(f"{STATUS_URL}/{job_id}", headers=headers, timeout=60)

        if response.status_code >= 400:
            raise RuntimeError(
                f"RunPod /status request failed: {response.status_code}\n{response.text}"
            )

        data = response.json()
        status = data.get("status", "UNKNOWN")

        print(f"Status: {status} | elapsed: {elapsed}s")

        if status == "COMPLETED":
            return data

        if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
            raise RuntimeError(f"RunPod job failed:\n{json.dumps(data, indent=2)}")

        time.sleep(POLL_INTERVAL_SECONDS)


def main() -> None:
    headers = get_headers()

    payload = {
        "input": {
            "prompt": ask("prompt", DEFAULT_INPUT["prompt"], str),
            "width": ask("width", DEFAULT_INPUT["width"], int),
            "height": ask("height", DEFAULT_INPUT["height"], int),
            "num_inference_steps": ask(
                "num_inference_steps",
                DEFAULT_INPUT["num_inference_steps"],
                int,
            ),
            "guidance_scale": ask(
                "guidance_scale",
                DEFAULT_INPUT["guidance_scale"],
                float,
            ),
            "max_sequence_length": ask(
                "max_sequence_length",
                DEFAULT_INPUT["max_sequence_length"],
                int,
            ),
            "seed": ask("seed", DEFAULT_INPUT["seed"], int),
        },
        "policy": {
            "executionTimeout": 1800000,
            "ttl": 3600000,
        },
    }

    job_id = submit_async_job(headers, payload)
    result = poll_status(headers, job_id)

    output = result.get("output", {})

    if "image_base64" not in output:
        raise RuntimeError(f"No image_base64 in response:\n{json.dumps(result, indent=2)}")

    output_path = get_unique_output_path(OUTPUT_DIR, OUTPUT_FILENAME)
    save_base64_image(output["image_base64"], output_path)

    print(f"Saved image to: {output_path}")


if __name__ == "__main__":
    main()