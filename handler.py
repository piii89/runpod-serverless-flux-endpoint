import base64
import io
import logging
import os
import traceback
from typing import Any, Dict

import runpod
from runpod.serverless.utils.rp_cleanup import clean
from runpod.serverless.utils.rp_validator import validate


MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/FLUX.1-dev")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

USE_RUNPOD_CACHE = os.environ.get("USE_RUNPOD_CACHE", "true").lower() == "true"
RUNPOD_HF_CACHE_ROOT = os.environ.get(
    "RUNPOD_HF_CACHE_ROOT",
    "/runpod-volume/huggingface-cache/hub"
)

DEBUG_ERRORS = os.environ.get("DEBUG_ERRORS", "false").lower() == "true"

pipe = None


INPUT_SCHEMA = {
    "prompt": {
        "type": str,
        "required": True,
        "constraints": lambda value: len(value.strip()) > 0,
    },
    "width": {
        "type": int,
        "required": False,
        "default": 1024,
        "constraints": lambda value: 128 <= value <= 2048 and value % 8 == 0,
    },
    "height": {
        "type": int,
        "required": False,
        "default": 1024,
        "constraints": lambda value: 128 <= value <= 2048 and value % 8 == 0,
    },
    "num_inference_steps": {
        "type": int,
        "required": False,
        "default": 30,
        "constraints": lambda value: 1 <= value <= 60,
    },
    "guidance_scale": {
        "type": float,
        "required": False,
        "default": 3.5,
        "constraints": lambda value: 0.0 <= value <= 20.0,
    },
    "max_sequence_length": {
        "type": int,
        "required": False,
        "default": 512,
        "constraints": lambda value: 64 <= value <= 512,
    },
    "seed": {
        "type": int,
        "required": False,
        "default": 42,
    },
}


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("runpod_flux_worker")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


logger = setup_logger()


def get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def is_flux_model() -> bool:
    return "FLUX" in MODEL_ID.upper()


def send_progress(job: Dict[str, Any], message: str) -> None:
    if job.get("id") == "local_test":
        return

    try:
        runpod.serverless.progress_update(job, message)
    except Exception as error:
        logger.warning("Progress update skipped: %s", error)


def resolve_runpod_cached_model_path(model_id: str) -> str:
    if "/" not in model_id:
        raise ValueError(f"MODEL_ID must use org/model format. Got: {model_id}")

    def resolve_from_model_root(model_root: str) -> str | None:
        refs_main = os.path.join(model_root, "refs", "main")
        snapshots_dir = os.path.join(model_root, "snapshots")

        if os.path.isfile(refs_main):
            with open(refs_main, "r", encoding="utf-8") as ref_file:
                snapshot_hash = ref_file.read().strip()

            candidate = os.path.join(snapshots_dir, snapshot_hash)
            if os.path.isdir(candidate):
                return candidate

        if os.path.isdir(snapshots_dir):
            versions = [
                item for item in os.listdir(snapshots_dir)
                if os.path.isdir(os.path.join(snapshots_dir, item))
            ]

            if versions:
                versions.sort()
                return os.path.join(snapshots_dir, versions[0])

        return None

    org, name = model_id.split("/", 1)
    expected_folder = f"models--{org}--{name}"
    expected_root = os.path.join(RUNPOD_HF_CACHE_ROOT, expected_folder)

    resolved = resolve_from_model_root(expected_root)
    if resolved:
        return resolved

    cache_items = []

    if os.path.isdir(RUNPOD_HF_CACHE_ROOT):
        cache_items = os.listdir(RUNPOD_HF_CACHE_ROOT)

        expected_lower = expected_folder.lower()

        for item in cache_items:
            if item.lower() == expected_lower:
                candidate_root = os.path.join(RUNPOD_HF_CACHE_ROOT, item)
                resolved = resolve_from_model_root(candidate_root)
                if resolved:
                    return resolved

        for item in cache_items:
            lowered = item.lower()

            if (
                lowered.startswith("models--")
                and org.lower() in lowered
                and name.lower() in lowered
            ):
                candidate_root = os.path.join(RUNPOD_HF_CACHE_ROOT, item)
                resolved = resolve_from_model_root(candidate_root)
                if resolved:
                    return resolved

    raise RuntimeError(
        "Cached model not found. "
        f"MODEL_ID={model_id}. "
        f"Cache root={RUNPOD_HF_CACHE_ROOT}. "
        f"Cache root exists={os.path.isdir(RUNPOD_HF_CACHE_ROOT)}. "
        f"Expected root={expected_root}. "
        f"Top level cache items={cache_items[:50]}"
    )


def get_model_source() -> str:
    if USE_RUNPOD_CACHE:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        cached_path = resolve_runpod_cached_model_path(MODEL_ID)
        logger.info("Using RunPod cached model path: %s", cached_path)
        return cached_path

    logger.info("Using Hugging Face model id: %s", MODEL_ID)
    return MODEL_ID


def get_pipeline():
    global pipe

    if pipe is not None:
        return pipe

    import torch

    device = get_device()
    model_source = get_model_source()

    logger.info("Loading model")
    logger.info("MODEL_ID: %s", MODEL_ID)
    logger.info("Device: %s", device)
    logger.info("USE_RUNPOD_CACHE: %s", USE_RUNPOD_CACHE)

    if is_flux_model():
        from diffusers import FluxPipeline

        torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32

        pipe = FluxPipeline.from_pretrained(
            model_source,
            torch_dtype=torch_dtype,
            token=None if USE_RUNPOD_CACHE else HF_TOKEN,
            local_files_only=USE_RUNPOD_CACHE,
        )

        if device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

    else:
        from diffusers import AutoPipelineForText2Image

        torch_dtype = torch.float16 if device == "cuda" else torch.float32

        pipe = AutoPipelineForText2Image.from_pretrained(
            model_source,
            torch_dtype=torch_dtype,
            token=None if USE_RUNPOD_CACHE else HF_TOKEN,
            local_files_only=USE_RUNPOD_CACHE,
        )

        if hasattr(pipe, "safety_checker"):
            pipe.safety_checker = None

        try:
            pipe.register_to_config(requires_safety_checker=False)
        except Exception:
            pass

        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        pipe.to(device)

    logger.info("Model loaded successfully")
    return pipe


def image_to_base64_jpeg(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def validate_input(job_input: Dict[str, Any]) -> Dict[str, Any]:
    validation_result = validate(job_input, INPUT_SCHEMA)

    if "errors" in validation_result:
        raise ValueError(f"Invalid input: {validation_result['errors']}")

    return validation_result["validated_input"]


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    job_id = job.get("id", "unknown_job")
    job_input = job.get("input", {})

    logger.info("Received job: %s", job_id)
    logger.info("Input keys: %s", list(job_input.keys()))

    try:
        if job_input.get("dry_run") is True:
            return {
                "status": "ok",
                "message": "Handler is running correctly",
                "model": MODEL_ID,
                "device": get_device(),
                "use_runpod_cache": USE_RUNPOD_CACHE,
            }

        data = validate_input(job_input)

        prompt = data["prompt"].strip()
        width = data["width"]
        height = data["height"]
        steps = data["num_inference_steps"]
        guidance_scale = data["guidance_scale"]
        max_sequence_length = data["max_sequence_length"]
        seed = data["seed"]

        send_progress(job, "Loading model")
        model = get_pipeline()
        device = get_device()

        logger.info("Generating image")
        logger.info("Width: %s Height: %s Steps: %s Seed: %s", width, height, steps, seed)

        send_progress(job, "Generating image")

        generator = torch.Generator("cpu").manual_seed(seed)

        generation_args = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if is_flux_model():
            generation_args["max_sequence_length"] = max_sequence_length

        result = model(**generation_args)
        image = result.images[0]

        send_progress(job, "Encoding image")
        image_base64 = image_to_base64_jpeg(image)

        logger.info("Job completed successfully: %s", job_id)

        response = {
            "status": "success",
            "model": MODEL_ID,
            "device": device,
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "image_format": "jpeg",
            "image_base64": image_base64,
        }

        if is_flux_model():
            response["max_sequence_length"] = max_sequence_length

        return response

    except Exception as error:
        logger.error("Job failed: %s", error)

        error_response = {
            "error": str(error),
            "error_type": type(error).__name__,
            "model": MODEL_ID,
        }

        if DEBUG_ERRORS:
            error_response["traceback"] = traceback.format_exc()

        return error_response

    finally:
        try:
            clean()
            logger.info("RunPod cleanup completed")
        except Exception as cleanup_error:
            logger.warning("RunPod cleanup skipped: %s", cleanup_error)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})