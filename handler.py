import base64
import io
import logging
import os
import re
import shutil
import traceback
from typing import Any, Dict, Optional

import runpod
from runpod.serverless.utils.rp_cleanup import clean
from runpod.serverless.utils.rp_validator import validate


MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/FLUX.1-dev")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

DEBUG_ERRORS = os.environ.get("DEBUG_ERRORS", "false").lower() == "true"
RETURN_BASE64 = os.environ.get("RETURN_BASE64", "true").lower() == "true"

ENABLE_LOCAL_SAVE = os.environ.get("ENABLE_LOCAL_SAVE", "false").lower() == "true"
ENABLE_VOLUME_SAVE = os.environ.get("ENABLE_VOLUME_SAVE", "false").lower() == "true"
ENABLE_IMAGE_UPLOAD = os.environ.get("ENABLE_IMAGE_UPLOAD", "false").lower() == "true"

USE_RUNPOD_CACHE = os.environ.get("USE_RUNPOD_CACHE", "false").lower() == "true"
RUNPOD_HF_CACHE_ROOT = os.environ.get(
    "RUNPOD_HF_CACHE_ROOT",
    "/runpod-volume/huggingface-cache/hub"
)

TEMP_OUTPUT_DIR = os.environ.get("TEMP_OUTPUT_DIR", "/tmp/runpod_outputs")
VOLUME_OUTPUT_DIR = os.environ.get("VOLUME_OUTPUT_DIR", "/runpod-volume/outputs")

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
    "output_path": {
        "type": str,
        "required": False,
        "default": "",
    },
}


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("runpod_flux_worker")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logger()


def safe_job_id(job_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.]", "_", job_id or "unknown_job")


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
    except Exception as progress_error:
        logger.warning("Progress update skipped: %s", progress_error)


def resolve_runpod_cached_model_path(model_id: str) -> str:
    if "/" not in model_id:
        raise ValueError(f"MODEL_ID must use the Hugging Face format org/model. Got: {model_id}")

    org, name = model_id.split("/", 1)
    model_root = os.path.join(RUNPOD_HF_CACHE_ROOT, f"models--{org}--{name}")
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

    raise RuntimeError(f"Cached model not found for {model_id} in {RUNPOD_HF_CACHE_ROOT}")


def get_model_source() -> str:
    if USE_RUNPOD_CACHE:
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


def save_image(image, path: str) -> str:
    output_dir = os.path.dirname(path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    image.save(path, format="JPEG", quality=90)
    return path


def upload_image_to_storage(job_id: str, image_path: str) -> Optional[str]:
    if not ENABLE_IMAGE_UPLOAD:
        return None

    try:
        from runpod.serverless.utils import rp_upload

        image_url = rp_upload.upload_image(job_id, image_path)
        logger.info("Uploaded image to object storage")
        return image_url

    except Exception as upload_error:
        logger.error("Image upload failed: %s", upload_error)
        return None


def validate_input(job_input: Dict[str, Any]) -> Dict[str, Any]:
    validation_result = validate(job_input, INPUT_SCHEMA)

    if "errors" in validation_result:
        raise ValueError(f"Invalid input: {validation_result['errors']}")

    return validation_result["validated_input"]


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    job_id = job.get("id", "unknown_job")
    safe_id = safe_job_id(job_id)
    job_input = job.get("input", {})

    temp_image_path = os.path.join(TEMP_OUTPUT_DIR, f"{safe_id}.jpg")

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
        output_path = data["output_path"]

        send_progress(job, "Loading model")
        model = get_pipeline()
        device = get_device()

        logger.info("Generating image")
        logger.info("Width: %s Height: %s Steps: %s Seed: %s", width, height, steps, seed)

        send_progress(job, "Generating image")

        generator = torch.Generator(device=device).manual_seed(seed)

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

        save_image(image, temp_image_path)
        logger.info("Saved temporary image: %s", temp_image_path)

        local_output_path = None
        volume_output_path = None
        image_url = None

        if ENABLE_LOCAL_SAVE and output_path:
            local_output_path = save_image(image, output_path)
            logger.info("Saved local image: %s", local_output_path)

        if ENABLE_VOLUME_SAVE:
            if os.path.isdir("/runpod-volume"):
                volume_output_path = os.path.join(VOLUME_OUTPUT_DIR, f"{safe_id}.jpg")
                save_image(image, volume_output_path)
                logger.info("Saved image to RunPod volume: %s", volume_output_path)
            else:
                logger.warning("ENABLE_VOLUME_SAVE is true, but /runpod-volume does not exist")

        image_url = upload_image_to_storage(job_id, temp_image_path)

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
            "temp_image_path": temp_image_path,
        }

        if is_flux_model():
            response["max_sequence_length"] = max_sequence_length

        if image_url:
            response["image_url"] = image_url

        if local_output_path:
            response["local_output_path"] = local_output_path

        if volume_output_path:
            response["volume_output_path"] = volume_output_path

        if RETURN_BASE64:
            send_progress(job, "Encoding image")
            response["image_base64"] = image_to_base64_jpeg(image)

        logger.info("Job completed successfully: %s", job_id)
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

        if not ENABLE_LOCAL_SAVE and not ENABLE_VOLUME_SAVE and ENABLE_IMAGE_UPLOAD:
            try:
                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)
                    logger.info("Removed temporary image: %s", temp_image_path)
            except Exception as temp_cleanup_error:
                logger.warning("Temporary image cleanup skipped: %s", temp_cleanup_error)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})