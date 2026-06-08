# RunPod Serverless Image Generation Client

This repository contains the code for a RunPod Serverless text to image endpoint using FLUX.

The endpoint itself is configured in `request.py`. The client submits an async request, polls the job status, decodes the returned base64 image, and saves the result locally.

## Files

```text
Dockerfile
```

Defines the worker container used by the RunPod Serverless endpoint.

```text
handler.py
```

RunPod Serverless worker code. It validates input, loads the cached FLUX model, generates an image, encodes it as base64, and returns the result.

```text
requirements.txt
```

Python dependencies for the worker container.

```text
request.py
```

Local client script used to call the deployed endpoint.

It allows the user to enter generation parameters interactively, including prompt, width, height, inference steps, guidance scale, max sequence length, and seed.

If the user leaves a field empty, the script uses the default value.

```text
requirements-client.txt
```

Python dependency for the local client.

```text
sample_outputs/
```

Contains a sample generated image.

## Local Client Usage

Install the local client dependency:

```powershell
pip install -r requirements-client.txt
```

Open `request.py` and enter your RunPod API key in the client configuration section.

```python
RUNPOD_API_KEY = "PASTE_YOUR_RUNPOD_API_KEY_HERE"
```

Then run:

```powershell
python request.py
```

The script will ask for image generation settings. Press Enter to use the default value for any field.

Generated images are saved to:

```text
./output/
```

If a file with the same name already exists, the script automatically saves the next file with a numbered suffix, for example:

```text
runpod_flux_result.jpg
runpod_flux_result (1).jpg
runpod_flux_result (2).jpg
```

## Example Input

```json
{
  "prompt": "A cinematic cyberpunk samurai standing in rainy Warsaw at night",
  "width": 512,
  "height": 512,
  "num_inference_steps": 8,
  "guidance_scale": 3.5,
  "max_sequence_length": 512,
  "seed": 42
}
```

## Output

The RunPod worker returns a base64 encoded JPEG image.

The local client decodes the image and saves it as a `.jpg` file.

## Security

No API keys or tokens are included in this repository.

Do not commit a real RunPod API key.