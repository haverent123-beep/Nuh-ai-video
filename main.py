import logging
import os
import time
from io import BytesIO

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from huggingface_hub import InferenceClient
from starlette.concurrency import run_in_threadpool

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nuh-ai-video")

app = FastAPI(title="NUH AI Video Studio API", version="1.1.0")

origins = [
    item.strip()
    for item in os.getenv("FRONTEND_ORIGIN", "*").split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

HF_TOKEN = os.getenv("HF_TOKEN")
HF_PROVIDER = os.getenv("HF_PROVIDER", "fal-ai")

# Distilled LTX model is recommended by Hugging Face as a fast text-to-video model.
# You can override these in Render Environment Variables if needed.
DEFAULT_MODEL = "Lightricks/LTX-Video-0.9.8-13B-distilled"
TEXT_MODEL = os.getenv("TEXT_TO_VIDEO_MODEL", DEFAULT_MODEL)
IMAGE_MODEL = os.getenv("IMAGE_TO_VIDEO_MODEL", DEFAULT_MODEL)

# Keep frame count modest for faster test generations.
# Increase this only after confirming the provider works reliably.
VIDEO_NUM_FRAMES = int(os.getenv("VIDEO_NUM_FRAMES", "49"))
HF_TIMEOUT_SECONDS = int(os.getenv("HF_TIMEOUT_SECONDS", "240"))
MAX_IMAGE_BYTES = 10 * 1024 * 1024


@app.get("/")
def root():
    return {
        "app": "NUH AI Video Studio",
        "status": "online",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "NUH AI Video Studio",
        "provider_configured": bool(HF_TOKEN),
        "provider": HF_PROVIDER,
        "text_model": TEXT_MODEL,
        "image_model": IMAGE_MODEL,
        "num_frames": VIDEO_NUM_FRAMES,
        "timeout_seconds": HF_TIMEOUT_SECONDS,
    }


def text_video(prompt: str) -> bytes:
    client = InferenceClient(
        provider=HF_PROVIDER,
        api_key=HF_TOKEN,
        timeout=HF_TIMEOUT_SECONDS,
    )
    return client.text_to_video(
        prompt=prompt,
        model=TEXT_MODEL,
        num_frames=VIDEO_NUM_FRAMES,
    )


def image_video(image_bytes: bytes, prompt: str) -> bytes:
    client = InferenceClient(
        provider=HF_PROVIDER,
        api_key=HF_TOKEN,
        timeout=HF_TIMEOUT_SECONDS,
    )
    return client.image_to_video(
        image=image_bytes,
        prompt=prompt,
        model=IMAGE_MODEL,
        num_frames=VIDEO_NUM_FRAMES,
    )


@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    mode: str = Form("text"),
    aspectRatio: str = Form("9:16"),
    duration: str = Form("5"),
    image: UploadFile | None = File(default=None),
):
    prompt = prompt.strip()

    if not prompt:
        raise HTTPException(400, "Please enter a video prompt.")
    if len(prompt) > 1200:
        raise HTTPException(400, "Prompt is too long (maximum 1200 characters).")
    if mode not in ("text", "image"):
        raise HTTPException(400, "Invalid generation mode.")
    if aspectRatio not in ("9:16", "16:9", "1:1"):
        raise HTTPException(400, "Invalid aspect ratio.")
    if duration not in ("5", "8", "10"):
        raise HTTPException(400, "Invalid duration.")
    if not HF_TOKEN:
        raise HTTPException(
            503,
            "Hugging Face token is not configured. Add HF_TOKEN in Render Environment Variables.",
        )

    started = time.monotonic()
    logger.info(
        "Video request started: mode=%s duration_choice=%s aspect=%s model=%s",
        mode,
        duration,
        aspectRatio,
        IMAGE_MODEL if mode == "image" else TEXT_MODEL,
    )

    try:
        if mode == "image":
            if image is None:
                raise HTTPException(400, "Upload an image for Image to Video.")
            if not image.content_type or not image.content_type.startswith("image/"):
                raise HTTPException(400, "The uploaded file must be an image.")

            image_bytes = await image.read()
            if not image_bytes:
                raise HTTPException(400, "The uploaded image is empty.")
            if len(image_bytes) > MAX_IMAGE_BYTES:
                raise HTTPException(400, "Image must be 10 MB or smaller.")

            video_bytes = await run_in_threadpool(image_video, image_bytes, prompt)
        else:
            video_bytes = await run_in_threadpool(text_video, prompt)

        elapsed = round(time.monotonic() - started, 1)
        logger.info("Video generation completed in %s seconds", elapsed)

        if not video_bytes:
            raise HTTPException(502, "The AI provider returned an empty video.")

        return StreamingResponse(
            BytesIO(video_bytes),
            media_type="video/mp4",
            headers={
                "Content-Disposition": 'attachment; filename="nuh-ai-video.mp4"',
                "X-Generation-Time-Seconds": str(elapsed),
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc)
        lower_message = message.lower()
        logger.exception("Video generation failed after %.1f seconds", time.monotonic() - started)

        if "401" in message or "403" in message:
            detail = (
                "Hugging Face rejected the token or provider permission. "
                "Check HF_TOKEN and Inference Providers access."
            )
            status_code = 502
        elif "402" in message or "payment" in lower_message or "credit" in lower_message:
            detail = (
                "The selected provider requires available credits or payment. "
                "Check Hugging Face provider billing."
            )
            status_code = 502
        elif "timeout" in lower_message or "timed out" in lower_message:
            detail = (
                "Video generation timed out. The provider may be busy or the model may be slow. "
                "Try again later or check the Render logs."
            )
            status_code = 504
        elif "503" in message or "not supported" in lower_message or "model" in lower_message:
            detail = (
                "The selected model/provider is unavailable or unsupported. "
                "Check the model name and provider availability."
            )
            status_code = 503
        else:
            detail = "Video generation failed: " + message[:350]
            status_code = 502

        raise HTTPException(status_code, detail)
