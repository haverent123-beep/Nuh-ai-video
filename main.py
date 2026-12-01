
import os
import time
import base64
import asyncio
import logging

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from io import BytesIO

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nuh-ai-video")

app = FastAPI(title="NUH AI Video Studio API", version="2.0.0")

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

AGNES_API_KEY = os.getenv("AGNES_API_KEY")
AGNES_BASE_URL = os.getenv(
    "AGNES_API_BASE",
    "https://apihub.agnes-ai.com"
).rstrip("/")

VIDEO_MODEL = os.getenv(
    "AGNES_VIDEO_MODEL",
    "agnes-video-2.5-flash"
)

POLL_INTERVAL = int(os.getenv("AGNES_POLL_INTERVAL", "5"))
POLL_TIMEOUT = int(os.getenv("AGNES_POLL_TIMEOUT", "840"))

MAX_IMAGE_BYTES = 10 * 1024 * 1024


@app.get("/")
def root():
    return {
        "app": "NUH AI Video Studio",
        "status": "online",
        "provider": "Agnes AI",
        "docs": "/docs"
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "NUH AI Video Studio",
        "provider": "Agnes AI",
        "provider_configured": bool(AGNES_API_KEY),
        "model": VIDEO_MODEL
    }


def auth_headers():
    return {
        "Authorization": f"Bearer {AGNES_API_KEY}",
        "Content-Type": "application/json"
    }


async def create_video(
    client,
    prompt,
    mode,
    duration,
    aspect_ratio,
    image_data=None
):
    payload = {
        "model": VIDEO_MODEL,
        "prompt": prompt,
        "mode": "img2video" if mode == "image" else "text",
        "seconds": str(duration),
        "size": "720P",
        "aspect_ratio": aspect_ratio,
        "n": 1
    }

    if image_data:
        payload["first_frame"] = image_data

    response = await client.post(
        f"{AGNES_BASE_URL}/v1/videos",
        headers=auth_headers(),
        json=payload
    )

    if response.is_error:
        logger.error("Agnes create error: %s", response.text[:1000])
        raise HTTPException(
            502,
            f"Agnes AI request failed: {response.text[:400]}"
        )

    data = response.json()
    video_id = data.get("video_id")

    if not video_id:
        logger.error("Missing video_id: %s", data)
        raise HTTPException(
            502,
            "Agnes AI did not return a video_id."
        )

    return video_id


async def wait_for_video(client, video_id):
    deadline = time.monotonic() + POLL_TIMEOUT

    while time.monotonic() < deadline:
        response = await client.get(
            f"{AGNES_BASE_URL}/agnesapi",
            headers=auth_headers(),
            params={
                "video_id": video_id,
                "model_name": VIDEO_MODEL
            }
        )

        if response.is_error:
            logger.error("Agnes polling error: %s", response.text[:500])
            await asyncio.sleep(POLL_INTERVAL)
            continue

        data = response.json()

        status = data.get("status", "").lower()
        progress = data.get("progress", 0)

        logger.info(
            "Video status=%s progress=%s%%",
            status,
            progress
        )

        if status == "completed":
            video_url = data.get("url")

            if not video_url:
                raise HTTPException(
                    502,
                    "Video completed but no download URL was returned."
                )

            return video_url

        if status == "failed":
            raise HTTPException(
                502,
                "Agnes video generation failed: "
                + str(data.get("error") or "Unknown error")
            )

        await asyncio.sleep(POLL_INTERVAL)

    raise HTTPException(
        504,
        "Video generation timed out. Please try again later."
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
        raise HTTPException(400, "Prompt is too long.")

    if mode not in ("text", "image"):
        raise HTTPException(400, "Invalid generation mode.")

    if aspectRatio not in ("9:16", "16:9", "1:1"):
        raise HTTPException(400, "Invalid aspect ratio.")

    if duration not in ("5", "8", "10"):
        raise HTTPException(400, "Invalid duration.")

    if not AGNES_API_KEY:
        raise HTTPException(
            503,
            "Agnes API key is missing. Add AGNES_API_KEY in Render."
        )

    image_data = None

    if mode == "image":
        if image is None:
            raise HTTPException(
                400,
                "Upload an image for Image to Video."
            )

        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(400, "Invalid image file.")

        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(400, "Uploaded image is empty.")

        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(400, "Image must be 10 MB or smaller.")

        encoded = base64.b64encode(image_bytes).decode("utf-8")
        image_data = f"data:{image.content_type};base64,{encoded}"

    started = time.monotonic()

    timeout = httpx.Timeout(60.0, connect=20.0)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:

            logger.info("Starting Agnes AI video generation")

            video_id = await create_video(
                client,
                prompt,
                mode,
                duration,
                aspectRatio,
                image_data
            )

            logger.info("Agnes video ID: %s", video_id)

            video_url = await wait_for_video(client, video_id)

            video_response = await client.get(
                video_url,
                follow_redirects=True
            )

            video_response.raise_for_status()

            video_bytes = video_response.content

            if not video_bytes:
                raise HTTPException(502, "Empty video received.")

            elapsed = round(time.monotonic() - started, 1)

            logger.info("Video completed in %s seconds", elapsed)

            return StreamingResponse(
                BytesIO(video_bytes),
                media_type="video/mp4",
                headers={
                    "Content-Disposition":
                        'attachment; filename="nuh-ai-video.mp4"',
                    "X-Generation-Time-Seconds": str(elapsed)
                }
            )

    except HTTPException:
        raise

    except httpx.TimeoutException:
        logger.exception("Agnes API timeout")
        raise HTTPException(
            504,
            "Agnes AI request timed out."
        )

    except Exception as exc:
        logger.exception("Video generation failed")
        raise HTTPException(
            502,
            "Video generation failed: " + str(exc)[:300]
        )
