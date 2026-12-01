import os
from io import BytesIO
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from huggingface_hub import InferenceClient
from starlette.concurrency import run_in_threadpool

load_dotenv()
app = FastAPI(title='NUH AI Video Studio API', version='1.0.0')
origins = [x.strip() for x in os.getenv('FRONTEND_ORIGIN', '*').split(',') if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins or ['*'], allow_credentials=False, allow_methods=['GET','POST'], allow_headers=['*'])
HF_TOKEN = os.getenv('HF_TOKEN')
HF_PROVIDER = os.getenv('HF_PROVIDER', 'fal-ai')
TEXT_MODEL = os.getenv('TEXT_TO_VIDEO_MODEL', 'Wan-AI/Wan2.2-TI2V-5B')
IMAGE_MODEL = os.getenv('IMAGE_TO_VIDEO_MODEL', 'Wan-AI/Wan2.2-I2V-A14B')
MAX_IMAGE_BYTES = 10 * 1024 * 1024

@app.get('/')
def root():
    return {'app':'NUH AI Video Studio','status':'online','docs':'/docs'}

@app.get('/api/health')
def health():
    return {'ok':True,'app':'NUH AI Video Studio','provider_configured':bool(HF_TOKEN),'provider':HF_PROVIDER}

def text_video(prompt: str) -> bytes:
    client = InferenceClient(provider=HF_PROVIDER, api_key=HF_TOKEN, timeout=300)
    return client.text_to_video(prompt=prompt, model=TEXT_MODEL, num_frames=49)

def image_video(image_bytes: bytes, prompt: str) -> bytes:
    client = InferenceClient(provider=HF_PROVIDER, api_key=HF_TOKEN, timeout=300)
    return client.image_to_video(image=image_bytes, prompt=prompt, model=IMAGE_MODEL, num_frames=49)

@app.post('/api/generate')
async def generate(prompt: str = Form(...), mode: str = Form('text'), aspectRatio: str = Form('9:16'), duration: str = Form('5'), image: UploadFile | None = File(default=None)):
    prompt = prompt.strip()
    if not prompt: raise HTTPException(400, 'Please enter a video prompt.')
    if len(prompt) > 1200: raise HTTPException(400, 'Prompt is too long (maximum 1200 characters).')
    if mode not in ('text','image'): raise HTTPException(400, 'Invalid generation mode.')
    if aspectRatio not in ('9:16','16:9','1:1'): raise HTTPException(400, 'Invalid aspect ratio.')
    if duration not in ('5','8','10'): raise HTTPException(400, 'Invalid duration.')
    if not HF_TOKEN: raise HTTPException(503, 'Hugging Face token is not configured. Add HF_TOKEN in Render Environment Variables.')
    try:
        if mode == 'image':
            if image is None: raise HTTPException(400, 'Upload an image for Image to Video.')
            if not image.content_type or not image.content_type.startswith('image/'): raise HTTPException(400, 'The uploaded file must be an image.')
            image_bytes = await image.read()
            if not image_bytes: raise HTTPException(400, 'The uploaded image is empty.')
            if len(image_bytes) > MAX_IMAGE_BYTES: raise HTTPException(400, 'Image must be 10 MB or smaller.')
            video_bytes = await run_in_threadpool(image_video, image_bytes, prompt)
        else:
            video_bytes = await run_in_threadpool(text_video, prompt)
        if not video_bytes: raise HTTPException(502, 'The AI provider returned an empty video.')
        return StreamingResponse(BytesIO(video_bytes), media_type='video/mp4', headers={'Content-Disposition':'attachment; filename="nuh-ai-video.mp4"'})
    except HTTPException:
        raise
    except Exception as exc:
        msg = str(exc)
        if '401' in msg or '403' in msg: detail = 'Hugging Face rejected the token or provider permission. Check HF_TOKEN and Inference Providers access.'
        elif '402' in msg or 'payment' in msg.lower() or 'credit' in msg.lower(): detail = 'The selected provider requires available credits or payment. Check Hugging Face provider billing.'
        elif '503' in msg or 'not supported' in msg.lower(): detail = 'This model/provider is unavailable or unsupported right now. Check model availability and HF_PROVIDER.'
        else: detail = 'Video generation failed: ' + msg[:350]
        raise HTTPException(502, detail)
