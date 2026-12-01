RENDER SETTINGS
Runtime: Python
Build Command: pip install -r requirements.txt
Start Command: uvicorn main:app --host 0.0.0.0 --port $PORT

Environment variables:
HF_TOKEN = Hugging Face token (keep secret)
HF_PROVIDER = fal-ai
TEXT_TO_VIDEO_MODEL = Wan-AI/Wan2.2-TI2V-5B
IMAGE_TO_VIDEO_MODEL = Wan-AI/Wan2.2-I2V-A14B
FRONTEND_ORIGIN = your Netlify site URL

Provider availability and billing are controlled by Hugging Face/provider.
Video generation may take several minutes; free hosting may time out.
