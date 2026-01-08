from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import os
from dotenv import load_dotenv
from pathlib import Path
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from backend directory
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Debug print
logger.info(f"API Key loaded: {'Yes' if GROQ_API_KEY else 'No'}")
if GROQ_API_KEY:
    logger.info(f"API Key starts with: {GROQ_API_KEY[:10]}...")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://study-assistant-beta.vercel.app/"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def root():
    return {"status": "Backend running"}

@app.post("/chat")
def chat(req: ChatRequest):
    logger.info(f"Received message: {req.message}")
    logger.info(f"API Key present: {bool(GROQ_API_KEY)}")
    
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        
        logger.info("Headers prepared, making API call...")

        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful AI study assistant."
                },
                {
                    "role": "user",
                    "content": req.message
                }
            ],
            "temperature": 0.6,
            "max_tokens": 500,
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )

        response.raise_for_status()
        data = response.json()
        
        logger.info("API response received successfully")

        return {
            "reply": data["choices"][0]["message"]["content"]
        }

    except requests.exceptions.Timeout:
        logger.error("TIMEOUT ERROR")
        return {
            "reply": "⚠️ AI took too long to respond. Please try again."
        }

    except Exception as e:
        logger.error(f"BACKEND ERROR: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(traceback.format_exc())
        return {
            "reply": "⚠️ AI temporarily unavailable. Please retry in a moment."
        }

