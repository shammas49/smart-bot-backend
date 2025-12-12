# main.py
# Smart Web Bot backend (FastAPI) with:
#  - CORS middleware
#  - Safe OpenAI call with exception handling
#  - Clear logging and helpful error responses
#  - Inline comments explaining each section

import os
import traceback
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from typing import Dict

# -------------------------
# Basic logging configuration
# -------------------------
# This prints useful logs to the server console. You can later configure
# logging to a file if you want persistent logs.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("smart-bot-backend")

# -------------------------
# Load environment variables
# -------------------------
# load_dotenv() will read .env during local development and populate os.environ.
# In production (Render), the environment variables are provided by the host,
# so .env is not required there.
load_dotenv()

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    # If the key is missing, log a clear error but don't crash the import stage.
    logger.warning("OPENAI_API_KEY not found in environment. API calls will fail until this is provided.")

# -------------------------
# Create OpenAI client
# -------------------------
# We instantiate the OpenAI client here and reuse it for each request.
client = OpenAI(api_key=OPENAI_KEY)

# -------------------------
# FastAPI app + CORS setup
# -------------------------
app = FastAPI(title="Smart Web Bot API")

# Allow all origins for development convenience. For production, replace "*" with your domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # change to ["https://your-site.com"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Pydantic request model
# -------------------------
# FastAPI uses this model to validate incoming JSON automatically.
class ChatRequest(BaseModel):
    message: str

# -------------------------
# Helper: format OpenAI response safely
# -------------------------
def extract_reply_from_response(response) -> str:
    """
    Extract the text reply from the OpenAI response object.
    This is kept in one place so if the SDK response shape changes,
    we only need to update this function.
    """
    try:
        # typical shape: response.choices[0].message.content
        return response.choices[0].message.content
    except Exception:
        # Any unexpected response structure gets logged and handled gracefully.
        logger.error("Unexpected OpenAI response structure: %s", repr(response))
        raise

# -------------------------
# Endpoint: POST /chat
# -------------------------
@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, str]:
    """
    Accepts: { "message": "user text" }
    Returns: { "reply": "assistant text" }
    This function wraps the OpenAI call in a try/except to avoid returning raw 500s.
    """
    user_message = req.message
    logger.info("Received message: %s", user_message)

    # Basic input validation (example - avoid empty/very long messages)
    if not user_message or not user_message.strip():
        logger.debug("Empty message received.")
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if len(user_message) > 5000:
        logger.debug("Message too long (%d chars).", len(user_message))
        raise HTTPException(status_code=413, detail="Message too long.")

    # Build the chat payload (system message + user message)
    messages = [
        {"role": "system", "content": "You are a helpful assistant on a website."},
        {"role": "user", "content": user_message},
    ]

    try:
        # Call OpenAI chat completion endpoint.
        # This call may raise exceptions for network/auth/rate-limit issues.
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            # Optionally: max_tokens=300, temperature=0.7
        )

        # Extract the assistant reply safely
        reply_text = extract_reply_from_response(response)

        # Log a shortened preview of the reply (avoid logging huge outputs)
        logger.info("Reply produced (preview): %s", (reply_text[:200] + "...") if len(reply_text) > 200 else reply_text)

        # Return to the frontend
        return {"reply": reply_text}

    except Exception as e:
        # Log full traceback to the server console for debugging
        tb = traceback.format_exc()
        logger.error("Error calling OpenAI API: %s\n%s", repr(e), tb)

        # If it's an authentication issue, return a 401 so clients know it's a key problem
        err_str = str(e).lower()
        if "authentication" in err_str or "invalid" in err_str or "api key" in err_str:
            # Provide a helpful client-facing message without exposing secrets
            raise HTTPException(status_code=401, detail="OpenAI authentication failed. Check server API key.")
        # Rate limit -> 429 preferred
        if "rate limit" in err_str or "too many" in err_str:
            raise HTTPException(status_code=429, detail="Rate limit from OpenAI. Try again later.")
        # Generic server error for anything else
        raise HTTPException(status_code=502, detail="Server error while contacting OpenAI. Check backend logs.")

# -------------------------
# Optional: health check endpoint
# -------------------------
@app.get("/health")
def health():
    """
    Simple health check used by deployment platforms or monitoring.
    """
    return {"status": "ok"}
