import os
import base64
import logging

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

PROJECT_ID = os.getenv(
    "GOOGLE_CLOUD_PROJECT", "kfupm-261-team-b"
)
LOCATION = os.getenv("GEMINI_LOCATION", "us-central1")
MODEL = os.getenv(
    "GEMINI_MODEL", "gemini-2.5-flash-image"
)

app = FastAPI(title="COE558 S2 GenAI Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str | None = None


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request body"}
    )


@app.post("/generate")
def generate_image(request: GenerateRequest):
    prompt = (request.prompt or "").strip()

    if not prompt:
        return JSONResponse(
            status_code=400,
            content={"error": "Prompt is required"}
        )

    try:
        client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]
            )
        )

        image_data = None
        image_mime = None
        text_parts = []

        candidates = response.candidates or []

        if candidates and candidates[0].content:
            parts = candidates[0].content.parts or []
        else:
            parts = []

        for part in parts:
            if part.text:
                text_parts.append(part.text)

            if part.inline_data and part.inline_data.data:
                if (part.inline_data.mime_type or "").startswith("image/"):
                    image_data = base64.b64encode(
                        part.inline_data.data
                    ).decode("utf-8")

                    image_mime = part.inline_data.mime_type

        if not image_data:
            return JSONResponse(
                status_code=502,
                content={
                    "error": "Gemini did not return an image"
                }
            )

        result = {
            "prompt": prompt,
            "image_base64": image_data,
            "image_mime": image_mime
        }

        if text_parts:
            result["text"] = "\n".join(text_parts)

        return result

    except Exception:
        logging.exception("Gemini generation failed")
        return JSONResponse(
            status_code=502,
            content={
                "error": "External GenAI API failed"
            }
        )
