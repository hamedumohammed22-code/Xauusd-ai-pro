import os
import json
import base64
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini API Key ከ Render Environment Variable ይወስዳል
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

class AnalyzeRequest(BaseModel):
    image_base64: str
    mime_type: str = "image/jpeg"
    strategy: str = "SMC / ICT"
    timeframe: str = "M15"
    lang: str = "am"

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/analyze")
async def analyze_chart(req: AnalyzeRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY አልተገኘም። Render ላይ Environment Variable ውስጥ ያስገቡ።")

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        image_bytes = base64.b64decode(req.image_base64)

        lang_instruction = (
            "Write the 'reason' and 'trend' fields in clear Amharic (አማርኛ)."
            if req.lang == "am"
            else "Write the 'reason' and 'trend' fields in clear English."
        )

        prompt = f"""
You are an expert XAUUSD (Gold) technical analyst specializing in {req.strategy}.
Analyze the provided XAUUSD {req.timeframe} chart image carefully.
Identify the current price, market structure, liquidity, key zones, and provide a precise trade setup.
{lang_instruction}

Return ONLY a valid JSON object with these exact keys:
{{
  "signal": "BUY" | "SELL" | "WAIT",
  "confidence": "High" | "Medium" | "Low",
  "trend": "Short trend description",
  "entry": "Exact price level as number string e.g. 2650.50",
  "sl": "Stop loss price level as number string e.g. 2644.00",
  "tp1": "Take profit 1 price level",
  "tp2": "Take profit 2 price level",
  "tp3": "Take profit 3 price level",
  "rr": "Risk to reward ratio e.g. 1:3",
  "reason": "3 concise bullet points explaining the technical setup based on {req.strategy}."
}}
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=req.mime_type),
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        result = json.loads(response.text)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
