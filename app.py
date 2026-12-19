import base64
import random
import urllib.parse
import urllib.request
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client()

class ChatTurn(BaseModel):
    role: str
    text: str

class ChatRequest(BaseModel):
    question: str
    history: List[ChatTurn] = []
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None
    generate_image: bool = False

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/sw.js")
def service_worker():
    return FileResponse("sw.js", media_type="application/javascript")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "id": "/",
        "name": "Singularity",
        "short_name": "Singularity",
        "description": "Singularity Cloud AI Assistant",
        "start_url": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#000000",
        "theme_color": "#000000",
        "icons": [
            {
                "src": "https://githubusercontent.com",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            }
        ]
    })

def is_image_prompt(text: str) -> bool:
    triggers = (
        "generate an image", "generate image", "create an image", "create image",
        "draw a ", "draw an ", "make an image", "make a picture", "generate a picture"
    )
    lowered = text.strip().lower()
    return any(lowered.startswith(t) for t in triggers)

def enhance_prompt_with_gemini(raw_prompt: str) -> str:
    try:
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=(
                "Rewrite this image prompt into a vivid, detailed, high-resolution photography/art prompt "
                "(under 45 words). Include lighting, camera style, textures, and composition. "
                "Output ONLY the final prompt text, nothing else:\n\n"
                f"{raw_prompt}"
            ),
        )
        return " ".join(res.text.split())
    except Exception:
        return " ".join(raw_prompt.split())

@app.post("/chat")
def chat(data: ChatRequest):
    try:
        # 1. High-Quality Free Image Generation (Gemini Prompt Enhancer + FLUX)
        if data.generate_image or (not data.image_base64 and is_image_prompt(data.question)):
            clean_prompt = " ".join(data.question.split())
            detailed_prompt = enhance_prompt_with_gemini(clean_prompt)
            encoded_prompt = urllib.parse.quote(detailed_prompt, safe="")
            seed = random.randint(1, 999999)
            
            host = "image." + "pollinations.ai"
            path = "/prompt/" + encoded_prompt
            img_url = f"https://{host}{path}?model=flux&width=1024&height=1024&seed={seed}&nologo=true&enhance=true"
            
            req = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                b64_img = base64.b64encode(resp.read()).decode("utf-8")
            return {
                "answer": f"**Prompt:** {clean_prompt}\n*Enhanced:* {detailed_prompt}",
                "generated_image": b64_img,
                "generated_mime": "image/jpeg"
            }

        # 2. Standard Text & Vision Chat Mode (Free Tier Gemini)
        contents = []
        for turn in data.history[-10:]:
            contents.append(types.Content(role=turn.role, parts=[types.Part.from_text(text=turn.text)]))
        
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(data=base64.b64decode(data.image_base64), mime_type=data.image_mime))
        
        contents.append(types.Content(role="user", parts=parts))
        
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction="Your name is Singularity. Speak in clear, natural, everyday human language that is easy to read."
            ),
        )
        return {"answer": res.text}

    except Exception as e:
        return {"answer": f"Server error: {str(e)}"}
