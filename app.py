import base64
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse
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

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/manifest.json")
def manifest():
    return FileResponse("manifest.json")

@app.post("/chat")
def chat(data: ChatRequest):
    try:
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
