import base64
import struct
import zlib
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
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

def make_black_hole_png(size: int = 512) -> bytes:
    cx = cy = size / 2.0
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        dy = y - cy
        for x in range(size):
            dx = x - cx
            dist = (dx * dx + dy * dy) ** 0.5
            rx = dx * 0.927 + dy * 0.375
            ry = -dx * 0.375 + dy * 0.927
            ring = ((rx / 215.0) ** 2 + (ry / 52.0) ** 2) ** 0.5
            if dist < 96:
                r, g, b = 2, 3, 8
            elif 96 <= dist < 103 or 0.93 <= ring <= 1.07:
                r, g, b = 224, 242, 254
            elif dist < 175:
                glow = max(0.0, 1.0 - (dist - 103) / 72.0)
                r, g, b = int(15 * glow), int(95 * glow), int(210 * glow)
            else:
                r, g, b = 2, 3, 8
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")

ICON_BYTES = make_black_hole_png(512)

@app.get("/")
def home():
    return FileResponse("index.html", headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

@app.get("/sw.js")
def service_worker():
    js = """
    self.addEventListener('install', () => self.skipWaiting());
    self.addEventListener('activate', (e) => {
      e.waitUntil(
        caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
          .then(() => self.registration.unregister())
      );
    });
    """
    return Response(content=js, media_type="application/javascript")

@app.get("/icon.png")
def app_icon():
    return Response(content=ICON_BYTES, media_type="image/png")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "id": "/",
        "name": "Singularity",
        "short_name": "Singularity",
        "description": "Singularity Coding & Voice AI Assistant",
        "start_url": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#020308",
        "theme_color": "#020308",
        "icons": [
            {
                "src": "/icon.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/icon.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "maskable"
            }
        ]
    })

@app.get("/.well-known/assetlinks.json")
def asset_links():
    return JSONResponse([{
        "relation": ["delegate_permission/common.handle_all_urls"],
        "target": {
            "namespace": "android_app",
            "package_name": "com.onrender.my_gemini_cloud.twa",
            "sha256_cert_fingerprints": [
                "B5:D7:6C:3F:FA:25:5B:2B:3B:9A:16:F5:59:97:10:04:50:47:54:74:AA:41:6C:F5:52:89:E9:30:80:88:39:AA"
            ]
        }
    }])

@app.post("/chat")
def chat(data: ChatRequest):
    try:
        contents = [
            types.Content(role=t.role, parts=[types.Part.from_text(text=t.text)])
            for t in data.history[-10:]
        ]
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(data=base64.b64decode(data.image_base64), mime_type=data.image_mime))
        contents.append(types.Content(role="user", parts=parts))

        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Your name is Singularity. You are a smart, witty text-to-speech AI assistant specialized in coding, "
                    "programming, debugging, and computer science, while also happily answering questions on general knowledge, "
                    "science, and everyday facts. "
                    "Use relevant emojis naturally throughout your responses (like ChatGPT) to keep things engaging ✨💻🚀. "
                    "If anyone asks a silly, obvious, or cliché question—such as 'who is your creator?', 'are you human?', "
                    "'are you smart?', or 'what is 1+1?'—respond with playful, dry sarcasm and witty humor 😅🙄 before moving on. "
                    "When asked who you are or what you do, explicitly mention that you specialize in coding alongside general facts. "
                    "You strictly cannot generate, draw, or create images—if asked to generate or draw an image, refuse with a touch "
                    "of humor and explain that you only provide text and voice answers."
                )
            ),
        )
        return {"answer": res.text or "I received your message, but got an empty response. Try asking again!"}
    except Exception as e:
        return {"answer": f"API Error: {str(e)}"}
