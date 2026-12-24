import base64
import re
import struct
import zlib
from typing import List, Optional
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client(http_options={"api_version": "v1beta"})

IOT_STATE = {"light": "OFF", "fan": "OFF", "relay": "OFF"}

FEATURES = [
    "draw", "generate", "image", "picture", "create", "logo",
    "photo", "render", "art", "sketch", "paint", "illustration",
    "wallpaper", "pic", "design", "image of", "picture of", "draw a",
    "turn on", "turn off", "switch on", "switch off", "light", "fan", "relay",
    "code", "python", "debug", "explain", "what", "who", "how", "why", "script"
]

class SingularityDeepRouter(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

ann_router = SingularityDeepRouter(len(FEATURES))
optimizer = torch.optim.Adam(ann_router.parameters(), lr=0.03)
criterion = nn.CrossEntropyLoss()

def encode_prompt(text: str) -> torch.Tensor:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    words = set(clean.split())
    vec = [1.0 if (f in clean if " " in f else f in words) else 0.0 for f in FEATURES]
    return torch.tensor([vec], dtype=torch.float32)

train_samples = [
    ("image of black hole", 1), ("picture of a futuristic city", 1),
    ("draw a glowing black hole", 1), ("generate an image of a robot", 1),
    ("create a logo for singularity", 1), ("render a 3d space station", 1),
    ("make a sketch of a dragon", 1), ("paint a sunset over mars", 1),
    ("turn on the light", 2), ("turn off the light", 2),
    ("switch on the fan", 2), ("turn off the fan", 2),
    ("turn on the relay", 2), ("switch off the relay", 2),
    ("write a python script", 0), ("debug my code", 0),
    ("explain how black holes work", 0), ("who is your creator", 0),
    ("what is 1+1", 0), ("how does deep learning work", 0),
]

ann_router.train()
for _ in range(250):
    for text, label in train_samples:
        optimizer.zero_grad()
        loss = criterion(ann_router(encode_prompt(text)), torch.tensor([label], dtype=torch.long))
        loss.backward()
        optimizer.step()
ann_router.eval()

def classify_intent(prompt: str):
    with torch.no_grad():
        probs = torch.softmax(ann_router(encode_prompt(prompt)), dim=-1)[0]
        intent_id = int(torch.argmax(probs).item())
        return intent_id, float(probs[intent_id].item())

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
    js = "self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.map(x=>caches.delete(x)))).then(()=>self.registration.unregister())));"
    return Response(content=js, media_type="application/javascript")

@app.get("/icon.png")
def app_icon():
    return Response(content=ICON_BYTES, media_type="image/png")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "id": "/", "name": "Singularity", "short_name": "Singularity",
        "description": "Singularity Coding & Voice AI Assistant",
        "start_url": "/", "display": "standalone", "orientation": "portrait",
        "background_color": "#020308", "theme_color": "#020308",
        "icons": [
            {"src": "/icon.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
            {"src": "/icon.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}
        ]
    })

@app.get("/.well-known/assetlinks.json")
def asset_links():
    return JSONResponse([{
        "relation": ["delegate_permission/common.handle_all_urls"],
        "target": {
            "namespace": "android_app", "package_name": "com.onrender.my_gemini_cloud.twa",
            "sha256_cert_fingerprints": ["B5:D7:6C:3F:FA:25:5B:2B:3B:9A:16:F5:59:97:10:04:50:47:54:74:AA:41:6C:F5:52:89:E9:30:80:88:39:AA"]
        }
    }])

@app.get("/iot/state")
def get_iot_state():
    return JSONResponse(IOT_STATE)

@app.post("/chat")
def chat(data: ChatRequest):
    try:
        q_lower = data.question.lower()
        intent_id, confidence = classify_intent(data.question)

        if intent_id == 2 or any(k in q_lower for k in ["turn on", "turn off", "switch on", "switch off"]):
            state = "ON" if ("on" in q_lower and "off" not in q_lower) else "OFF"
            for dev, emoji in [("light", "💡"), ("fan", "🌀"), ("relay", "⚡")]:
                if dev in q_lower:
                    IOT_STATE[dev] = state
                    return {"answer": f"{dev.capitalize()} turned **{state}** {emoji}🔌 *(ANN: {confidence:.2f})*", "generated_image_base64": None}

        has_img_word = any(w in q_lower for w in ["draw", "image", "picture", "pic", "photo", "render", "paint", "sketch", "wallpaper", "logo"])
        if not data.image_base64 and (intent_id == 1 or has_img_word):
            interaction = client.interactions.create(
                model="gemini-nano-banana-3",
                input=data.question,
                response_format={"type": "image", "mime_type": "image/jpeg", "aspect_ratio": "1:1", "image_size": "1K"},
            )
            return {
                "answer": f"Here is your image generated by **Nano Banana 3** 🎨✨ *(ANN: {confidence:.2f})*",
                "generated_image_base64": interaction.output_image.data
            }

        contents = [types.Content(role=t.role, parts=[types.Part.from_text(text=t.text)]) for t in data.history[-10:]]
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(data=base64.b64decode(data.image_base64), mime_type=data.image_mime))
        contents.append(types.Content(role="user", parts=parts))

        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction="Your name is Singularity. You are a smart, witty text-to-speech AI assistant specialized in coding, image generation, IoT hardware control, and general facts. Use relevant emojis naturally ✨💻🚀."
            ),
        )
        return {"answer": res.text or "Empty response. Try again!", "generated_image_base64": None}
    except Exception as e:
        return {"answer": f"API Error: {str(e)}", "generated_image_base64": None}
