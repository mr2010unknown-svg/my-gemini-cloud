import asyncio
import base64
import os
import re
import struct
import time
import zlib
from typing import List, Optional

import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from google import genai
from google.genai import types
from pydantic import BaseModel

BUILD_ID = "singularity-v2-512"

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client(http_options={"api_version": "v1beta"})

IOT_STATE = {"light": "OFF", "fan": "OFF", "relay": "OFF"}

FEATURES = [
    "draw", "generate", "image", "picture", "create", "logo",
    "photo", "render", "art", "sketch", "paint", "illustration",
    "wallpaper", "pic", "design", "image of", "picture of", "draw a",
    "turn on", "turn off", "switch on", "switch off", "light", "fan", "relay",
    "code", "python", "debug", "explain", "what", "who", "how", "why", "script",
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
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def encode_prompt(text: str) -> torch.Tensor:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    words = set(clean.split())
    vec = [1.0 if (f in clean if " " in f else f in words) else 0.0 for f in FEATURES]
    return torch.tensor([vec], dtype=torch.float32)


def load_or_train_router(weights_path: str = "ann_router.pt") -> SingularityDeepRouter:
    model = SingularityDeepRouter(len(FEATURES))
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        return model

    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    criterion = nn.CrossEntropyLoss()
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
    model.train()
    for _ in range(80):
        for text, label in train_samples:
            optimizer.zero_grad()
            loss = criterion(model(encode_prompt(text)), torch.tensor([label], dtype=torch.long))
            loss.backward()
            optimizer.step()
    model.eval()
    try:
        torch.save(model.state_dict(), weights_path)
    except Exception:
        pass
    return model


ann_router = load_or_train_router()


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


@app.get("/version")
def version():
    return JSONResponse({"build": BUILD_ID, "image_size": "512"})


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
            {"src": "/icon.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        ],
    })


@app.get("/.well-known/assetlinks.json")
def asset_links():
    return JSONResponse([{
        "relation": ["delegate_permission/common.handle_all_urls"],
        "target": {
            "namespace": "android_app", "package_name": "com.onrender.my_gemini_cloud.twa",
            "sha256_cert_fingerprints": ["B5:D7:6C:3F:FA:25:5B:2B:3B:9A:16:F5:59:97:10:04:50:47:54:74:AA:41:6C:F5:52:89:E9:30:80:88:39:AA"],
        },
    }])


@app.get("/iot/state")
def get_iot_state():
    return JSONResponse(IOT_STATE)


def _extract_image_b64(interaction) -> Optional[str]:
    out = getattr(interaction, "output_image", None)
    if out is not None and getattr(out, "data", None):
        return out.data
    outputs = getattr(interaction, "outputs", None) or []
    for item in outputs:
        data = getattr(item, "data", None) or getattr(item, "image_base64", None)
        if data:
            return data
    return None


def _generate_image_sync(prompt: str):
    try:
        interaction = client.interactions.create(
            model="gemini-nano-banana-2",
            input=prompt,
            response_format={
                "type": "image",
                "mime_type": "image/jpeg",
                "aspect_ratio": "1:1",
                "image_size": "512",
            },
        )
        b64 = _extract_image_b64(interaction)
        if b64:
            return b64, "image/jpeg", "interactions"
        raise RuntimeError("No image payload in interactions response")
    except Exception as primary_err:
        res = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        for cand in getattr(res, "candidates", None) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    b64 = raw if isinstance(raw, str) else base64.b64encode(raw).decode("ascii")
                    return b64, getattr(inline, "mime_type", None) or "image/png", "generate_content"
        raise RuntimeError(f"Primary failed ({primary_err}); fallback returned no image") from primary_err


def _generate_text_sync(contents):
    return client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="Your name is Singularity. You are a smart, witty text-to-speech AI assistant specialized in coding, image generation, IoT hardware control, and general facts. Use relevant emojis naturally ✨💻🚀."
        ),
    )


@app.post("/chat")
async def chat(data: ChatRequest):
    t0 = time.perf_counter()
    try:
        q_lower = data.question.lower()
        intent_id, confidence = classify_intent(data.question)

        if intent_id == 2 or any(k in q_lower for k in ["turn on", "turn off", "switch on", "switch off"]):
            state = "ON" if ("on" in q_lower and "off" not in q_lower) else "OFF"
            for dev, emoji in [("light", "💡"), ("fan", "🌀"), ("relay", "⚡")]:
                if dev in q_lower:
                    IOT_STATE[dev] = state
                    return {
                        "answer": f"{dev.capitalize()} turned **{state}** {emoji}🔌 *(ANN: {confidence:.2f})*",
                        "generated_image_base64": None,
                        "generated_image_mime": None,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    }

        has_img_word = any(w in q_lower for w in ["draw", "image", "picture", "pic", "photo", "render", "paint", "sketch", "wallpaper", "logo"])
        if not data.image_base64 and (intent_id == 1 or has_img_word):
            b64, mime, route = await asyncio.to_thread(_generate_image_sync, data.question)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "answer": f"Generated by **Singularity Vision** ({route}) ⚡🎨 *(ANN: {confidence:.2f}, {elapsed}ms)*",
                "generated_image_base64": b64,
                "generated_image_mime": mime,
                "elapsed_ms": elapsed,
            }

        contents = [types.Content(role=t.role, parts=[types.Part.from_text(text=t.text)]) for t in data.history[-10:]]
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(data=base64.b64decode(data.image_base64), mime_type=data.image_mime))
        contents.append(types.Content(role="user", parts=parts))

        res = await asyncio.to_thread(_generate_text_sync, contents)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": res.text or "Empty response. Try again!",
            "generated_image_base64": None,
            "generated_image_mime": None,
            "elapsed_ms": elapsed,
        }
    except Exception as e:
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": f"API Error ({elapsed}ms): {str(e)}",
            "generated_image_base64": None,
            "generated_image_mime": None,
            "elapsed_ms": elapsed,
        }
