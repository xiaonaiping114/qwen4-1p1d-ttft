#!/usr/bin/env python3
"""aiohttp static image server for multimodal perf testing."""
import os
from aiohttp import web

IMG_DIR = os.environ.get("IMG_DIR", "/rsi/eval/datasets/images_512x512")
PORT = int(os.environ.get("IMG_PORT", "8888"))


async def img_handler(request: web.Request) -> web.StreamResponse:
    name = request.match_info["name"]
    if not name.startswith("img_") or ".." in name or "/" in name:
        raise web.HTTPNotFound()
    path = os.path.join(IMG_DIR, name)
    if not os.path.isfile(path):
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={"Content-Type": "image/jpeg"})


async def count_handler(request: web.Request) -> web.Response:
    n = len([f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")])
    return web.json_response({"count": n, "img_dir": IMG_DIR})


app = web.Application()
app.router.add_get("/count", count_handler)
app.router.add_get("/{name}", img_handler)

if __name__ == "__main__":
    print(f"[img_server] serving {IMG_DIR} on 127.0.0.1:{PORT}", flush=True)
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)
