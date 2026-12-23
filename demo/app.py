import asyncio
import json
import logging
import os
import re
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from instancerig.InstanceRig import InstanceRig

MAX_UPLOAD_MIB = int(os.getenv("MAX_UPLOAD_MIB", "100"))
MAX_UPLOAD = MAX_UPLOAD_MIB * 1024**2
MAX_EXTRACTED_MIB = min(300, MAX_UPLOAD_MIB * 4)
TOO_LARGE = f"Choose a file up to {MAX_UPLOAD_MIB} MiB."
GLB = "model/gltf-binary"


def check_glb(file):
    # Open3D may resolve external references on the host. Only accept embedded assets.
    try:
        magic, version, length, size, kind = struct.unpack("<4sIII4s", file.read(20))
        if magic != b"glTF" or version != 2 or kind != b"JSON" or size > MAX_UPLOAD:
            raise ValueError
        document = json.loads(file.read(size))
        if not isinstance(document, dict) or not document.get("meshes") or file.seek(0, 2) != length:
            raise ValueError
        for item in document.get("buffers", []) + document.get("images", []):
            if "uri" in item and not item["uri"].startswith("data:"):
                raise HTTPException(422, "Embed all images and buffers in the GLB.")
    except (ValueError, TypeError, AttributeError, struct.error) as error:
        raise HTTPException(422, "Expected a binary glTF 2.0 model.") from error
    file.seek(0)


def unpack_obj(file, folder: Path) -> Path:
    with ZipFile(file) as archive:
        entries = archive.infolist()
        if len(entries) > 512 or sum(item.file_size for item in entries) > MAX_EXTRACTED_MIB * 1024**2:
            raise HTTPException(413, f"ZIP exceeds 512 entries or {MAX_EXTRACTED_MIB} MiB unpacked.")
        models = []
        for item in entries:
            name = item.filename.replace("\\", "/")
            path = Path(name)
            if item.is_dir() or "__MACOSX" in path.parts or path.name.startswith("._"):
                continue
            if name.startswith("/") or ":" in name or ".." in path.parts or item.flag_bits & 1:
                raise HTTPException(422, "Use relative paths and unencrypted files in the ZIP.")
            suffix = path.suffix.lower()
            if suffix not in {".obj", ".mtl", ".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp"}:
                continue
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest)
            if suffix == ".obj":
                models.append(target)
            if suffix in {".obj", ".mtl"}:
                check_references(target)
        if len(models) != 1:
            raise HTTPException(422, "Include exactly one OBJ in the ZIP with its materials and textures.")
        return models[0]


def check_references(path: Path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            key, value = fields
            if key.lower() == "mtllib" or key.lower().startswith(("map_", "bump", "disp", "decal", "refl", "norm")):
                # Texture options can precede the path, e.g. map_Kd -s 1 1 1 texture.png.
                name = value.replace("\\", "/").replace('"', "").replace("'", "")
                if re.search(r":|(?:^|\s)/|(?:^|[\s/])\.\.(?:/|$)", name):
                    raise HTTPException(422, "Use local material and texture paths inside the ZIP.")
                if key.lower() == "mtllib" and not name.lower().endswith(".mtl"):
                    raise HTTPException(422, "Use an MTL file for OBJ materials.")


def process(rigger: InstanceRig, upload: UploadFile, t_pose: bool) -> bytes:
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        source = folder / "input.glb"
        output = folder / "rigged.glb"
        if upload.filename.lower().endswith(".zip"):
            try:
                source = unpack_obj(upload.file, folder)
            except (
                BadZipFile,
                FileExistsError,
                NotADirectoryError,
                IsADirectoryError,
                UnicodeError,
                NotImplementedError,
            ) as error:
                raise HTTPException(422, "Invalid ZIP. Use a ZIP with a UTF-8 OBJ and its assets.") from error
        else:
            check_glb(upload.file)
            with source.open("wb") as dest:
                shutil.copyfileobj(upload.file, dest)
        rigger.t_pose = t_pose
        try:
            rigger.auto_rig(source, output)
        except (ValueError, RuntimeError) as error:
            logging.warning("Rigging failed: %s", error)
            raise HTTPException(
                422, "Could not rig this mesh. Check the textures, pose and facing direction."
            ) from error
        return output.read_bytes()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Keep rendering and inference on one worker. InstanceRig holds per-mesh state.
    with ThreadPoolExecutor(max_workers=1) as worker:
        app.state.worker = worker
        app.state.rigger = InstanceRig()
        app.state.slots = asyncio.Semaphore(3)  # One active job and two waiting.
        yield
    app.state.rigger.body_pix.release()


app = FastAPI(title="Instance Rig", lifespan=lifespan)


@app.middleware("http")
async def limit_uploads(request: Request, call_next):
    # Reject excess work before FastAPI spools multipart files to disk.
    if request.method != "POST" or request.url.path != "/rig":
        return await call_next(request)
    length = request.headers.get("content-length", "")
    if not length.isdigit() or "transfer-encoding" in request.headers:
        return JSONResponse({"detail": "Send the upload with a Content-Length header."}, 411)
    if int(length) > MAX_UPLOAD + 64 * 1024:  # Allow for multipart headers.
        return JSONResponse({"detail": TOO_LARGE}, 413)
    if app.state.slots.locked():
        return JSONResponse({"detail": "Queue full. Try again shortly."}, 429, headers={"Retry-After": "5"})
    async with app.state.slots:
        return await call_next(request)


class RigRequest(BaseModel):
    file: UploadFile = Field(description="A self-contained GLB or a ZIP with one OBJ, its MTL and textures.")
    t_pose: bool = Field(default=True, description="Correct to a T-pose. Set to false to keep the original pose.")


@app.post(
    "/rig",
    summary="Rig a character",
    response_class=Response,
    responses={
        200: {"description": "Rigged GLB", "content": {GLB: {"schema": {"type": "string", "format": "binary"}}}},
        411: {"description": "Content-Length required"},
        413: {"description": "Upload or archive too large"},
        415: {"description": "Unsupported file type"},
        429: {"description": "Queue full"},
    },
)
async def rig(form: RigRequest = Form(media_type="multipart/form-data")):
    """Use a full-body A- or T-pose facing +Z with +Y up."""
    file = form.file
    if not file.filename or not file.filename.lower().endswith((".glb", ".zip")):
        raise HTTPException(415, "Choose a GLB or ZIP file.")
    if file.size and file.size > MAX_UPLOAD:
        raise HTTPException(413, TOO_LARGE)
    data = await asyncio.get_running_loop().run_in_executor(
        app.state.worker, process, app.state.rigger, file, form.t_pose
    )
    return Response(
        data,
        media_type=GLB,
        headers={"Content-Disposition": 'attachment; filename="rigged.glb"', "Cache-Control": "no-store"},
    )


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
