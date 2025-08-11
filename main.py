import os
import re
import hashlib
from pathlib import Path
from typing import Iterator, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn


def get_env_path(name: str, default: str) -> Path:
    value = os.environ.get(name, default)
    return Path(os.path.expanduser(value)).resolve()


def resolve_model_root() -> Path:
    # Resolve the model root with the following precedence:
    # 1) explicit env
    env_value = os.environ.get("MODEL_ROOT")
    if env_value:
        return Path(os.path.expanduser(env_value)).resolve()
    # 2) system-wide default commonly used by packaged Ollama installations
    system_root = Path("/usr/share/ollama/.ollama/models")
    if system_root.exists():
        return system_root.resolve()
    # 3) user home fallback
    user_root = Path(os.path.expanduser("~/.ollama/models"))
    if user_root.exists():
        return user_root.resolve()
    # 4) final fallback to system path per convention (even if it does not exist yet)
    return system_root


MODEL_ROOT: Path = resolve_model_root()
REGISTRY_PREFIX: str = os.environ.get("REGISTRY_PREFIX", "registry.ollama.ai")


app = FastAPI(title="Ollama Model Share Server", version="0.1.0")

# Allow only safe single-segment names: letters, numbers, dot, underscore, dash
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_segment(param_name: str, value: str) -> None:
    if not _SAFE_SEGMENT_RE.fullmatch(value or ""):
        raise HTTPException(status_code=400, detail=f"Invalid {param_name}")


def ensure_under(base: Path, target: Path) -> Path:
    """Ensure target (resolved) is within base (resolved), return resolved path.

    Prevents directory traversal or escaping the configured model root.
    """
    try:
        base_resolved = base.resolve()
        target_resolved = target.resolve()
        target_resolved.relative_to(base_resolved)
        return target_resolved
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid path") from exc


@app.api_route("/v2", methods=["GET", "HEAD"])
async def v2_root_no_slash(request: Request):
    # Serve both /v2 and /v2/ to avoid implicit framework redirects that may
    # confuse some clients expecting a direct 200/HEAD.
    if request.method == "HEAD":
        return Response(status_code=200)
    return JSONResponse({})


@app.api_route("/v2/", methods=["GET", "HEAD"])
async def v2_root(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    return JSONResponse({})


def manifest_path(namespace: str, name: str, ref: str) -> Path:
    # ~/.ollama/models/manifests/<registry>/<namespace>/<name>/<ref>
    _validate_segment("namespace", namespace)
    _validate_segment("name", name)
    _validate_segment("ref", ref)
    path = MODEL_ROOT / "manifests" / REGISTRY_PREFIX / namespace / name / ref
    return ensure_under(MODEL_ROOT, path)


def blob_path(digest: str) -> Path:
    # Basic traversal guard
    if "/" in digest or ".." in digest:
        raise HTTPException(status_code=400, detail="Invalid digest")

    # Accept only sha256:<hex> in the URL and map to filesystem sha256-<hex>.
    if not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
        raise HTTPException(status_code=400, detail="Invalid digest format (expect sha256:<hex>)")
    hex_part = digest.split(":", 1)[1]
    path = MODEL_ROOT / "blobs" / f"sha256-{hex_part}"
    return ensure_under(MODEL_ROOT, path)


def parse_range(range_header: str, file_size: int) -> Optional[Tuple[int, int]]:
    """Parse a simple bytes Range header.

    Returns (start, end) inclusive or None if invalid/unsatisfiable.
    Supports single range forms:
    - bytes=start-end
    - bytes=start-
    - bytes=-suffix
    """
    m = re.match(r"bytes=([^,]+)$", range_header)
    if not m:
        return None
    spec = m.group(1).strip()
    if "-" not in spec:
        return None
    start_str, end_str = spec.split("-", 1)
    if start_str == "" and end_str == "":
        return None
    if start_str == "":
        # suffix length
        suffix = int(end_str)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
        return (start, end)
    start = int(start_str)
    if end_str == "":
        end = file_size - 1
    else:
        end = int(end_str)
    if start > end or start >= file_size:
        return None
    end = min(end, file_size - 1)
    return (start, end)


def file_iter(path: Path, start: int = 0, end: Optional[int] = None, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
    """Iterate file bytes from start..end (inclusive) in chunks.

    Designed for large blob streaming without loading into memory.
    """
    size = path.stat().st_size
    actual_end = size - 1 if end is None else end
    with path.open("rb") as f:
        f.seek(start)
        bytes_remaining = actual_end - start + 1
        while bytes_remaining > 0:
            read_len = min(chunk_size, bytes_remaining)
            data = f.read(read_len)
            if not data:
                break
            yield data
            bytes_remaining -= len(data)


@app.get("/v2/{namespace}/{name}/manifests/{ref}")
async def get_manifest(namespace: str, name: str, ref: str) -> Response:
    path = manifest_path(namespace, name, ref)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Manifest not found")
    data = path.read_bytes()
    manifest_digest = hashlib.sha256(data).hexdigest()
    headers = {
        "Docker-Content-Digest": f"sha256:{manifest_digest}",
        "ETag": f'"sha256:{manifest_digest}"',
        "Content-Length": str(len(data)),
    }
    # Use OCI manifest media type; adjust if future clients require a variant.
    return Response(content=data, media_type="application/vnd.oci.image.manifest.v1+json", headers=headers)


@app.head("/v2/{namespace}/{name}/manifests/{ref}")
async def head_manifest(namespace: str, name: str, ref: str) -> Response:
    path = manifest_path(namespace, name, ref)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Manifest not found")
    data = path.read_bytes()
    size = len(data)
    manifest_digest = hashlib.sha256(data).hexdigest()
    headers = {
        "Content-Type": "application/vnd.oci.image.manifest.v1+json",
        "Content-Length": str(size),
        "Docker-Content-Digest": f"sha256:{manifest_digest}",
        "ETag": f'"sha256:{manifest_digest}"',
    }
    return Response(status_code=200, headers=headers)


@app.get("/v2/{namespace}/{name}/blobs/{digest}")
async def get_blob(request: Request, namespace: str, name: str, digest: str) -> Response:
    # namespace/name are part of the URL shape for client compatibility, but are
    # not used to compute the blob path (blobs are content-addressed by digest).
    path = blob_path(digest)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Blob not found")

    file_size = path.stat().st_size

    range_header = request.headers.get("range") or request.headers.get("Range")
    if range_header:
        rng = parse_range(range_header, file_size)
        if rng is None:
            # Unsatisfiable
            headers = {"Content-Range": f"bytes */{file_size}"}
            return Response(status_code=416, headers=headers)
        start, end = rng
        content_length = end - start + 1
        headers = {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_length),
            "ETag": f'"{digest}"',
        }
        # Compatibility for Ollama client bug: requires Location even on 200/206
        # See: https://github.com/ollama/ollama/issues/6308
        headers["Location"] = str(request.url)
        return StreamingResponse(
            file_iter(path, start=start, end=end),
            status_code=206,
            headers=headers,
            media_type="application/octet-stream",
        )

    headers = {
        "Content-Type": "application/octet-stream",
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "ETag": f'"{digest}"',
    }
    # Compatibility for Ollama client bug: requires Location even on 200
    # See: https://github.com/ollama/ollama/issues/6308
    headers["Location"] = str(request.url)
    return StreamingResponse(
        file_iter(path, start=0, end=None),
        status_code=200,
        headers=headers,
        media_type="application/octet-stream",
    )


@app.head("/v2/{namespace}/{name}/blobs/{digest}")
async def head_blob(request: Request, namespace: str, name: str, digest: str) -> Response:
    path = blob_path(digest)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Blob not found")
    file_size = path.stat().st_size
    headers = {
        "Content-Type": "application/octet-stream",
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "ETag": f'"{digest}"',
    }
    # Compatibility for Ollama client bug: requires Location even on 200
    # See: https://github.com/ollama/ollama/issues/6308
    headers["Location"] = str(request.url)
    return Response(status_code=200, headers=headers)


def _get_bind_config() -> tuple[str, int]:
    host = os.environ.get("BIND_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port_str = os.environ.get("PORT", "8080").strip() or "8080"
    try:
        port = int(port_str)
    except ValueError as exc:
        raise RuntimeError("Invalid PORT environment value") from exc
    return host, port


def main() -> None:
    host, port = _get_bind_config()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

