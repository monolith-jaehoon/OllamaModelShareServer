## Ollama Model Share Server

A minimal HTTP-only server to share locally downloaded Ollama models so other clients can pull them using `ollama pull`.

### Defaults
- HTTP only (no TLS/auth).

### How to run
Run the app directly without an external runner:
```bash
python main.py
```

Environment overrides (optional):
```bash
MODEL_ROOT=/custom/path/.ollama/models PORT=8080 BIND_HOST=0.0.0.0 python main.py
```

### Client usage (pull)
Use the Ollama client to pull from this registry. Because it’s HTTP-only, pass `--insecure`.

```bash
ollama pull <server-host>:<port>/library/<model>:<tag> --insecure

# Example
ollama pull 10.0.0.10:8080/library/llama3:latest --insecure
```

Notes:
- This server is read-only. It only serves existing models.
- Range requests are supported for large blobs.


