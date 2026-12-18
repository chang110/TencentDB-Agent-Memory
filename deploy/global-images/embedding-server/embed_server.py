#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdai-embed: OpenAI-compatible embedding service (OpenVINO + Intel NPU, bge-large-zh-v1.5).

Endpoints
  GET  /health                readiness + model info (no auth)
  GET  /v1/models             OpenAI model list
  POST /v1/embeddings         OpenAI embeddings (Bearer auth when api_key is configured)
  POST /embeddings            alias of /v1/embeddings

Request body: {"input": "text" | ["text", ...], "model": "...", "dimensions": 1024, "encoding_format": "float"}
Response:     {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [...]}],
               "model": "...", "usage": {"prompt_tokens": N, "total_tokens": N}}

No application code from the original model owner is executed; this is a standalone
HTTP wrapper around the OpenVINO IR (model.xml) + HuggingFace tokenizer files.

Run (Windows, OpenVINO venv):
  pythonw.exe embed_server.py --config config.json
"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from urllib.parse import urlsplit

LOG = logging.getLogger("tdai-embed")

DEFAULTS = {
    "host": "0.0.0.0",
    "port": 18099,
    "model_xml": r"C:\Users\bqq_1\.hindsight\models\bge-large-zh-v1.5-openvino\model.xml",
    "tokenizer_path": "",  # default: directory containing model_xml
    "device": "NPU",
    "buckets": [128, 512],
    "max_tokens": 512,
    "pooling": "cls",
    "normalize": True,
    "cache_dir": r"C:\Users\bqq_1\.tdai-embed\cache",
    "api_key": "",
    "model_name": "bge-large-zh-v1.5-openvino",
    "log_file": "",
    "max_body_bytes": 32 * 1024 * 1024,
    "max_inputs": 2048,
}

ENV_OVERRIDES = {
    "EMBED_HOST": ("host", str),
    "EMBED_PORT": ("port", int),
    "EMBED_MODEL_XML": ("model_xml", str),
    "EMBED_TOKENIZER_PATH": ("tokenizer_path", str),
    "EMBED_DEVICE": ("device", str),
    "EMBED_BUCKETS": ("buckets", lambda v: [int(x) for x in v.replace(" ", "").split(",") if x]),
    "EMBED_MAX_TOKENS": ("max_tokens", int),
    "EMBED_POOLING": ("pooling", str),
    "EMBED_NORMALIZE": ("normalize", lambda v: v.strip().lower() in ("1", "true", "yes", "on")),
    "EMBED_CACHE_DIR": ("cache_dir", str),
    "EMBED_API_KEY": ("api_key", str),
    "EMBED_MODEL_NAME": ("model_name", str),
    "EMBED_LOG_FILE": ("log_file", str),
}


class Encoder:
    """Static-bucket OpenVINO encoder (CLS pooling + L2 normalize), serialized by a lock."""

    def __init__(self, cfg):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import numpy as np
        import openvino as ov
        from transformers import AutoTokenizer

        self._np = np
        self.cfg = cfg
        model_xml = cfg["model_xml"]
        tok_path = cfg["tokenizer_path"] or os.path.dirname(model_xml)
        device = cfg["device"]
        buckets = sorted({int(b) for b in cfg["buckets"] if int(b) > 0})
        if not buckets:
            buckets = [int(cfg["max_tokens"])]
        self.buckets = buckets
        self.max_tokens = max(1, min(int(cfg["max_tokens"]), buckets[-1]))
        self.pooling = str(cfg["pooling"]).lower()
        self.normalize = bool(cfg["normalize"])
        self.device = device
        self.dimensions = None
        self.lock = threading.Lock()

        t0 = time.time()
        core = ov.Core()
        available = list(core.available_devices)
        if device not in available:
            raise RuntimeError(f"OpenVINO device {device!r} not available; available={available}")
        cache_dir = cfg.get("cache_dir") or ""
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            core.set_property({"CACHE_DIR": cache_dir})
        LOG.info("loading tokenizer from %s", tok_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.compiled = {}
        for length in buckets:
            model = core.read_model(model_xml)
            model.reshape({"input_ids": [1, length], "attention_mask": [1, length]})
            self.compiled[length] = core.compile_model(model, device)
            LOG.info("compiled bucket=%d on %s (%.1fs elapsed)", length, device, time.time() - t0)
        # Warm up once so output dimensions are known before the first client request.
        _, warm_tokens = self.encode(["warmup"])
        LOG.info(
            "encoder ready: device=%s buckets=%s max_tokens=%d pooling=%s normalize=%s dims=%s (warmup %d tokens)",
            device, buckets, self.max_tokens, self.pooling, self.normalize, self.dimensions, warm_tokens,
        )

    def encode(self, texts):
        np = self._np
        vecs = []
        total_tokens = 0
        with self.lock:
            for text in texts:
                enc = self.tokenizer(
                    text, truncation=True, max_length=self.max_tokens, return_tensors="np"
                )
                ids = np.asarray(enc["input_ids"], dtype=np.int64)
                mask = np.asarray(enc["attention_mask"], dtype=np.int64)
                n = int(ids.shape[1])
                length = self.buckets[-1]
                for b in self.buckets:
                    if b >= n:
                        length = b
                        break
                if n > length:
                    ids = ids[:, :length]
                    mask = mask[:, :length]
                    n = length
                total_tokens += n
                if n < length:
                    pad = np.full((1, length - n), self.pad_id, dtype=np.int64)
                    ids = np.concatenate([ids, pad], axis=1)
                    mask = np.concatenate([mask, np.zeros((1, length - n), dtype=np.int64)], axis=1)
                compiled = self.compiled[length]
                outputs = compiled({"input_ids": ids, "attention_mask": mask})
                hidden = np.asarray(outputs[compiled.output(0)])
                if hidden.ndim == 3:
                    tok = hidden[0]
                    if self.pooling == "mean":
                        m = mask[0].astype(np.float32)[:, None]
                        vec = (tok.astype(np.float32) * m).sum(axis=0) / max(float(m.sum()), 1.0)
                    else:
                        vec = tok[0].astype(np.float32)
                elif hidden.ndim == 2:
                    vec = hidden[0].astype(np.float32)
                else:
                    raise RuntimeError(f"unexpected model output shape: {hidden.shape}")
                if self.dimensions is None:
                    self.dimensions = int(vec.shape[0])
                elif int(vec.shape[0]) != self.dimensions:
                    raise RuntimeError(f"inconsistent embedding dim {vec.shape[0]} != {self.dimensions}")
                if self.normalize:
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec = vec / norm
                vecs.append(np.asarray(vec, dtype=np.float32))
        return [v.tolist() for v in vecs], total_tokens


class BodyTooLarge(Exception):
    pass


class EmbedServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, addr, handler, cfg):
        self.cfg = cfg
        self.model_name = cfg["model_name"]
        self.api_key = cfg["api_key"] or ""
        self.encoder = None
        self.load_error = None
        self.started_at = time.time()
        self.state_lock = threading.Lock()
        super().__init__(addr, handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tdai-embed-openvino/1.0"
    server: EmbedServer

    def log_message(self, fmt, *args):
        LOG.info("%s - %s", self.address_string(), fmt % args)

    # ---- plumbing -------------------------------------------------------
    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def _error(self, status, message, err_type="invalid_request_error", code=None, extra_headers=None):
        self._send_json(
            status,
            {"error": {"message": message, "type": err_type, "param": None, "code": code}},
            extra_headers=extra_headers,
        )

    def _authorized(self):
        key = self.server.api_key
        if not key:
            return True
        hdr = self.headers.get("Authorization", "") or ""
        parts = hdr.split(None, 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else ""
        return bool(token) and hmac.compare_digest(token.encode("utf-8"), key.encode("utf-8"))

    def _path(self):
        return urlsplit(self.path).path.rstrip("/") or "/"

    def _state(self):
        with self.server.state_lock:
            return self.server.encoder, self.server.load_error

    # ---- GET ------------------------------------------------------------
    def do_GET(self):
        path = self._path()
        if path in ("/health", "/healthz", "/v1/health"):
            enc, err = self._state()
            if enc is not None:
                self._send_json(200, {
                    "status": "ok",
                    "ready": True,
                    "model": self.server.model_name,
                    "dimensions": enc.dimensions,
                    "device": enc.device,
                    "backend": "openvino",
                    "buckets": enc.buckets,
                    "max_tokens": enc.max_tokens,
                    "pooling": enc.pooling,
                    "normalize": enc.normalize,
                    "uptime_s": round(time.time() - self.server.started_at, 1),
                })
            elif err:
                self._send_json(503, {"status": "error", "ready": False, "error": err})
            else:
                self._send_json(
                    503,
                    {"status": "loading", "ready": False, "model": self.server.model_name},
                    extra_headers={"Retry-After": "5"},
                )
            return
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                self._error(401, "Invalid or missing API key.", "authentication_error", "invalid_api_key")
                return
            self._send_json(200, {"object": "list", "data": [{
                "id": self.server.model_name,
                "object": "model",
                "created": int(self.server.started_at),
                "owned_by": "local",
            }]})
            return
        if path == "/":
            self._send_json(200, {
                "name": "tdai-embed",
                "model": self.server.model_name,
                "endpoints": ["/health", "/v1/models", "/v1/embeddings"],
            })
            return
        self._error(404, f"Unknown path: {path}", "invalid_request_error", "not_found")

    # ---- POST -----------------------------------------------------------
    def do_POST(self):
        path = self._path()
        if path not in ("/v1/embeddings", "/embeddings"):
            self._error(404, f"Unknown path: {path}", "invalid_request_error", "not_found")
            return
        if not self._authorized():
            self._error(401, "Invalid or missing API key (expected 'Authorization: Bearer <key>').",
                        "authentication_error", "invalid_api_key")
            return
        enc, err = self._state()
        if enc is None:
            if err:
                self._error(503, f"Embedding model failed to load: {err}", "server_error")
            else:
                self._error(503, "Embedding model is still loading; retry shortly.", "server_error",
                            extra_headers={"Retry-After": "5"})
            return

        # Read body (Content-Length only; Node fetch sends Content-Length for JSON strings).
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len) if raw_len is not None else 0
        except ValueError:
            length = 0
        limit = int(self.server.cfg["max_body_bytes"])
        if length <= 0:
            self._error(400, "Request body is empty (expected JSON with an 'input' field).")
            return
        if length > limit:
            self._error(413, f"Request body too large ({length} bytes > {limit}).", "invalid_request_error")
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._error(400, f"Invalid JSON body: {e}")
            return
        if not isinstance(body, dict):
            self._error(400, "Request body must be a JSON object.")
            return

        raw_input = body.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and raw_input and all(isinstance(x, str) for x in raw_input):
            texts = raw_input
        else:
            self._error(400, "'input' must be a non-empty string or a non-empty array of strings.")
            return
        max_inputs = int(self.server.cfg["max_inputs"])
        if len(texts) > max_inputs:
            self._error(400, f"Too many inputs ({len(texts)} > {max_inputs}).")
            return

        encoding_format = body.get("encoding_format") or "float"
        if encoding_format == "base64":
            self._error(400, "encoding_format 'base64' is not supported; use 'float'.")
            return
        if encoding_format != "float":
            self._error(400, f"Unsupported encoding_format: {encoding_format!r}; use 'float'.")
            return

        dims = body.get("dimensions")
        if dims is not None:
            if isinstance(dims, bool) or not isinstance(dims, int) or dims != enc.dimensions:
                self._error(400, f"Invalid 'dimensions': this model produces {enc.dimensions}-dimensional embeddings only.")
                return

        model = body.get("model")
        if model is not None and not isinstance(model, str):
            self._error(400, "'model' must be a string.")
            return

        t0 = time.time()
        try:
            vectors, tokens = enc.encode(texts)
        except Exception as e:
            LOG.error("inference failed: %s\n%s", e, traceback.format_exc())
            self._error(500, "Embedding inference failed.", "server_error")
            return
        elapsed_ms = (time.time() - t0) * 1000.0
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
        self._send_json(200, {
            "object": "list",
            "data": data,
            "model": self.server.model_name,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        })
        LOG.info("embeddings n=%d tokens=%d dims=%d %.1fms", len(texts), tokens, len(vectors[0]) if vectors else 0, elapsed_ms)


def setup_logging(cfg):
    handlers = []
    log_file = cfg.get("log_file") or ""
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"))
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    if not handlers:
        handlers.append(logging.NullHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def load_config(argv=None):
    ap = argparse.ArgumentParser(description="OpenAI-compatible OpenVINO embedding server")
    ap.add_argument("--config", default=os.environ.get("EMBED_CONFIG", ""), help="path to JSON config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--api-key")
    ap.add_argument("--device")
    ap.add_argument("--log-file")
    ap.add_argument("--cache-dir")
    ap.add_argument("--model-xml")
    args = ap.parse_args(argv)

    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config, "r", encoding="utf-8-sig") as f:
            file_cfg = json.load(f)
        if not isinstance(file_cfg, dict):
            raise SystemExit("config file must contain a JSON object")
        unknown = set(file_cfg) - set(DEFAULTS)
        if unknown:
            raise SystemExit(f"unknown config keys: {sorted(unknown)}")
        cfg.update(file_cfg)
    for env, (key, conv) in ENV_OVERRIDES.items():
        v = os.environ.get(env)
        if v is not None and v != "":
            cfg[key] = conv(v)
    for k in ("host", "port", "api_key", "device", "log_file", "cache_dir", "model_xml"):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    cfg["port"] = int(cfg["port"])
    cfg["max_tokens"] = int(cfg["max_tokens"])
    cfg["max_body_bytes"] = int(cfg["max_body_bytes"])
    cfg["max_inputs"] = int(cfg["max_inputs"])
    cfg["buckets"] = [int(b) for b in cfg["buckets"]]
    cfg["normalize"] = bool(cfg["normalize"])
    if not cfg.get("tokenizer_path"):
        cfg["tokenizer_path"] = os.path.dirname(cfg["model_xml"])
    return cfg


def main(argv=None):
    cfg = load_config(argv)
    setup_logging(cfg)
    try:
        server = EmbedServer((cfg["host"], int(cfg["port"])), Handler, cfg)
    except OSError as e:
        LOG.error("cannot bind %s:%s: %s", cfg["host"], cfg["port"], e)
        return 1
    LOG.info("tdai-embed listening on http://%s:%d (pid=%d, auth=%s)",
             cfg["host"], int(cfg["port"]), os.getpid(), "on" if cfg.get("api_key") else "off")

    def _load():
        try:
            t0 = time.time()
            enc = Encoder(cfg)
            with server.state_lock:
                server.encoder = enc
            LOG.info("model loaded and ready in %.1fs", time.time() - t0)
        except Exception as e:
            LOG.error("model load failed: %s\n%s", e, traceback.format_exc())
            with server.state_lock:
                server.load_error = f"{type(e).__name__}: {e}"

    threading.Thread(target=_load, name="model-loader", daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        LOG.info("shutting down (KeyboardInterrupt)")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
