"""Standalone Qwen image generation and editing with ComfyUI."""
import argparse
import copy
import csv
import hashlib
import io
import json
import re
import time
import uuid
from pathlib import Path, PurePosixPath

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parent
SERVER = "http://127.0.0.1:8188"
WORKFLOWS = {
    "t2i": ROOT / "workflows" / "qwen_image_2512_workflow.json",
    "it2i": ROOT / "workflows" / "qwen_image_edit_workflow.json",
}
WORKFLOW_INPUTS = {
    "t2i": {"prompt": "9.text", "seed": "11.seed"},
    "it2i": {"prompt": "9.prompt", "seed": "18.seed", "image": "7.image"},
}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bind(graph, address, value):
    node, sep, key = address.partition(".")
    if not sep or node not in graph or key not in graph[node]["inputs"]:
        raise ValueError(f"Invalid binding: {address}")
    old = graph[node]["inputs"][key]
    if type(old) is not type(value):
        raise ValueError(f"{address} must be a literal {type(value).__name__} input")
    graph[node]["inputs"][key] = value


class ExecutionError(RuntimeError):
    pass


class Client:
    def __init__(self, server, prefix):
        self.base = server.rstrip("/") + ("/api" if prefix == "api" else "")
        self.session = requests.Session()
        self.client_id = str(uuid.uuid4())

    def call(self, method, route, **kwargs):
        r = self.session.request(method, self.base + route, timeout=30, **kwargs)
        r.raise_for_status()
        return r

    def upload(self, path):
        name = sha(path.read_bytes()) + path.suffix.lower()
        with path.open("rb") as f:
            result = self.call("POST", "/upload/image", files={"image": (name, f)},
                               data={"type": "input", "overwrite": "false"}).json()
        if result.get("type", "input") != "input":
            raise ValueError("Unexpected upload type")
        return str(PurePosixPath(result.get("subfolder", ""), result["name"]))

    def submit(self, graph):
        r = self.call("POST", "/prompt",
                      json={"prompt": graph, "client_id": self.client_id}).json()
        if not r.get("prompt_id") or r.get("node_errors"):
            raise RuntimeError(f"Workflow rejected: {r}")
        return r["prompt_id"]

    def wait(self, job_id, output_nodes, timeout, interval):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                item = self.call("GET", f"/history/{job_id}").json().get(job_id)
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(interval)
                continue
            if item:
                status = item.get("status", {})
                if status.get("status_str") in ("error", "interrupted") or any(
                    isinstance(e, list) and e and e[0] in ("execution_error", "execution_interrupted")
                    for e in status.get("messages", [])
                ):
                    raise ExecutionError(str(status))
                if status.get("completed") is True or status.get("status_str") == "success":
                    images = [image for node in output_nodes
                              for image in item.get("outputs", {}).get(node, {}).get("images", [])]
                    images = [i for i in images if i.get("type") == "output" and i.get("filename")]
                    if not images:
                        raise ExecutionError("No saved images from SaveImage nodes")
                    return images
            time.sleep(interval)
        raise TimeoutError("History timeout; server job may still be running")

    def download(self, info, target):
        r = self.call("GET", "/view", params={k: info.get(k, "") for k in ("filename", "subfolder", "type")})
        with Image.open(io.BytesIO(r.content)) as img:
            img.load()
            tmp = target.with_suffix(".tmp")
            img.save(tmp, format="PNG")
            tmp.replace(target)


def read_rows(path, mode, root):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "prompt"} | ({"image"} if mode == "it2i" else set())
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Required columns: {sorted(required)}")
        seen = set()
        for line, row in enumerate(reader, 2):
            key, prompt = ((row.get(k) or "").strip() for k in ("id", "prompt"))
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", key) or key.casefold() in seen or not prompt:
                raise ValueError(f"Line {line}: duplicate/invalid ID or empty prompt")
            seen.add(key.casefold())
            source = None
            if mode == "it2i":
                source = (root / (row.get("image") or "")).resolve()
                if not source.is_relative_to(root.resolve()) or not source.is_file():
                    raise ValueError(f"Line {line}: missing image or outside image root")
                with Image.open(source) as im:
                    im.verify()
            yield key, prompt, source


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["t2i", "it2i"], required=True)
    for name in ("csv", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--image-root", type=Path, help="Image directory (default: CSV parent)")
    p.add_argument("--server", default=SERVER)
    p.add_argument("--api-prefix", choices=["", "api"], default="")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--poll", type=float, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    a = p.parse_args(argv)
    if a.samples < 1 or not 0 <= a.seed <= a.seed + a.samples - 1 < 2**64 or min(a.timeout, a.poll) <= 0:
        p.error("Invalid seed, samples or timing")
    inputs = WORKFLOW_INPUTS[a.mode]
    a.prompt_input, a.seed_input, a.image_input = inputs["prompt"], inputs["seed"], inputs.get("image")
    raw = WORKFLOWS[a.mode].read_bytes()
    graph = json.loads(raw)
    if not isinstance(graph, dict) or not graph or not all(
        isinstance(v, dict) and "class_type" in v and isinstance(v.get("inputs"), dict) for v in graph.values()
    ):
        p.error("Expected API-format workflow JSON")
    output_nodes = sorted(node for node, spec in graph.items() if spec["class_type"] == "SaveImage")
    if not output_nodes:
        p.error("Workflow must contain at least one SaveImage node")
    check = copy.deepcopy(graph)
    bind(check, a.prompt_input, "test")
    bind(check, a.seed_input, a.seed)
    if a.image_input:
        bind(check, a.image_input, "test.png")
    rows = list(read_rows(a.csv, a.mode, a.image_root or a.csv.resolve().parent))
    if not rows:
        p.error("CSV has no rows")
    if a.dry_run:
        print(f"Validated {len(rows)} rows / {len(rows)*a.samples} tasks; no requests sent")
        return 0
    a.output_dir.mkdir(parents=True, exist_ok=True)
    path = a.output_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    c = Client(a.server, a.api_prefix)
    failures = 0
    try:
        for key, prompt, source in rows:
            for index in range(a.samples):
                seed = a.seed + index
                job_key = f"{key}--{seed}"
                fingerprint = sha(json.dumps([a.mode, key, prompt, seed, sha(raw),
                    sha(source.read_bytes()) if source else None, a.prompt_input, a.seed_input,
                    a.image_input, output_nodes[0] if len(output_nodes) == 1 else output_nodes, c.base], ensure_ascii=False).encode())
                job = manifest.get(job_key, {})
                if job and job.get("fingerprint") != fingerprint:
                    raise ValueError(f"{job_key}: settings changed; use a new output directory")
                if job.get("status") == "success" and job.get("files") and all(
                    (a.output_dir / f).is_file() for f in job["files"]
                ):
                    continue
                if job.get("status") == "submitting" or (job.get("status") == "failed" and not a.retry_failed):
                    print(f"{job_key}: prior failure/uncertain submission; inspect manifest")
                    failures += 1
                    continue
                job = dict(job, fingerprint=fingerprint, id=key, seed=seed)
                manifest[job_key] = job
                stage = "prepare"
                try:
                    if not job.get("prompt_id") or job.get("status") == "failed":
                        job.pop("prompt_id", None)
                        work = copy.deepcopy(graph)
                        bind(work, a.prompt_input, prompt)
                        bind(work, a.seed_input, seed)
                        if source:
                            stage = "upload"
                            bind(work, a.image_input, c.upload(source))
                        stage = "submit"
                        job.update(status="submitting", stage=stage)
                        write_json(path, manifest)
                        job["prompt_id"] = c.submit(work)
                        job.update(status="submitted")
                        write_json(path, manifest)
                    stage = "execute"
                    images = c.wait(job["prompt_id"], output_nodes, a.timeout, a.poll)
                    stage = "download"
                    files = []
                    for n, image in enumerate(images, 1):
                        name = f"{job_key}--{n:02d}.png"
                        c.download(image, a.output_dir / name)
                        files.append(name)
                    job.update(status="success", stage="complete", files=files)
                    job.pop("error", None)
                except Exception as e:
                    state = ("submitting" if stage == "submit" else
                             "failed" if isinstance(e, ExecutionError) or not job.get("prompt_id")
                             else "submitted")
                    job.update(status=state, stage=stage, error=str(e))
                    failures += 1
                write_json(path, manifest)
                print(f"{job_key}: {job['status']}")
    finally:
        c.session.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
