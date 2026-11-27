"""Wan 2.2 14B image-to-video on a headless ComfyUI.

Host-neutral: http_server.py (Runware Serverless / plain Docker) and runpod_handler.py
both call startup() once and generate(payload) per job.
"""
import base64
import glob
import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

COMFY_DIR = os.environ.get("COMFY_DIR", "/opt/ComfyUI")
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
COMFY_URL = "http://127.0.0.1:%d" % COMFY_PORT
# Weights come from Runpod's cached-model mount. Motion LoRAs stay on container disk so a detached volume
# does not take them with it. Off Runpod, both live under MODELS_DIR and the weights are downloaded.
MODELS_DIR = os.environ.get("MODELS_DIR") or "/models"
HF_DIR = os.path.join(MODELS_DIR, "hf")
USER_LORA_DIR = os.environ.get("USER_LORA_DIR") or os.path.join(MODELS_DIR, "user_loras")
HF_CACHE_ROOT = os.environ.get("HF_CACHE_ROOT", "/runpod-volume/huggingface-cache/hub")
WAN_HF_REPO = os.environ.get("WAN_HF_REPO", "companion-studio/wan-2.2-i2v")
WORK_DIR = os.environ.get("WORK_DIR", "/tmp/wan")
INPUT_DIR = os.path.join(WORK_DIR, "input")
OUTPUT_DIR = os.path.join(WORK_DIR, "output")
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "840"))
PRECISION = os.environ.get("WAN_PRECISION", "fp8").lower()
UA = "wan-video-worker/1.0"

if PRECISION not in ("fp8", "fp16"):
    raise SystemExit("WAN_PRECISION must be fp8 or fp16")
_UNET_SUFFIX = "fp8_scaled" if PRECISION == "fp8" else "fp16"
MODELS = {
    "high": ("diffusion_models", "wan2.2_i2v_high_noise_14B_%s.safetensors" % _UNET_SUFFIX),
    "low": ("diffusion_models", "wan2.2_i2v_low_noise_14B_%s.safetensors" % _UNET_SUFFIX),
    "text": ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    "vae": ("vae", "wan_2.1_vae.safetensors"),
}
# v1 is the original 4-step pair. distill is lightx2v/Wan2.2-Distill-Loras, October 2026 I2V pair.
SPEED_LORA_FILES = {
    "v1": ("wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
           "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
    "distill": ("wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
                "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"),
}
HF_SPLIT = os.path.join(HF_DIR, "split_files")

# Wan's own default negative prompt (from ComfyUI's official Wan 2.2 template). Ignored at CFG 1.
DEFAULT_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
                    "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
                    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_LORA_BYTES = 3 * 1024 * 1024 * 1024
MAX_LORAS = 6

_comfy_proc = None
_job_lock = threading.Lock()
_lora_lock = threading.Lock()
_client_id = str(uuid.uuid4())


class JobError(Exception):
    """A job failed for a reason worth showing to the caller."""


def log(msg):
    sys.stdout.write("[wan] %s\n" % msg)
    sys.stdout.flush()


# ---------- startup ----------
def _on_runpod():
    return bool(os.environ.get("RUNPOD_ENDPOINT_ID"))


def _weight_files():
    rows = list(MODELS.values())
    for pair in SPEED_LORA_FILES.values():
        rows.append(("loras", pair[0]))
        rows.append(("loras", pair[1]))
    return rows


def _snapshot_dir(repo_id):
    """Runpod lays a cached model out as the Hugging Face hub cache for that one repo."""
    if not isinstance(repo_id, str) or repo_id.count("/") != 1:
        return None
    org, name = repo_id.split("/", 1)
    snaps = os.path.join(HF_CACHE_ROOT, "models--%s--%s" % (org, name), "snapshots")
    if not os.path.isdir(snaps):
        return None
    found = [os.path.join(snaps, entry) for entry in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, entry))]
    if not found:
        return None
    found.sort(key=os.path.getmtime, reverse=True)
    return found[0]


def _weights_root(snapshot):
    nested = os.path.join(snapshot, "split_files")
    if os.path.isdir(os.path.join(nested, "diffusion_models")):
        return nested
    return snapshot


UPSTREAM_HF = {
    "distill_high": ("lightx2v/Wan2.2-Distill-Loras", "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"),
    "distill_low": ("lightx2v/Wan2.2-Distill-Loras", "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"),
}


def _download_weight(sub, name, target_root=None):
    from huggingface_hub import hf_hub_download
    import shutil as _shutil

    base_dir = target_root or HF_DIR
    dest = os.path.join(base_dir, "split_files", sub, name)
    if os.path.isfile(dest) and os.path.getsize(dest) > 1024:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    t0 = time.time()
    log("downloading %s ..." % name)
    # Try custom slim repo first when explicitly set; otherwise pull directly from public Comfy-Org / lightx2v repos.
    if WAN_HF_REPO and WAN_HF_REPO != "companion-studio/wan-2.2-i2v":
        try:
            hf_hub_download(repo_id=WAN_HF_REPO, filename="split_files/%s/%s" % (sub, name), local_dir=base_dir)
            log("downloaded %s in %.0fs" % (name, time.time() - t0))
            return
        except Exception as exc:
            log("slim repo %s miss for %s (%s), falling back to upstream" % (WAN_HF_REPO, name, exc))
    if name in SPEED_LORA_FILES["distill"]:
        fetched = hf_hub_download(repo_id="lightx2v/Wan2.2-Distill-Loras", filename=name, local_dir=os.path.join(base_dir, "_dl"))
        _shutil.move(fetched, dest)
    else:
        hf_hub_download(repo_id="Comfy-Org/Wan-2.2", filename="split_files/%s/%s" % (sub, name), local_dir=base_dir)
    log("downloaded %s in %.0fs" % (name, time.time() - t0))


def ensure_models():
    """On Runpod checks the HF model cache first, then /runpod-volume/wan-models, and downloads directly via hf_xet
    only when WAN_ALLOW_DOWNLOAD=1."""
    global HF_SPLIT
    os.makedirs(USER_LORA_DIR, exist_ok=True)
    if _on_runpod():
        snap = _snapshot_dir(WAN_HF_REPO)
        if snap:
            root = _weights_root(snap)
            missing = [name for sub, name in _weight_files() if not os.path.isfile(os.path.join(root, sub, name))]
            if missing:
                raise RuntimeError("The cached model %s is missing %s. This worker will not download them."
                                   % (WAN_HF_REPO, ", ".join(missing)))
            HF_SPLIT = root
            log("using cached weights at %s" % root)
            return
        vol_base = "/runpod-volume/wan-models" if os.path.isdir("/runpod-volume") else ""
        if vol_base:
            vol_split = os.path.join(vol_base, "split_files")
            if os.path.isdir(vol_split) and not [name for sub, name in _weight_files() if not os.path.isfile(os.path.join(vol_split, sub, name))]:
                HF_SPLIT = vol_split
                log("using volume weights at %s" % vol_split)
                return
        if os.environ.get("WAN_ALLOW_DOWNLOAD", "0") != "1":
            raise RuntimeError(
                "Wan weights are not in the Runpod model cache for %s (%s). "
                "Attach that cached model (or set WAN_ALLOW_DOWNLOAD=1) and restart. This worker will not download them."
                % (WAN_HF_REPO, HF_CACHE_ROOT))
        dl_root = vol_base or HF_DIR
        os.makedirs(dl_root, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda row: _download_weight(row[0], row[1], dl_root), _weight_files()))
        HF_SPLIT = os.path.join(dl_root, "split_files")
        log("downloaded and ready at %s" % HF_SPLIT)
        return
    os.makedirs(HF_DIR, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda row: _download_weight(*row), _weight_files()))
    HF_SPLIT = os.path.join(HF_DIR, "split_files")


def _write_model_paths():
    cfg = os.path.join(WORK_DIR, "extra_model_paths.yaml")
    with open(cfg, "w", encoding="utf-8") as f:
        f.write("wan:\n  base_path: %s\n  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n"
                "  vae: vae\n  loras: loras\nuser:\n  base_path: %s\n  loras: .\n" % (HF_SPLIT, USER_LORA_DIR))
    return cfg


def _comfy_get(path, timeout=10):
    with urllib.request.urlopen(COMFY_URL + path, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _comfy_post(path, body, timeout=30):
    req = urllib.request.Request(COMFY_URL + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def comfy_alive():
    return _comfy_proc is not None and _comfy_proc.poll() is None


def _comfy_accel_flags():
    """Auto-enables --highvram on >=38 GB GPUs (avoids 20s CPU-GPU swaps between high/low experts)
    and --use-sage-attention when sageattention is installed."""
    flags = []
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 38.0 and os.environ.get("WAN_HIGHVRAM", "1") != "0":
                flags.append("--highvram")
    except Exception:
        pass
    if os.environ.get("WAN_SAGE_ATTENTION", "1") != "0":
        try:
            import sageattention  # noqa: F401
            flags.append("--use-sage-attention")
        except Exception:
            pass
    return flags


def start_comfy():
    global _comfy_proc
    for d in (INPUT_DIR, OUTPUT_DIR):
        os.makedirs(d, exist_ok=True)
    accel = _comfy_accel_flags()
    cmd = [sys.executable, os.path.join(COMFY_DIR, "main.py"), "--listen", "127.0.0.1", "--port", str(COMFY_PORT),
           "--disable-auto-launch", "--extra-model-paths-config", _write_model_paths(),
           "--input-directory", INPUT_DIR, "--output-directory", OUTPUT_DIR] + accel
    log("starting ComfyUI (%s)" % (" ".join(accel) if accel else "standard"))
    _comfy_proc = subprocess.Popen(cmd, cwd=COMFY_DIR)
    deadline = time.time() + 600
    while time.time() < deadline:
        if not comfy_alive():
            raise RuntimeError("ComfyUI exited during startup (code %s)" % _comfy_proc.returncode)
        try:
            _comfy_get("/system_stats", timeout=5)
            log("ComfyUI is up")
            return
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(2)
    raise RuntimeError("ComfyUI did not start within 10 minutes")


def warmup():
    """Runs one tiny job so the weights are in memory before the worker reports ready."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (320, 320), (128, 128, 128)).save(buf, "PNG")
    t0 = time.time()
    generate({"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
              "prompt": "a grey wall", "width": 320, "height": 320, "frames": 17, "seed": 1})
    log("warm-up finished in %.0fs" % (time.time() - t0))


def startup():
    os.makedirs(WORK_DIR, exist_ok=True)
    t0 = time.time()
    ensure_models()
    start_comfy()
    # On Runpod the first real job pays the model load. A warm-up clip would bill a GPU before anyone asks.
    warm = os.environ.get("WARMUP", "0" if _on_runpod() else "1")
    if warm != "0":
        warmup()
    log("ready after %.0fs" % (time.time() - t0))


# ---------- input validation ----------
def _opt(p, key, kind, default, lo=None, hi=None):
    v = p.get(key)
    if v is None or v == "":
        return default
    if kind is bool:
        if not isinstance(v, bool):
            raise ValueError("%s must be true or false" % key)
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind is int and int(v) != v):
        raise ValueError("%s must be a%s number" % (key, "" if kind is float else " whole"))
    v = kind(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError("%s must be between %s and %s" % (key, lo, hi))
    return v


def _https(url, field):
    if not isinstance(url, str) or not url.startswith("https://") or len(url) > 2000:
        raise ValueError("%s must be an https:// link" % field)
    return url


def parse_payload(p):
    if not isinstance(p, dict):
        raise ValueError("payload must be a JSON object")
    image = p.get("image")
    if not isinstance(image, str) or not image:
        raise ValueError("image is required (https URL, data URI or base64)")
    prompt = p.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 3000:
        raise ValueError("prompt is required (1-3000 characters)")
    neg = p.get("negative_prompt")
    if neg is not None and (not isinstance(neg, str) or len(neg) > 3000):
        raise ValueError("negative_prompt must be text up to 3000 characters")
    speed = _opt(p, "speed_lora", bool, True)
    default_set = "distill" if os.path.isfile(os.path.join(HF_SPLIT, "loras", SPEED_LORA_FILES["distill"][0])) else "v1"
    lora_set = p.get("speed_lora_set") or default_set
    if lora_set not in SPEED_LORA_FILES:
        raise ValueError("speed_lora_set must be v1 or distill")
    default_high_strength = 1.25 if lora_set == "distill" else 1.0
    out = {
        "image": image, "prompt": prompt.strip(), "negative_prompt": (neg or "").strip() or DEFAULT_NEGATIVE,
        "width": _opt(p, "width", int, 480, 256, 1280), "height": _opt(p, "height", int, 832, 256, 1280),
        "frames": _opt(p, "frames", int, 81, 17, 161), "fps": _opt(p, "fps", int, 16, 8, 30),
        "speed_lora": speed, "speed_lora_set": lora_set,
        "speed_high_strength": _opt(p, "speed_high_strength", float, default_high_strength, 0.0, 2.5),
        "speed_low_strength": _opt(p, "speed_low_strength", float, 1.0, 0.0, 2.5),
        "steps": _opt(p, "steps", int, 4 if speed else 20, 2, 50),
        "cfg": _opt(p, "cfg", float, 1.0 if speed else 3.5, 1.0, 10.0),
        "shift": _opt(p, "shift", float, 5.0, 1.0, 20.0),
        "seed": _opt(p, "seed", int, random.randint(0, 2 ** 32 - 1), 0, 2 ** 53 - 1),
    }
    if out["width"] % 16 or out["height"] % 16:
        raise ValueError("width and height must be multiples of 16")
    if (out["frames"] - 1) % 4:
        raise ValueError("frames must be 4n+1 (e.g. 49, 81, 113)")
    loras = p.get("loras") or []
    if not isinstance(loras, list) or len(loras) > MAX_LORAS:
        raise ValueError("loras must be a list of at most %d items" % MAX_LORAS)
    out["loras"] = []
    for i, item in enumerate(loras, 1):
        if not isinstance(item, dict):
            raise ValueError("lora %d must be an object" % i)
        both, high, low = item.get("url"), item.get("high_url"), item.get("low_url")
        if not (both or high or low):
            raise ValueError("lora %d needs url, or high_url and/or low_url" % i)
        out["loras"].append({
            "high": _https(high or both, "lora %d" % i) if (high or both) else None,
            "low": _https(low or both, "lora %d" % i) if (low or both) else None,
            "strength": _opt(item, "strength", float, 1.0, -2.0, 3.0),
        })
    return out


# ---------- downloads ----------
def _open(url, auth=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if auth:
        req.add_unredirected_header("Authorization", auth)  # not forwarded to the CDN on redirect
    return urllib.request.urlopen(req, timeout=timeout)


def _auth_for(url):
    host = urllib.parse.urlparse(url).hostname or ""
    if host.endswith("civitai.com") and os.environ.get("CIVITAI_TOKEN"):
        return "Bearer " + os.environ["CIVITAI_TOKEN"]
    if host.endswith("huggingface.co") and os.environ.get("HF_TOKEN"):
        return "Bearer " + os.environ["HF_TOKEN"]
    return None


def _normalize_lora_url(url):
    """Turns a Civitai model page link (?modelVersionId=N) into its download link."""
    u = urllib.parse.urlparse(url)
    if (u.hostname or "").endswith("civitai.com") and u.path.startswith("/models/"):
        version = urllib.parse.parse_qs(u.query).get("modelVersionId", [""])[0]
        if not version.isdigit():
            raise ValueError("For Civitai, use the model's download link or a page link that includes ?modelVersionId=")
        return "https://civitai.com/api/download/models/%s" % version
    return url


def _check_safetensors(path):
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return False
        (n,) = struct.unpack("<Q", head)
        if not 2 <= n <= 100 * 1024 * 1024:
            return False
        meta = f.read(n)
    try:
        return isinstance(json.loads(meta), dict)
    except ValueError:
        return False


def fetch_lora(url):
    """Downloads a motion LoRA once onto container disk; returns its ComfyUI file name."""
    url = _normalize_lora_url(url)
    name = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24] + ".safetensors"
    dest = os.path.join(USER_LORA_DIR, name)
    with _lora_lock:
        if os.path.isfile(dest):
            return name
        tmp = "%s.%s.part" % (dest, uuid.uuid4().hex)  # unique: several workers can share one volume
        t0 = time.time()
        try:
            with _open(url, _auth_for(url), timeout=120) as r, open(tmp, "wb") as f:
                total = 0
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_LORA_BYTES:
                        raise JobError("LoRA is larger than 3 GB: %s" % url)
                    f.write(chunk)
            if not _check_safetensors(tmp):
                raise JobError("Not a .safetensors LoRA (Civitai may need CIVITAI_TOKEN set on the worker): %s" % url)
            os.replace(tmp, dest)
        except urllib.error.HTTPError as e:
            hint = " (set CIVITAI_TOKEN on the worker)" if e.code in (401, 403) and "civitai" in url else ""
            raise JobError("LoRA download failed with HTTP %d%s: %s" % (e.code, hint, url))
        except (urllib.error.URLError, OSError) as e:
            raise JobError("LoRA download failed (%s): %s" % (e, url))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        log("LoRA %s cached in %.0fs" % (name, time.time() - t0))
        return name


def save_start_image(src):
    """Writes the first frame into ComfyUI's input folder as PNG; returns the file name."""
    from PIL import Image, ImageOps

    if src.startswith("https://"):
        try:
            with _open(src, timeout=60) as r:
                data = r.read(MAX_IMAGE_BYTES + 1)
        except (urllib.error.URLError, OSError) as e:
            raise JobError("Could not download the first frame: %s" % e)
    elif src.startswith("http://"):
        raise ValueError("image URL must use https://")
    else:
        b64 = src.split(",", 1)[1] if src.startswith("data:") else src
        try:
            data = base64.b64decode(b64, validate=False)
        except ValueError:
            raise ValueError("image is not valid base64")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image is larger than 30 MB")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise ValueError("image is not a readable JPG/PNG/WebP")
    name = "start_%s.png" % uuid.uuid4().hex
    img.save(os.path.join(INPUT_DIR, name), "PNG")
    return name


# ---------- workflow ----------
def build_workflow(p, image_name, user_loras, prefix):
    """ComfyUI API prompt mirroring the official Wan 2.2 14B I2V template (two-expert split sampling)."""
    wf = {}

    def node(cls, **inputs):
        nid = str(len(wf) + 1)
        wf[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]

    high = node("UNETLoader", unet_name=MODELS["high"][1], weight_dtype="default")
    low = node("UNETLoader", unet_name=MODELS["low"][1], weight_dtype="default")
    clip = node("CLIPLoader", clip_name=MODELS["text"][1], type="wan", device="default")
    vae = node("VAELoader", vae_name=MODELS["vae"][1])
    image = node("LoadImage", image=image_name)
    if p["speed_lora"]:
        high_name, low_name = SPEED_LORA_FILES[p["speed_lora_set"]]
        high = node("LoraLoaderModelOnly", model=high, lora_name=high_name, strength_model=p.get("speed_high_strength", 1.0))
        low = node("LoraLoaderModelOnly", model=low, lora_name=low_name, strength_model=p.get("speed_low_strength", 1.0))
    for lora in user_loras:
        if lora["high"]:
            high = node("LoraLoaderModelOnly", model=high, lora_name=lora["high"], strength_model=lora["strength"])
        if lora["low"]:
            low = node("LoraLoaderModelOnly", model=low, lora_name=lora["low"], strength_model=lora["strength"])
    high = node("ModelSamplingSD3", model=high, shift=p["shift"])
    low = node("ModelSamplingSD3", model=low, shift=p["shift"])
    pos = node("CLIPTextEncode", text=p["prompt"], clip=clip)
    neg = node("CLIPTextEncode", text=p["negative_prompt"], clip=clip)
    i2v_id = node("WanImageToVideo", positive=pos, negative=neg, vae=vae, width=p["width"], height=p["height"],
                  length=p["frames"], batch_size=1, start_image=image)[0]
    split = max(1, p["steps"] // 2)
    sampler = {"steps": p["steps"], "cfg": p["cfg"], "sampler_name": "euler", "scheduler": "simple",
               "positive": [i2v_id, 0], "negative": [i2v_id, 1]}
    latent = node("KSamplerAdvanced", model=high, add_noise="enable", noise_seed=p["seed"], latent_image=[i2v_id, 2],
                  start_at_step=0, end_at_step=split, return_with_leftover_noise="enable", **sampler)
    latent = node("KSamplerAdvanced", model=low, add_noise="disable", noise_seed=0, latent_image=latent,
                  start_at_step=split, end_at_step=10000, return_with_leftover_noise="disable", **sampler)
    frames = node("VAEDecode", samples=latent, vae=vae)
    video = node("CreateVideo", images=frames, fps=float(p["fps"]))
    node("SaveVideo", video=video, filename_prefix=prefix, format="mp4", **{"format.codec": "h264"})
    return wf


def _queue(wf):
    try:
        return _comfy_post("/prompt", {"prompt": wf, "client_id": _client_id})["prompt_id"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:3000]
        raise JobError("ComfyUI rejected the workflow: %s" % detail)


def _execution_error(status):
    for event, data in status.get("messages") or []:
        if event == "execution_error":
            return "%s failed: %s" % (data.get("node_type", "a node"), data.get("exception_message", "").strip())
    return "ComfyUI reported an error"


def _wait(prompt_id):
    deadline = time.time() + JOB_TIMEOUT
    while time.time() < deadline:
        if not comfy_alive():
            raise RuntimeError("ComfyUI crashed during the job")
        try:
            hist = _comfy_get("/history/%s" % prompt_id).get(prompt_id)
        except (urllib.error.URLError, OSError, ValueError):
            hist = None
        if hist:
            status = hist.get("status") or {}
            if status.get("status_str") == "error":
                raise JobError(_execution_error(status))
            if status.get("completed"):
                return hist.get("outputs") or {}
        time.sleep(0.25)
    try:
        _comfy_post("/interrupt", {})
    except (urllib.error.URLError, OSError):
        pass
    raise JobError("Generation took longer than %d s. Use a smaller size or fewer frames." % JOB_TIMEOUT)


def _find_video(outputs, prefix):
    for out in outputs.values():
        for items in out.values():
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict) and str(it.get("filename", "")).endswith(".mp4"):
                    return os.path.join(OUTPUT_DIR, it.get("subfolder") or "", it["filename"])
    found = sorted(glob.glob(os.path.join(OUTPUT_DIR, prefix + "*.mp4")))
    if found:
        return found[-1]
    raise JobError("ComfyUI finished but produced no video")


def generate(payload):
    p = parse_payload(payload)
    with _job_lock:
        t0 = time.time()
        image_name = save_start_image(p["image"])
        video_path = None
        prompt_id = None
        try:
            user_loras = [{"high": fetch_lora(l["high"]) if l["high"] else None,
                           "low": fetch_lora(l["low"]) if l["low"] else None,
                           "strength": l["strength"]} for l in p["loras"]]
            prefix = "wan_%s" % uuid.uuid4().hex
            prompt_id = _queue(build_workflow(p, image_name, user_loras, prefix))
            video_path = _find_video(_wait(prompt_id), prefix)
            with open(video_path, "rb") as f:
                data = f.read()
        finally:
            for path in (os.path.join(INPUT_DIR, image_name), video_path):
                if path and os.path.exists(path):
                    os.remove(path)
            if prompt_id:
                try:
                    _comfy_post("/history", {"delete": [prompt_id]})
                except (urllib.error.URLError, OSError):
                    pass
        secs = round(time.time() - t0, 1)
        log("job done in %ss (%dx%d, %d frames, %d steps, %d LoRAs)" % (
            secs, p["width"], p["height"], p["frames"], p["steps"], len(p["loras"])))
        return {"video": base64.b64encode(data).decode("ascii"), "mime": "video/mp4", "seed": p["seed"],
                "width": p["width"], "height": p["height"], "frames": p["frames"], "fps": p["fps"],
                "seconds": secs}
