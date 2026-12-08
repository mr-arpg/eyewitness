"""
EyeWitness web app
==================
Gradio + FastAPI UI: import video → chin crop → slit-scan → sphere explorer.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

import spaces
import cv2
import gradio as gr
import numpy as np
from fastapi import File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from gradio.routes import App
from pydantic import BaseModel

from cylindrical_slitscan import Config, compute_head_region, run

ROOT = Path(__file__).resolve().parent
SESSIONS = ROOT / "sessions"
SESSIONS.mkdir(exist_ok=True)
EXPLORER_SRC = ROOT / "sphere_explorer.html"
CHIN_PICKER_SRC = ROOT / "chin_picker.html"
VIDEO_CAPTURE_SRC = ROOT / "video_capture.html"


@spaces.GPU(duration=1)
def zerogpu_startup_check() -> None:
    """Registered no-op required by the free ZeroGPU runtime."""


# ---------------------------------------------------------------------------
# Unicode-safe image I/O. cv2.imread/imwrite silently fail on Windows when
# the absolute path contains non-ASCII characters (this project lives under
# "Estágio"), so encode/decode in memory and let numpy handle the file.
# ---------------------------------------------------------------------------
def imread_u(path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, image) -> bool:
    ok, buf = cv2.imencode(Path(str(path)).suffix or ".png", image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True

# ---------------------------------------------------------------------------
# Session helpers (disk-backed; Gradio State is unreliable on image clicks)
# ---------------------------------------------------------------------------
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{6,32}$")


def new_session() -> str:
    sid = uuid.uuid4().hex[:12]
    (SESSIONS / sid).mkdir(parents=True, exist_ok=True)
    return sid


def normalize_session_id(raw: str | None) -> str:
    token = (raw or "").split(":", 1)[0].strip()
    if _SESSION_ID_RE.match(token):
        return token
    return ""


def resolve_session_folder(session_id: str, create: bool = False) -> Path:
    sid = normalize_session_id(session_id)
    if not sid:
        raise HTTPException(status_code=400, detail="Invalid session id")
    folder = SESSIONS / sid
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    elif not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    return folder


def session_dir(session_id: str | None) -> Path:
    sid = normalize_session_id(session_id) or new_session()
    path = SESSIONS / sid
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_session_meta(session_id: str, **fields) -> None:
    meta_path = session_dir(session_id) / "meta.txt"
    existing = {}
    if meta_path.is_file():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                existing[k.strip()] = v.strip()
    existing.update({k: str(v) for k, v in fields.items() if v is not None})
    meta_path.write_text(
        "\n".join(f"{k}={v}" for k, v in existing.items()),
        encoding="utf-8",
    )


def read_session_meta(session_id: str) -> dict[str, str]:
    if not session_id:
        return {}
    meta_path = session_dir(session_id) / "meta.txt"
    if not meta_path.is_file():
        return {}
    out = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def get_chin_y(session_id: str) -> int | None:
    raw = read_session_meta(session_id).get("chin_y")
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def load_chin_frame_bgr(session_id: str) -> np.ndarray | None:
    frame_path = read_session_meta(session_id).get("chin_frame_path")
    if not frame_path or not Path(frame_path).is_file():
        return None
    return imread_u(frame_path)


def render_chin_preview(session_id: str, y: int) -> str | None:
    """Draw the chin line and save a unique preview file for Gradio.

    Returning a filepath (not a numpy array) forces the Image component to
    reload; numpy updates are often ignored by Gradio's client cache.
    """
    frame = load_chin_frame_bgr(session_id)
    if frame is None:
        return None
    y = min(max(int(y), 1), frame.shape[0] - 1)
    view = frame.copy()
    cv2.line(view, (0, y), (view.shape[1] - 1, y), (0, 220, 255), 3)
    write_session_meta(session_id, chin_y=str(y))
    # Unique name busts browser / Gradio caches so the line always moves.
    preview_path = session_dir(session_id) / f"chin_preview_{y}.png"
    if not imwrite_u(preview_path, view):
        return None
    return str(preview_path)


def write_explorer(session_dir_path: Path, albedo_name: str = "albedo.png") -> Path:
    html = EXPLORER_SRC.read_text(encoding="utf-8")
    html = html.replace(
        "const TEXTURE_URL = params.get('texture') || 'final_slitscan.png';",
        f"const TEXTURE_URL = params.get('texture') || '{albedo_name}';",
    )
    out = session_dir_path / "explorer.html"
    out.write_text(html, encoding="utf-8")
    return out


def explorer_iframe(session_id: str) -> str:
    texture = f"/sessions/{session_id}/albedo.png"
    url = f"/explorer/{session_id}?texture={texture}&autostart=1&v={int(time.time())}"
    return f"""
<div class="fu-explorer-wrap">
  <iframe src="{url}" title="EyeWitness explorer"
          allow="pointer-lock; fullscreen"
          tabindex="0"></iframe>
</div>
"""


PAPER_URL = "https://drive.google.com/file/d/1CQihQ0b-ZIlsmMMno_nFy2vVDwWYbSI1/view?usp=sharing"

CAPTURE_STAGE_HTML = f"""
<div id="ew-cap-root" class="fu-capture-wrap">
  <div id="ew-landing">
    <div class="ew-landing-box">
      <h1 class="ew-landing-title">Eye<span>Witness</span></h1>
      <p class="ew-landing-tag">Turn a short video of your head into a slit-scan albedo map and step inside it.</p>
      <div class="ew-landing-actions">
        <a class="ew-btn ew-btn-ghost" href="{PAPER_URL}" target="_blank" rel="noopener">See paper</a>
        <span class="ew-landing-sep" aria-hidden="true"></span>
        <button id="ew-try-btn" class="ew-btn ew-btn-primary" type="button">Try demo</button>
      </div>
    </div>
  </div>
  <div id="ew-guide" role="dialog" aria-modal="true" aria-labelledby="ew-guide-title">
    <div class="ew-guide-box">
      <h2 id="ew-guide-title">How to record</h2>
      <canvas id="ew-guide-canvas" width="440" height="300"></canvas>
      <ol class="ew-guide-steps">
        <li data-step="0">Plain white background and good, even lighting</li>
        <li data-step="1">Start with the back of your head to the camera</li>
        <li data-step="2">Turn around at a steady speed, one full turn</li>
        <li data-step="3">Back where you started? Press Stop</li>
      </ol>
      <div class="ew-guide-actions">
        <button id="ew-guide-back" class="ew-btn ew-btn-ghost" type="button">Back</button>
        <button id="ew-guide-start" class="ew-btn ew-btn-primary" type="button">Start recording</button>
      </div>
    </div>
  </div>
  <video id="ew-preview" class="ew-hidden" autoplay playsinline muted></video>
  <div id="ew-cam-error">
    <div class="ew-cam-error-box">
      <div id="ew-cam-error-msg">Could not access the camera. Use Import video instead.</div>
      <a id="ew-open-tab" class="ew-btn ew-btn-primary ew-hidden" target="_blank" rel="noopener">Open camera in new tab</a>
    </div>
  </div>
  <p id="ew-hint">Show the camera, adjust your position, then record</p>
  <div id="ew-countdown">
    <span id="ew-countdown-num">3</span>
    <span id="ew-countdown-tip">Turn the back of your head to the camera</span>
  </div>
  <div id="ew-rec-badge"><span id="ew-rec-dot"></span><span id="ew-rec-label">Recording 0:00</span></div>
  <div id="ew-bar">
    <button id="ew-record-btn" class="ew-btn ew-btn-primary" type="button">Show camera</button>
    <button id="ew-stop-btn" class="ew-btn ew-btn-danger ew-hidden" type="button">Stop</button>
    <button id="ew-import-btn" class="ew-btn ew-btn-ghost" type="button">Import video</button>
    <input id="ew-file-input" type="file" accept="video/*" hidden />
  </div>
  <div id="ew-overlay">
    <div id="ew-overlay-msg">Uploading…</div>
  </div>
</div>
"""


def capture_iframe(session_id: str | None = None) -> str:
    if session_id:
        session_dir(session_id)
    return CAPTURE_STAGE_HTML


def chin_iframe(session_id: str) -> str:
    meta = read_session_meta(session_id)
    count = meta.get("pick_count") or "1"
    index = meta.get("pick_index") or "0"
    y_val = get_chin_y(session_id)
    y_param = f"&y={y_val}" if y_val is not None else ""
    url = (
        f"/chin/{session_id}?session={session_id}"
        f"&count={count}&index={index}{y_param}&v={int(time.time())}"
    )
    return f"""
<div class="fu-chin-wrap">
  <iframe src="{url}" title="Chin line"
          allow="fullscreen"
          style="width:100%;height:100%;border:0;background:#0a0c10;display:block;"></iframe>
</div>
"""


def empty_explorer() -> str:
    return '<div class="fu-explorer-wrap fu-empty"></div>'


def loading_html(message: str, pct: int | None = None) -> str:
    safe = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    pct_block = ""
    if pct is not None:
        clamped = max(0, min(100, int(pct)))
        pct_block = f"""
    <div class="fu-loading-pct">{clamped}%</div>
    <div class="fu-loading-bar" role="progressbar" aria-valuenow="{clamped}">
      <div class="fu-loading-bar-fill" style="width:{clamped}%"></div>
    </div>"""
    return f"""
<div class="fu-loading">
  <div class="fu-loading-inner">
    <div class="fu-spinner" aria-hidden="true"></div>{pct_block}
    <p>{safe}</p>
  </div>
</div>
"""


class _ScanProgress:
    """Thread-safe progress state for the loading overlay."""

    def __init__(self) -> None:
        self.pct = 0
        self.detail = "Starting…"
        self._lock = threading.Lock()

    def set(self, fraction: float, detail: str) -> None:
        with self._lock:
            self.pct = int(max(0.0, min(1.0, fraction)) * 100)
            self.detail = detail

    def snapshot(self) -> tuple[int, str]:
        with self._lock:
            return self.pct, self.detail


_ACTIVE_SCAN_PROGRESS: dict[str, _ScanProgress] = {}
_SCAN_LOCK = threading.Lock()
_RUNNING_SCANS: set[str] = set()
_SCAN_RESULTS: dict[str, dict] = {}


class _NullProgress:
    def __call__(self, *args, **kwargs):
        pass


def get_scan_progress(session_id: str) -> _ScanProgress | None:
    return _ACTIVE_SCAN_PROGRESS.get(session_id)


def run_scan_job(session_id: str) -> None:
    scan_progress = _ScanProgress()
    _ACTIVE_SCAN_PROGRESS[session_id] = scan_progress
    scan_progress.set(0.0, "Starting…")
    try:
        explorer, sid, status_msg = process_scan(
            session_id,
            _NullProgress(),
            scan_progress,
        )
        if status_msg:
            _SCAN_RESULTS[session_id] = {"status": "error", "error": status_msg}
        else:
            _SCAN_RESULTS[session_id] = {
                "status": "done",
                "explorer": explorer,
                "status_msg": "",
            }
    except Exception as exc:
        _SCAN_RESULTS[session_id] = {"status": "error", "error": str(exc)}
    finally:
        _ACTIVE_SCAN_PROGRESS.pop(session_id, None)


def start_scan_session(session_id: str) -> None:
    _SCAN_RESULTS.pop(session_id, None)
    with _SCAN_LOCK:
        if session_id in _RUNNING_SCANS:
            return
        _RUNNING_SCANS.add(session_id)

    def job() -> None:
        try:
            run_scan_job(session_id)
        finally:
            with _SCAN_LOCK:
                _RUNNING_SCANS.discard(session_id)

    threading.Thread(target=job, daemon=True).start()


# ---------------------------------------------------------------------------
# Step 1 — capture / import
# ---------------------------------------------------------------------------
def on_video_ready(session_id: str, signal: str):
    sid = normalize_session_id(signal) or normalize_session_id(session_id)
    if not sid:
        return

    meta = read_session_meta(sid)
    video_path = meta.get("video_path")
    if not video_path or not Path(video_path).is_file():
        return (
            sid,
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(visible=True),
            "Record or import a video first.",
        )

    frame_err = _extract_pick_frames(sid)
    if frame_err:
        return (
            sid,
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(visible=True),
            frame_err,
        )

    return (
        sid,
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        chin_iframe(sid),
        gr.update(visible=False),
        "",
    )


def _estimate_initial_chin_y(frame: np.ndarray) -> int:
    """Estimate an initial chin line that adapts to both close-up and zoomed-out shots."""
    h, w = frame.shape[:2]
    fallback = int(round(h * 0.78))
    try:
        cfg = Config()
        _, mask, contour, _ = compute_head_region(frame, cfg)
        fg_frac = float(np.mean(mask > 0))
        if contour is not None and 0.002 <= fg_frac <= 0.45:
            _, hy, hw, hh = cv2.boundingRect(contour)
            if hw < w * 0.72:
                est = hy + min(hh, max(int(round(hw * 1.18)), int(round(h * 0.14))))
                return min(max(est, int(round(h * 0.20))), int(round(h * 0.90)))
    except Exception:
        pass
    return fallback


def _sample_indices(frame_count: int, sample_count: int = 24) -> list[int]:
    if frame_count <= 0:
        return []
    count = min(sample_count, frame_count)
    if count == 1:
        return [0]
    raw = [
        int(round(i * (frame_count - 1) / (count - 1)))
        for i in range(count)
    ]
    indices: list[int] = []
    for idx in raw:
        if not indices or idx != indices[-1]:
            indices.append(idx)
    return indices


def _write_jpeg(path: Path, image, quality: int = 82) -> bool:
    ok, buf = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


def _extract_pick_frames(session_id: str) -> str | None:
    """Save evenly spaced frames so the chin step can choose one.

    The video is read strictly forward. Browser WebM recordings have no seek
    index, so a second fresh reader is opened instead of seeking backwards.
    """
    meta = read_session_meta(session_id)
    video_path = meta.get("video_path")
    if not video_path or not Path(video_path).is_file():
        return "No video."

    counter = cv2.VideoCapture(video_path)
    if not counter.isOpened():
        return "Could not open the video."
    frame_count = 0
    while counter.grab():
        frame_count += 1
    counter.release()
    if frame_count <= 0:
        return "Could not read a valid frame from the video."

    indices = _sample_indices(frame_count, 24)
    wanted = set(indices)
    reader = cv2.VideoCapture(video_path)
    if not reader.isOpened():
        return "Could not open the video."

    pick_dir = session_dir(session_id) / "pick"
    if pick_dir.is_dir():
        for old in pick_dir.glob("*.jpg"):
            old.unlink(missing_ok=True)
    pick_dir.mkdir(parents=True, exist_ok=True)

    saved: list[np.ndarray] = []
    idx = 0
    while len(saved) < len(indices):
        ok, frame = reader.read()
        if not ok or frame is None:
            break
        if idx in wanted:
            if not _write_jpeg(pick_dir / f"{len(saved):03d}.jpg", frame):
                reader.release()
                return "Could not save a reference frame."
            saved.append(frame.copy())
        idx += 1
    reader.release()
    if not saved:
        return "Could not read a valid frame from the video."

    chosen = len(saved) // 2
    frame_path = session_dir(session_id) / "chin_frame.png"
    if not imwrite_u(frame_path, saved[chosen]):
        return "Could not save the reference frame."

    write_session_meta(
        session_id,
        chin_frame_path=str(frame_path),
        chin_y=str(_estimate_initial_chin_y(saved[chosen])),
        pick_count=str(len(saved)),
        pick_index=str(chosen),
    )
    return None


# ---------------------------------------------------------------------------
# Step 2 — chin crop (handled by chin_picker.html iframe)
# ---------------------------------------------------------------------------


def confirm_and_process(session_id: str, progress=gr.Progress(track_tqdm=False)):
    chin_y = get_chin_y(session_id)
    if chin_y is None:
        yield (
            gr.update(visible=True),
            gr.update(visible=False),
            empty_explorer(),
            session_id,
            "Set the chin line before continuing.",
            "",
        )
        return

    scan_progress = _ScanProgress()
    _ACTIVE_SCAN_PROGRESS[session_id] = scan_progress
    scan_progress.set(0.0, "Starting…")

    result: dict[str, tuple] = {}
    error: dict[str, Exception] = {}

    processing = (
        gr.update(visible=False),
        gr.update(visible=False),
        empty_explorer(),
        session_id,
        "",
    )

    yield (
        *processing,
        loading_html("Building albedo map — Starting…", 0),
    )

    def worker() -> None:
        try:
            result["value"] = process_scan(session_id, progress, scan_progress)
        except Exception as exc:
            error["exc"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    try:
        while thread.is_alive():
            pct, detail = scan_progress.snapshot()
            yield (
                *processing,
                loading_html(f"Building albedo map — {detail}", pct),
            )
            time.sleep(0.2)

        thread.join()
    finally:
        _ACTIVE_SCAN_PROGRESS.pop(session_id, None)

    if "exc" in error:
        yield (
            gr.update(visible=True),
            gr.update(visible=False),
            empty_explorer(),
            session_id,
            f"Processing error: {error['exc']}",
            "",
        )
        return

    explorer, sid, status = result["value"]
    yield (
        gr.update(visible=False),
        gr.update(visible=True),
        explorer,
        sid,
        status,
        loading_html("Building albedo map — Done", 100),
    )
    yield (
        gr.update(visible=False),
        gr.update(visible=True),
        explorer,
        sid,
        status,
        "",
    )


def on_chin_confirmed(session_id: str, signal: str, progress=gr.Progress(track_tqdm=False)):
    if not (signal or "").strip() and get_chin_y(session_id) is None:
        return
    yield from confirm_and_process(session_id, progress)


def on_scan_complete(session_id: str, signal: str):
    sid = normalize_session_id(signal) or normalize_session_id(session_id)
    if not sid:
        return

    state = _SCAN_RESULTS.get(sid, {})
    if state.get("status") == "error":
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            empty_explorer(),
            sid,
            f"Processing error: {state.get('error', 'Unknown')}",
            "",
        )

    explorer = state.get("explorer") or explorer_iframe(sid)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        explorer,
        sid,
        state.get("status_msg", ""),
        "",
    )


# ---------------------------------------------------------------------------
# Step 3 — process
# ---------------------------------------------------------------------------
def process_scan(
    session_id: str,
    progress=gr.Progress(track_tqdm=False),
    scan_progress: _ScanProgress | None = None,
):
    meta = read_session_meta(session_id)
    video_path = meta.get("video_path")
    chin_y = get_chin_y(session_id)

    if not video_path or not Path(video_path).is_file():
        return (
            empty_explorer(),
            session_id,
            "Missing video.",
        )
    if chin_y is None:
        return (
            empty_explorer(),
            session_id,
            "Set and confirm the chin line first.",
        )

    folder = session_dir(session_id)
    albedo_path = folder / "albedo.png"
    progress(0.05, desc="Preparing pipeline…")
    if scan_progress:
        scan_progress.set(0.05, "Preparing pipeline…")

    cfg = Config()
    cfg.INPUT_VIDEO = str(video_path)
    cfg.OUTPUT_IMAGE = str(albedo_path)
    cfg.FIXED_LOWER_Y = int(chin_y)
    cfg.CROP_HEAD = True
    cfg.SELECT_LOWER_LIMIT = False
    cfg.MANUAL_HEAD_HEIGHT = None
    cfg.FIXED_INTERVAL = 1

    try:
        progress(0.15, desc="Running slit-scan (this may take a minute)…")
        if scan_progress:
            scan_progress.set(0.15, "Running slit-scan…")

        def report_pipeline_progress(frame: int, total: int) -> None:
            if total > 0 and (frame == 0 or frame == total or frame % 5 == 0):
                fraction = min(max(frame / total, 0.0), 1.0)
                overall = 0.15 + 0.75 * fraction
                detail = f"Frame {frame}/{total}"
                progress(overall, desc=f"Processing {detail}…")
                if scan_progress:
                    scan_progress.set(overall, detail)

        run(cfg, progress_callback=report_pipeline_progress)
        progress(0.92, desc="Building explorer…")
        if scan_progress:
            scan_progress.set(0.92, "Building explorer…")
    except Exception as exc:
        return (
            empty_explorer(),
            session_id,
            f"Processing error: {exc}",
        )

    if not albedo_path.is_file():
        return (
            empty_explorer(),
            session_id,
            "Pipeline did not produce an albedo map.",
        )

    write_explorer(folder, albedo_name="albedo.png")
    write_session_meta(session_id, albedo_path=str(albedo_path))
    progress(1.0, desc="Done")
    if scan_progress:
        scan_progress.set(1.0, "Done")
    return (
        explorer_iframe(session_id),
        session_id,
        "",
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --ew-bg: #0a0c10;
  --ew-surface: #12151c;
  --ew-border: rgba(255, 255, 255, 0.08);
  --ew-ink: #e8ecf2;
  --ew-muted: #8b95a8;
  --ew-accent: #5ec8ff;
}

html, body {
  width: 100% !important;
  height: 100% !important;
  margin: 0 !important;
  overflow: hidden !important;
  background: var(--ew-bg) !important;
  color-scheme: dark;
}

.gradio-container {
  max-width: 100% !important;
  width: 100% !important;
  height: 100vh !important;
  padding: 0 !important;
  margin: 0 !important;
  font-family: 'IBM Plex Sans', sans-serif !important;
  color: var(--ew-ink) !important;
  background: var(--ew-bg) !important;
  overflow: hidden !important;
}

.main, .wrap, .contain, .app {
  max-width: 100% !important;
  width: 100% !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 !important;
}

.fu-brand-host {
  position: fixed !important;
  top: 28px !important;
  left: 50% !important;
  transform: translateX(-50%) !important;
  z-index: 80 !important;
  pointer-events: none !important;
  width: auto !important;
  height: auto !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
.fu-brand-top {
  text-align: center;
}
.fu-brand-top h1 {
  font-family: 'Syne', sans-serif;
  font-weight: 700;
  font-size: 2rem !important;
  line-height: 1.1 !important;
  letter-spacing: -0.02em;
  margin: 0 !important;
  padding: 0 !important;
  color: var(--ew-ink);
}
.fu-brand-top h1 span { color: var(--ew-accent); }

.fu-sr-only {
  position: fixed !important;
  width: 1px !important;
  height: 1px !important;
  opacity: 0 !important;
  overflow: hidden !important;
  pointer-events: none !important;
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  z-index: -1 !important;
}

.fu-app-shell {
  position: fixed !important;
  inset: 0 !important;
  width: 100vw !important;
  height: 100vh !important;
  height: 100dvh !important;
  min-height: 100vh !important;
  min-height: 100dvh !important;
  overflow: hidden !important;
}

.fu-stage {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  background: var(--ew-bg);
}

#fu-stage-upload {
  display: block !important;
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  gap: 0 !important;
  background: #0a0c10 !important;
}

#fu-stage-upload > .form,
#fu-stage-upload > .block,
#fu-stage-upload > div,
#fu-stage-upload .html-container,
#fu-stage-upload .prose {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  gap: 0 !important;
  background: transparent !important;
  overflow: hidden !important;
  box-shadow: none !important;
}

#fu-stage-upload .fu-capture-wrap {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  background: #0a0c10;
}

#fu-stage-upload .fu-capture-wrap iframe {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  border: 0 !important;
  display: block !important;
  margin: 0 !important;
  padding: 0 !important;
}

#fu-stage-chin,
#fu-stage-explorer {
  display: block !important;
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  gap: 0 !important;
  background: #05070d !important;
}

#fu-stage-chin *,
#fu-stage-explorer * {
  box-sizing: border-box !important;
}

#fu-stage-chin > .form,
#fu-stage-chin > .block,
#fu-stage-chin > div,
#fu-stage-explorer > .form,
#fu-stage-explorer > .block,
#fu-stage-explorer > div,
#fu-stage-chin .html-container,
#fu-stage-explorer .html-container,
#fu-stage-chin .prose,
#fu-stage-explorer .prose {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  gap: 0 !important;
  background: transparent !important;
  overflow: hidden !important;
  box-shadow: none !important;
}

#fu-stage-chin .fu-chin-wrap,
#fu-stage-explorer .fu-explorer-wrap {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  background: #05070d;
}

#fu-stage-chin .fu-chin-wrap iframe,
#fu-stage-explorer .fu-explorer-wrap iframe {
  position: absolute !important;
  inset: 0 !important;
  width: 100% !important;
  height: 100% !important;
  border: 0 !important;
  display: block !important;
  margin: 0 !important;
  padding: 0 !important;
}

#fu-status { min-height: 0; position: fixed; top: 12px; left: 50%; transform: translateX(-50%); z-index: 100; }
#fu-status:empty { display: none; }
#fu-status p { margin: 0; color: #ff8a8a; font-size: 0.9rem; background: rgba(20,8,8,0.9); padding: 8px 14px; border-radius: 6px; }

button.primary, .primary {
  background: var(--ew-accent) !important;
  border: none !important;
  color: #041018 !important;
  border-radius: 4px !important;
}

.fu-loader-host:empty { display: none; }
.fu-loading {
  position: fixed;
  inset: 0;
  z-index: 9999;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(10, 12, 16, 0.78);
  backdrop-filter: blur(6px);
}
.fu-loading-inner {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
}
.fu-spinner {
  width: 42px;
  height: 42px;
  border: 3px solid rgba(94, 200, 255, 0.18);
  border-top-color: var(--ew-accent);
  border-radius: 50%;
  animation: fu-spin 0.75s linear infinite;
}
@keyframes fu-spin { to { transform: rotate(360deg); } }
.fu-loading p {
  margin: 0;
  font-size: 0.95rem;
  color: var(--ew-muted);
  letter-spacing: 0.02em;
}
.fu-loading-pct {
  font-size: 1.5rem;
  font-weight: 600;
  color: var(--ew-accent);
  font-variant-numeric: tabular-nums;
  line-height: 1;
}
.fu-loading-bar {
  width: 220px;
  height: 4px;
  background: rgba(94, 200, 255, 0.15);
  border-radius: 999px;
  overflow: hidden;
}
.fu-loading-bar-fill {
  height: 100%;
  background: var(--ew-accent);
  border-radius: 999px;
  transition: width 0.15s ease;
}

footer { display: none !important; }

/* Inline Stage 1 capture controls (no nested iframe so camera policy works) */
#ew-cap-root .ew-hidden,
#ew-cap-root .ew-btn.ew-hidden { display: none !important; }
#ew-preview {
  position: fixed !important;
  inset: 0 0 64px 0 !important;
  width: 100% !important;
  height: calc(100% - 64px) !important;
  object-fit: cover !important;
  background: #05070d !important;
  transform: scaleX(-1) !important;
  margin: 0 !important;
  padding: 0 !important;
}
#ew-bar {
  position: fixed !important;
  left: 0 !important;
  right: 0 !important;
  bottom: 0 !important;
  height: 64px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 14px !important;
  padding: 0 20px !important;
  background: rgba(10, 12, 16, 0.94) !important;
  border-top: 1px solid rgba(255, 255, 255, 0.08) !important;
  z-index: 25 !important;
}
#ew-cap-root .ew-btn {
  border: none !important;
  border-radius: 6px !important;
  font-weight: 700 !important;
  font-size: 0.9rem !important;
  font-family: 'IBM Plex Sans', system-ui, sans-serif !important;
  cursor: pointer !important;
  padding: 11px 22px !important;
  text-decoration: none !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  line-height: 1.2 !important;
}
#ew-cap-root .ew-btn:disabled {
  opacity: 0.45 !important;
  cursor: wait !important;
}
#ew-cap-root .ew-btn-primary {
  background: #5ec8ff !important;
  color: #041018 !important;
}
#ew-cap-root .ew-btn-primary:hover:not(:disabled) {
  filter: brightness(1.08) !important;
}
#ew-cap-root .ew-btn-danger {
  background: #ff5e7a !important;
  color: #1a0408 !important;
}
#ew-cap-root .ew-btn-ghost {
  background: transparent !important;
  color: #8b95a8 !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
}
#ew-cap-root .ew-btn-ghost:hover:not(:disabled) {
  color: #e8ecf2 !important;
  border-color: rgba(255, 255, 255, 0.26) !important;
}
#ew-hint {
  position: fixed !important;
  top: 104px !important;
  left: 50% !important;
  transform: translateX(-50%) !important;
  max-width: calc(100vw - 32px) !important;
  color: #c4ccd8 !important;
  font-size: 0.85rem !important;
  margin: 0 !important;
  padding: 6px 14px !important;
  border-radius: 999px !important;
  background: rgba(10, 12, 16, 0.72) !important;
  text-align: center !important;
  z-index: 12 !important;
  pointer-events: none !important;
}
#ew-countdown {
  position: fixed !important;
  inset: 0 0 64px 0 !important;
  display: none !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 8px !important;
  background: rgba(5, 7, 13, 0.55) !important;
  z-index: 20 !important;
  pointer-events: none !important;
}
#ew-countdown.active { display: flex !important; }
#ew-countdown-tip {
  color: #e8ecf2 !important;
  font-size: 1.05rem !important;
  font-weight: 600 !important;
  text-align: center !important;
  padding: 0 20px !important;
}
#ew-countdown-num {
  font-size: clamp(4rem, 18vw, 8rem) !important;
  font-weight: 800 !important;
  color: #5ec8ff !important;
  font-variant-numeric: tabular-nums !important;
  text-shadow: 0 0 40px rgba(94, 200, 255, 0.35) !important;
}
#ew-rec-badge {
  position: fixed !important;
  top: 104px !important;
  left: 50% !important;
  transform: translateX(-50%) !important;
  display: none !important;
  align-items: center !important;
  gap: 8px !important;
  padding: 8px 14px !important;
  border-radius: 999px !important;
  background: rgba(20, 8, 10, 0.86) !important;
  border: 1px solid rgba(255, 94, 122, 0.35) !important;
  color: #ffb3c0 !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  font-variant-numeric: tabular-nums !important;
  z-index: 22 !important;
}
#ew-rec-badge.active { display: flex !important; }
#ew-rec-dot {
  width: 8px !important;
  height: 8px !important;
  border-radius: 50% !important;
  background: #ff5e7a !important;
  animation: ew-pulse 1s ease-in-out infinite !important;
}
@keyframes ew-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.35; }
}
#ew-overlay {
  position: fixed !important;
  inset: 0 !important;
  display: none !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 12px !important;
  background: rgba(10, 12, 16, 0.92) !important;
  z-index: 30 !important;
}
#ew-overlay.active { display: flex !important; }
#ew-overlay-msg { color: #8b95a8 !important; font-size: 0.95rem !important; }
#ew-cam-error {
  position: fixed !important;
  inset: 0 0 64px 0 !important;
  display: none !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 24px !important;
  text-align: center !important;
  color: #ff8a8a !important;
  line-height: 1.5 !important;
  z-index: 18 !important;
}
#ew-cam-error.active { display: flex !important; }
.ew-cam-error-box {
  max-width: 440px !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 16px !important;
}

#ew-landing {
  position: fixed !important;
  inset: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 24px !important;
  background: radial-gradient(120% 120% at 50% 0%, #12151c, #0a0c10) !important;
  z-index: 90 !important;
}
#ew-landing.ew-hidden { display: none !important; }
body:has(#ew-landing:not(.ew-hidden)) .fu-brand-host,
body:has(#ew-guide.active) .fu-brand-host { display: none !important; }
.ew-landing-box {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 18px !important;
  text-align: center !important;
  max-width: 560px !important;
}
#ew-cap-root .ew-landing-title {
  font-family: 'Syne', sans-serif !important;
  font-weight: 700 !important;
  font-size: clamp(2.6rem, 9vw, 4.4rem) !important;
  line-height: 1 !important;
  letter-spacing: -0.03em !important;
  margin: 0 !important;
  color: #e8ecf2 !important;
}
#ew-cap-root .ew-landing-title span { color: #5ec8ff !important; }
#ew-cap-root .ew-landing-tag {
  margin: 0 !important;
  color: #8b95a8 !important;
  font-size: 1rem !important;
  line-height: 1.55 !important;
}
.ew-landing-actions {
  display: flex !important;
  align-items: center !important;
  gap: 16px !important;
  margin-top: 10px !important;
}
.ew-landing-sep {
  width: 1px !important;
  height: 26px !important;
  background: rgba(255, 255, 255, 0.18) !important;
}
#ew-cap-root .ew-landing-actions .ew-btn {
  min-width: 132px !important;
  border-radius: 999px !important;
}

#ew-guide {
  position: fixed !important;
  inset: 0 !important;
  display: none !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 20px !important;
  background: rgba(5, 7, 13, 0.82) !important;
  backdrop-filter: blur(6px) !important;
  z-index: 28 !important;
}
#ew-guide.active { display: flex !important; }
.ew-guide-box {
  width: min(500px, 100%) !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 14px !important;
  padding: 22px 22px 18px !important;
  border-radius: 14px !important;
  background: #12151c !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45) !important;
}
#ew-cap-root #ew-guide-title {
  margin: 0 !important;
  font-family: 'Syne', sans-serif !important;
  font-size: 1.3rem !important;
  font-weight: 700 !important;
  color: #e8ecf2 !important;
}
#ew-guide-canvas {
  width: min(100%, 440px, 64vh) !important;
  aspect-ratio: 440 / 300 !important;
  height: auto !important;
  border-radius: 10px !important;
  display: block !important;
}
#ew-cap-root .ew-guide-steps {
  list-style: none !important;
  counter-reset: ew-step !important;
  margin: 0 !important;
  padding: 0 !important;
  width: 100% !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 4px !important;
}
#ew-cap-root .ew-guide-steps li {
  counter-increment: ew-step !important;
  display: flex !important;
  align-items: center !important;
  gap: 10px !important;
  margin: 0 !important;
  padding: 6px 10px !important;
  border-radius: 8px !important;
  color: #8b95a8 !important;
  font-size: 0.9rem !important;
  transition: background 0.25s ease, color 0.25s ease !important;
}
#ew-cap-root .ew-guide-steps li::before {
  content: counter(ew-step) !important;
  flex: 0 0 22px !important;
  height: 22px !important;
  border-radius: 50% !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-size: 0.75rem !important;
  font-weight: 700 !important;
  background: rgba(255, 255, 255, 0.06) !important;
  color: #8b95a8 !important;
}
#ew-cap-root .ew-guide-steps li.active {
  background: rgba(94, 200, 255, 0.1) !important;
  color: #e8ecf2 !important;
}
#ew-cap-root .ew-guide-steps li.active::before {
  background: #5ec8ff !important;
  color: #041018 !important;
}
.ew-guide-actions {
  display: flex !important;
  gap: 12px !important;
  justify-content: flex-end !important;
  width: 100% !important;
}
"""

SCAN_COMPLETE_JS = """
function fireSignal(elemId, sessionId, fallback) {
  const root = document.getElementById(elemId);
  const input = root
    ? (root.querySelector('textarea') || root.querySelector('input'))
    : null;
  if (!input) return false;
  const base = (sessionId || fallback || 'ready').split(':')[0];
  const value = `${base}:${Date.now()}`;
  const setter = Object.getOwnPropertyDescriptor(
    Object.getPrototypeOf(input), 'value'
  )?.set;
  if (setter) setter.call(input, value);
  else input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
}
window.ewFireSignal = fireSignal;

window.addEventListener('message', (event) => {
  if (!event.data) return;
  if (event.data.type === 'scan-complete') {
    if (!fireSignal('scan-signal', event.data.sessionId, 'done')) {
      console.warn('EyeWitness: could not show explorer');
    }
    return;
  }
  if (event.data.type === 'video-ready') {
    if (window.ewStopCaptureCamera) window.ewStopCaptureCamera();
    if (!fireSignal('video-signal', event.data.sessionId, 'ready')) {
      console.warn('EyeWitness: could not advance after video');
    }
  }
});

(function initInlineCaptureStage() {
  function makeSessionId() {
    if (window.crypto && crypto.randomUUID) {
      return crypto.randomUUID().replace(/-/g, '').slice(0, 12);
    }
    return (Math.random().toString(16).slice(2) + Date.now().toString(16)).slice(0, 12);
  }

  function createRecordGuide(canvas, stepEls) {
    const W = 440;
    const H = 300;
    const ctx = canvas.getContext('2d');
    const DEG = Math.PI / 180;
    // Phase boundaries in seconds: setup, hold back, one full turn, hold back.
    const T_SETUP = 1.8;
    const T_HOLD = 3.0;
    const T_TURN = 8.4;
    const T_LOOP = 10.2;
    const HAIR = '#2b211c';
    const SKIN = '#e8b896';
    const SKIN_DARK = '#cf9673';
    const SHIRT = '#3b4a63';
    let raf = 0;
    let t0 = 0;

    function roundRect(x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r);
      ctx.arcTo(x, y, x + w, y, r);
      ctx.closePath();
    }

    function drawLamp(intensity) {
      const lx = 58;
      const ly = 62;
      const cone = ctx.createRadialGradient(lx, ly, 4, lx, ly, 260);
      cone.addColorStop(0, `rgba(255, 238, 180, ${0.42 * intensity})`);
      cone.addColorStop(1, 'rgba(255, 238, 180, 0)');
      ctx.fillStyle = cone;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.arc(lx, ly, 260, -8 * DEG, 62 * DEG);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = `rgba(255, 220, 120, ${0.5 + 0.5 * intensity})`;
      ctx.lineWidth = 2;
      for (let i = 0; i < 8; i += 1) {
        const a = i * 45 * DEG;
        ctx.beginPath();
        ctx.moveTo(lx + Math.cos(a) * 15, ly + Math.sin(a) * 15);
        ctx.lineTo(lx + Math.cos(a) * 21, ly + Math.sin(a) * 21);
        ctx.stroke();
      }
      ctx.fillStyle = '#ffe08a';
      ctx.beginPath();
      ctx.arc(lx, ly, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#8b95a8';
      ctx.font = '600 11px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('good light', lx, ly + 40);
    }

    function drawEar(x, y, facing) {
      ctx.fillStyle = SKIN_DARK;
      ctx.beginPath();
      ctx.ellipse(x, y, 3 + 7 * Math.max(facing, 0), 12, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // yaw = 0 faces the camera; yaw = PI shows the back of the head.
    function drawPerson(yaw) {
      const cx = 220;
      const cy = 132;
      const rx = 46;
      const ry = 58;
      const shoulderW = 62 + 44 * Math.abs(Math.cos(yaw));

      ctx.fillStyle = SHIRT;
      ctx.beginPath();
      ctx.moveTo(cx - shoulderW, H);
      ctx.quadraticCurveTo(cx - shoulderW, 214, cx - 18, 206);
      ctx.lineTo(cx + 18, 206);
      ctx.quadraticCurveTo(cx + shoulderW, 214, cx + shoulderW, H);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = SKIN_DARK;
      ctx.fillRect(cx - 15, cy + ry - 14, 30, 30);

      const ears = [90, -90].map((az) => ({
        x: cx + (rx + 1) * Math.sin(az * DEG + yaw),
        z: Math.cos(az * DEG + yaw),
      }));
      ears.filter((e) => e.z <= 0.1 && e.z > -0.35).forEach((e) => drawEar(e.x, cy + 6, e.z));

      ctx.save();
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = HAIR;
      ctx.fillRect(cx - rx, cy - ry, rx * 2, ry * 2);

      let xL = Infinity;
      let xR = -Infinity;
      for (let az = -80; az <= 80; az += 2) {
        const a = az * DEG + yaw;
        if (Math.cos(a) > 0) {
          const x = cx + rx * Math.sin(a);
          xL = Math.min(xL, x);
          xR = Math.max(xR, x);
        }
      }
      if (xR > xL) {
        ctx.fillStyle = SKIN;
        ctx.beginPath();
        ctx.moveTo(xL, cy - ry * 0.28);
        ctx.quadraticCurveTo((xL + xR) / 2, cy - ry * 0.52, xR, cy - ry * 0.28);
        ctx.lineTo(xR, cy + ry);
        ctx.lineTo(xL, cy + ry);
        ctx.closePath();
        ctx.fill();
      }

      const shade = ctx.createLinearGradient(cx - rx, cy - ry, cx + rx, cy + ry);
      shade.addColorStop(0, 'rgba(255, 245, 220, 0.16)');
      shade.addColorStop(1, 'rgba(0, 0, 0, 0.22)');
      ctx.fillStyle = shade;
      ctx.fillRect(cx - rx, cy - ry, rx * 2, ry * 2);
      ctx.restore();

      ears.filter((e) => e.z > 0.1).forEach((e) => drawEar(e.x, cy + 6, e.z));

      [-28, 28].forEach((az) => {
        const a = az * DEG + yaw;
        const z = Math.cos(a);
        if (z <= 0.08) return;
        const x = cx + rx * 0.92 * Math.sin(a);
        ctx.fillStyle = '#1d2330';
        ctx.beginPath();
        ctx.ellipse(x, cy - 4, 1 + 5 * z, 3.5, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = HAIR;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(x - 7 * z, cy - 14);
        ctx.lineTo(x + 7 * z, cy - 14);
        ctx.stroke();
      });

      const noseZ = Math.cos(yaw);
      if (noseZ > -0.1) {
        const s = Math.sin(yaw);
        const nx = cx + rx * s;
        const dir = s >= 0 ? 1 : -1;
        ctx.fillStyle = SKIN_DARK;
        ctx.beginPath();
        ctx.moveTo(nx, cy - 2);
        ctx.lineTo(nx + dir * (3 + 9 * Math.abs(s)), cy + 18);
        ctx.lineTo(nx - dir * 3 * noseZ, cy + 18);
        ctx.closePath();
        ctx.fill();
      }

      const m1 = -18 * DEG + yaw;
      const m2 = 18 * DEG + yaw;
      if (Math.cos(m1) > 0 || Math.cos(m2) > 0) {
        const clampX = (a) => cx + rx * 0.9 * Math.sin(Math.cos(a) > 0 ? a : Math.sign(Math.sin(a)) * Math.PI / 2);
        ctx.strokeStyle = '#9c4a4a';
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(clampX(m1), cy + 32);
        ctx.lineTo(clampX(m2), cy + 32);
        ctx.stroke();
        ctx.lineCap = 'butt';
      }
    }

    function drawTopView(yaw, progress, recording) {
      const cx = 388;
      const cy = 128;
      ctx.fillStyle = '#8b95a8';
      ctx.font = '600 11px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('top view', cx, cy - 46);

      ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, 28, 0, Math.PI * 2);
      ctx.stroke();
      if (progress > 0) {
        // Arc starts behind the head (top of the diagram, away from the camera).
        const start = -Math.PI / 2;
        const end = start - progress * Math.PI * 2;
        ctx.strokeStyle = '#5ec8ff';
        ctx.beginPath();
        ctx.arc(cx, cy, 28, start, end, true);
        ctx.stroke();
        const hx = cx + Math.cos(end) * 28;
        const hy = cy + Math.sin(end) * 28;
        const tx = Math.sin(end);
        const ty = -Math.cos(end);
        ctx.fillStyle = '#5ec8ff';
        ctx.beginPath();
        ctx.moveTo(hx + tx * 7, hy + ty * 7);
        ctx.lineTo(hx - ty * 5, hy + tx * 5);
        ctx.lineTo(hx + ty * 5, hy - tx * 5);
        ctx.closePath();
        ctx.fill();
      }

      const fx = Math.sin(yaw);
      const fy = Math.cos(yaw);
      ctx.fillStyle = SKIN_DARK;
      ctx.beginPath();
      ctx.moveTo(cx + fx * 22, cy + fy * 22);
      ctx.lineTo(cx + fy * 7, cy - fx * 7);
      ctx.lineTo(cx - fy * 7, cy + fx * 7);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = HAIR;
      ctx.beginPath();
      ctx.arc(cx, cy, 15, 0, Math.PI * 2);
      ctx.fill();

      const camY = cy + 62;
      ctx.fillStyle = recording ? '#ff5e7a' : '#c4ccd8';
      roundRect(cx - 14, camY - 9, 28, 18, 4);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx - 6, camY - 9);
      ctx.lineTo(cx, camY - 17);
      ctx.lineTo(cx + 6, camY - 9);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#8b95a8';
      ctx.fillText('camera', cx, camY + 24);
    }

    function drawRecBadge(t) {
      const on = Math.floor(t * 2) % 2 === 0;
      ctx.fillStyle = 'rgba(20, 8, 10, 0.86)';
      roundRect(336, 14, 90, 24, 12);
      ctx.fill();
      ctx.fillStyle = on ? '#ff5e7a' : 'rgba(255, 94, 122, 0.35)';
      ctx.beginPath();
      ctx.arc(352, 26, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffb3c0';
      ctx.font = '700 11px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('REC', 362, 30);
    }

    function drawStopButton(t) {
      const pulse = 0.5 + 0.5 * Math.sin(t * 8);
      const x = 348;
      const y = 252;
      ctx.fillStyle = `rgba(255, 94, 122, ${0.18 + 0.2 * pulse})`;
      roundRect(x - 6, y - 6, 92, 40, 12);
      ctx.fill();
      ctx.fillStyle = '#ff5e7a';
      roundRect(x, y, 80, 28, 7);
      ctx.fill();
      ctx.fillStyle = '#1a0408';
      ctx.fillRect(x + 14, y + 9, 10, 10);
      ctx.font = '700 12px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('Stop', x + 32, y + 18);
    }

    function frame(now) {
      const t = ((now - t0) / 1000) % T_LOOP;
      let yaw = Math.PI;
      let progress = 0;
      let step = 0;
      if (t >= T_SETUP && t < T_HOLD) {
        step = 1;
      } else if (t >= T_HOLD && t < T_TURN) {
        step = 2;
        progress = (t - T_HOLD) / (T_TURN - T_HOLD);
        yaw = Math.PI + progress * Math.PI * 2;
      } else if (t >= T_TURN) {
        step = 3;
        progress = 1;
      }
      const recording = step >= 1;
      const lightIntensity = step === 0 ? 0.65 + 0.35 * Math.sin(t * 6) : 1;

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = '#0b0e14';
      ctx.fillRect(0, 0, W, H);

      ctx.fillStyle = '#f4f6f8';
      roundRect(116, 14, 208, H + 20, 10);
      ctx.fill();
      if (step === 0) {
        ctx.strokeStyle = `rgba(94, 200, 255, ${0.5 + 0.5 * Math.sin(t * 6)})`;
        ctx.lineWidth = 3;
        roundRect(116, 14, 208, H + 20, 10);
        ctx.stroke();
      }
      ctx.fillStyle = '#9aa3b2';
      ctx.font = '600 11px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('white background', 220, 34);

      drawLamp(lightIntensity);
      drawPerson(yaw);
      drawTopView(yaw, progress, recording);
      if (recording) drawRecBadge(t);
      if (step === 3) drawStopButton(t);

      stepEls.forEach((el) => {
        el.classList.toggle('active', Number(el.dataset.step) === step);
      });
      raf = requestAnimationFrame(frame);
    }

    return {
      start() {
        const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
        canvas.width = W * dpr;
        canvas.height = H * dpr;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        cancelAnimationFrame(raf);
        t0 = performance.now();
        raf = requestAnimationFrame(frame);
      },
      stop() {
        cancelAnimationFrame(raf);
        raf = 0;
      },
    };
  }

  function inIframe() {
    try { return window.self !== window.top; } catch (_) { return true; }
  }

  function inCrossOriginIframe() {
    if (!inIframe()) return false;
    try { void window.top.location.href; return false; } catch (_) { return true; }
  }

  function bindCaptureRoot(root) {
    if (!root || root.dataset.ewBound === '1') return;
    root.dataset.ewBound = '1';

    const urlParams = new URLSearchParams(window.location.search);
    const sessionId = urlParams.get('session') || makeSessionId();

    const preview = root.querySelector('#ew-preview');
    const recordBtn = root.querySelector('#ew-record-btn');
    const stopBtn = root.querySelector('#ew-stop-btn');
    const importBtn = root.querySelector('#ew-import-btn');
    const fileInput = root.querySelector('#ew-file-input');
    const countdownEl = root.querySelector('#ew-countdown');
    const countdownNum = root.querySelector('#ew-countdown-num');
    const recBadge = root.querySelector('#ew-rec-badge');
    const recLabel = root.querySelector('#ew-rec-label');
    const overlay = root.querySelector('#ew-overlay');
    const overlayMsg = root.querySelector('#ew-overlay-msg');
    const camError = root.querySelector('#ew-cam-error');
    const camErrorMsg = root.querySelector('#ew-cam-error-msg');
    const openTabLink = root.querySelector('#ew-open-tab');
    const hint = root.querySelector('#ew-hint');
    const landing = root.querySelector('#ew-landing');
    const tryBtn = root.querySelector('#ew-try-btn');
    const guideEl = root.querySelector('#ew-guide');
    const guideStartBtn = root.querySelector('#ew-guide-start');
    const guideBackBtn = root.querySelector('#ew-guide-back');
    const guide = createRecordGuide(
      root.querySelector('#ew-guide-canvas'),
      Array.from(root.querySelectorAll('.ew-guide-steps li')),
    );

    let stream = null;
    let recorder = null;
    let chunks = [];
    let countdownTimer = null;
    let recTimer = null;
    let recStartMs = 0;
    let busy = false;

    function stopCamera() {
      if (countdownTimer) { clearTimeout(countdownTimer); countdownTimer = null; }
      if (recTimer) { clearInterval(recTimer); recTimer = null; }
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      if (preview) preview.srcObject = null;
      if (recordBtn) recordBtn.textContent = 'Show camera';
    }
    window.ewStopCaptureCamera = stopCamera;

    function setBusy(val, msg) {
      busy = val;
      recordBtn.disabled = val;
      stopBtn.disabled = val;
      importBtn.disabled = val;
      if (msg) overlayMsg.textContent = msg;
      overlay.classList.toggle('active', val);
    }

    function showCameraError(msg) {
      camErrorMsg.textContent = msg;
      camError.classList.add('active');
      preview.classList.add('ew-hidden');
      if (inIframe()) {
        const directUrl = new URL(window.location.origin + '/');
        directUrl.searchParams.set('autostart_cam', '1');
        openTabLink.href = directUrl.href;
        openTabLink.classList.remove('ew-hidden');
      } else {
        openTabLink.classList.add('ew-hidden');
      }
    }

    function cameraErrorMessage(err) {
      if (!err) return 'Could not access the camera. Use Import video instead.';
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError' || err.name === 'SecurityError') {
        if (inCrossOriginIframe()) {
          return 'Your browser blocked camera access inside the embedded frame. Click below to open EyeWitness directly with camera enabled, or import a video.';
        }
        return 'Camera permission was blocked. Allow camera access in your browser address bar and click Record again, or import a video.';
      }
      if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        return 'No camera found on this device. Use Import video instead.';
      }
      if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
        return 'Camera is currently in use by another app. Close it and click Record again.';
      }
      return `${err.name || 'Error'}: ${err.message || 'Could not access the camera.'}`;
    }

    function pickMimeType() {
      if (typeof MediaRecorder === 'undefined') return '';
      const candidates = [
        'video/mp4;codecs=avc1',
        'video/mp4',
        'video/webm;codecs=vp8',
        'video/webm;codecs=vp9',
        'video/webm',
      ];
      for (const t of candidates) {
        try { if (MediaRecorder.isTypeSupported(t)) return t; } catch (_) {}
      }
      return '';
    }

    async function waitForVideoFrame(videoEl, timeoutMs = 3000) {
      if (videoEl.videoWidth > 0 && videoEl.readyState >= 2) return;
      await new Promise((resolve) => {
        let doneFlag = false;
        const finish = () => {
          if (doneFlag) return;
          doneFlag = true;
          videoEl.removeEventListener('loadeddata', finish);
          videoEl.removeEventListener('playing', finish);
          resolve();
        };
        videoEl.addEventListener('loadeddata', finish, { once: true });
        videoEl.addEventListener('playing', finish, { once: true });
        setTimeout(finish, timeoutMs);
      });
    }

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showCameraError('Camera API is unavailable in this context. Open in a direct HTTPS tab or import a video.');
        return false;
      }
      if (stream && stream.active) return true;
      stopCamera();

      const attempts = [
        { video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        { video: { facingMode: 'user' }, audio: false },
        { video: true, audio: false },
      ];
      let lastErr = null;
      for (const constraints of attempts) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(constraints);
          preview.srcObject = stream;
          camError.classList.remove('active');
          preview.classList.remove('ew-hidden');
          await preview.play().catch(() => {});
          await waitForVideoFrame(preview, 2500);
          recordBtn.textContent = 'Record';
          hint.textContent = 'Adjust your position, then press Record';
          return true;
        } catch (err) {
          lastErr = err;
        }
      }
      showCameraError(cameraErrorMessage(lastErr));
      hint.textContent = 'Camera unavailable — open in new tab or import a video';
      return false;
    }

    function updateRecTimer() {
      const sec = Math.max(0, Math.floor((Date.now() - recStartMs) / 1000));
      const m = Math.floor(sec / 60);
      const s = String(sec % 60).padStart(2, '0');
      recLabel.textContent = `Recording ${m}:${s}`;
    }

    function showRecordingUI(recording) {
      recordBtn.classList.toggle('ew-hidden', recording);
      stopBtn.classList.toggle('ew-hidden', !recording);
      importBtn.classList.toggle('ew-hidden', recording);
      recBadge.classList.toggle('active', recording);
      hint.style.display = recording ? 'none' : '';
      if (recording) {
        stopBtn.disabled = false;
        recStartMs = Date.now();
        updateRecTimer();
        if (recTimer) clearInterval(recTimer);
        recTimer = setInterval(updateRecTimer, 250);
      } else if (recTimer) {
        clearInterval(recTimer);
        recTimer = null;
      }
    }

    async function uploadBlob(blob, filename) {
      if (!blob || blob.size === 0) {
        throw new Error('Recorded video was empty. Record for a few seconds and try again.');
      }
      setBusy(true, 'Uploading…');
      const form = new FormData();
      form.append('file', blob, filename);
      const res = await fetch(`/session/${sessionId}/video`, { method: 'POST', body: form });
      if (!res.ok) {
        let detail = 'Upload failed';
        try {
          const data = await res.json();
          detail = data.detail || detail;
        } catch (_) {}
        throw new Error(detail);
      }
      setBusy(true, 'Preparing frame…');
      stopCamera();
      if (!fireSignal('video-signal', sessionId, 'ready')) {
        throw new Error('Could not advance to chin selection. Refresh and try again.');
      }
      // Clear local busy overlay once stage hides (or if server returns an error).
      setTimeout(() => setBusy(false), 1500);
    }

    async function runCountdown() {
      countdownEl.classList.add('active');
      for (let n = 5; n >= 1; n -= 1) {
        countdownNum.textContent = String(n);
        await new Promise((resolve) => {
          countdownTimer = setTimeout(resolve, 1000);
        });
      }
      countdownEl.classList.remove('active');
    }

    function startRecording() {
      if (!stream || !stream.active) {
        throw new Error('Camera stream is not active.');
      }
      if (typeof MediaRecorder === 'undefined') {
        throw new Error('Video recording is not supported in this browser. Use Import video instead.');
      }
      chunks = [];
      const mimeType = pickMimeType();
      try {
        recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      } catch (_) {
        recorder = new MediaRecorder(stream);
      }
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };
      recorder.onerror = () => {
        showRecordingUI(false);
        setBusy(false);
        hint.textContent = 'Recording failed. Try again or import a video.';
        hint.style.display = '';
      };
      recorder.onstop = async () => {
        const actualType = (recorder && recorder.mimeType) || mimeType || 'video/webm';
        showRecordingUI(false);
        stopCamera();
        try {
          const blob = new Blob(chunks, { type: actualType });
          const ext = actualType.includes('mp4') ? 'mp4' : 'webm';
          await uploadBlob(blob, `recording.${ext}`);
        } catch (err) {
          setBusy(false);
          hint.textContent = err.message || 'Upload failed';
          hint.style.display = '';
        }
      };
      recorder.start(250);
      showRecordingUI(true);
    }

    recordBtn.addEventListener('click', async () => {
      if (busy) return;
      camError.classList.remove('active');
      const previewing = Boolean(stream && stream.active);
      if (!previewing) {
        recordBtn.disabled = true;
        importBtn.disabled = true;
        try {
          await startCamera();
        } catch (err) {
          showCameraError(err.message || 'Could not start the camera.');
        } finally {
          recordBtn.disabled = false;
          importBtn.disabled = false;
        }
        return;
      }

      recordBtn.disabled = true;
      importBtn.disabled = true;
      guideEl.classList.add('active');
      guide.start();
      guideStartBtn.focus();
    });

    function closeGuide() {
      guide.stop();
      guideEl.classList.remove('active');
    }

    guideBackBtn.addEventListener('click', () => {
      closeGuide();
      recordBtn.disabled = false;
      importBtn.disabled = false;
    });

    guideStartBtn.addEventListener('click', async () => {
      closeGuide();
      try {
        await runCountdown();
        startRecording();
      } catch (err) {
        showCameraError(err.message || 'Could not start recording.');
        recordBtn.disabled = false;
        importBtn.disabled = false;
      }
    });

    stopBtn.addEventListener('click', () => {
      if (!recorder || recorder.state !== 'recording' || busy) return;
      stopBtn.disabled = true;
      recorder.stop();
    });

    importBtn.addEventListener('click', () => {
      if (busy) return;
      fileInput.click();
    });

    fileInput.addEventListener('change', async () => {
      const file = fileInput.files && fileInput.files[0];
      fileInput.value = '';
      if (!file || busy) return;
      stopCamera();
      try {
        await uploadBlob(file, file.name || 'import.mp4');
      } catch (err) {
        setBusy(false);
        hint.textContent = err.message || 'Upload failed';
        hint.style.display = '';
      }
    });

    tryBtn.addEventListener('click', () => {
      landing.classList.add('ew-hidden');
      if (navigator.permissions && navigator.permissions.query) {
        navigator.permissions.query({ name: 'camera' }).then((st) => {
          if (st.state === 'granted') startCamera();
        }).catch(() => {});
      }
    });

    if (urlParams.get('autostart_cam') === '1') {
      const clean = new URL(window.location.href);
      clean.searchParams.delete('autostart_cam');
      window.history.replaceState({}, '', clean.pathname + clean.search + clean.hash);
      landing.classList.add('ew-hidden');
      startCamera();
    }

    window.addEventListener('beforeunload', () => {
      if (recorder && recorder.state === 'recording') recorder.stop();
      stopCamera();
    });
  }

  function scanAndBind() {
    const root = document.getElementById('ew-cap-root');
    if (root) bindCaptureRoot(root);
  }

  scanAndBind();
  const obs = new MutationObserver(scanAndBind);
  obs.observe(document.documentElement, { childList: true, subtree: true });
})();

(function resumeAfterCapturePage() {
  const params = new URLSearchParams(window.location.search);
  const sid = params.get('video_ready');
  if (!sid) return;
  const tryResume = (attempt = 0) => {
    if (fireSignal('video-signal', sid, 'ready')) {
      const clean = new URL(window.location.href);
      clean.searchParams.delete('video_ready');
      window.history.replaceState({}, '', clean.pathname + clean.search + clean.hash);
    } else if (attempt < 20) {
      setTimeout(() => tryResume(attempt + 1), 150);
    }
  };
  tryResume();
})();
"""


def build_ui() -> gr.Blocks:
    initial_sid = new_session()
    with gr.Blocks(title="EyeWitness", fill_width=True) as demo:
        session_id = gr.Textbox(value=initial_sid, visible=False, label="session")
        status = gr.Markdown("", elem_id="fu-status")
        loader = gr.HTML("", elem_classes="fu-loader-host")
        brand = gr.HTML(
            """
            <div class="fu-brand-top">
              <h1>Eye<span>Witness</span></h1>
            </div>
            """,
            elem_classes="fu-brand-host",
        )

        video_signal = gr.Textbox(
            value="",
            show_label=False,
            elem_id="video-signal",
            elem_classes="fu-sr-only",
            label="video_signal",
        )
        scan_signal = gr.Textbox(
            value="",
            show_label=False,
            elem_id="scan-signal",
            elem_classes="fu-sr-only",
            label="scan_signal",
        )
        zerogpu_probe = gr.Button("ZeroGPU probe", visible=False)

        with gr.Column(elem_classes="fu-app-shell"):
            stage_upload = gr.Column(
                visible=True,
                elem_classes="fu-stage",
                elem_id="fu-stage-upload",
            )
            with stage_upload:
                capture_view = gr.HTML(CAPTURE_STAGE_HTML, js_on_load=None)

            stage_chin = gr.Column(
                visible=False,
                elem_classes="fu-stage",
                elem_id="fu-stage-chin",
            )
            with stage_chin:
                chin_view = gr.HTML("")
                chin_done_btn = gr.Button(
                    "Continue",
                    elem_id="chin-done-btn",
                    elem_classes="fu-sr-only",
                )

            stage_explorer = gr.Column(
                visible=False,
                elem_classes="fu-stage",
                elem_id="fu-stage-explorer",
            )
            with stage_explorer:
                explorer = gr.HTML(empty_explorer())

        video_signal.change(
            on_video_ready,
            inputs=[session_id, video_signal],
            outputs=[
                session_id,
                stage_upload,
                stage_chin,
                stage_explorer,
                chin_view,
                brand,
                status,
            ],
        )

        scan_signal.change(
            on_scan_complete,
            inputs=[session_id, scan_signal],
            outputs=[
                stage_chin,
                stage_explorer,
                explorer,
                session_id,
                status,
                loader,
            ],
        )
        zerogpu_probe.click(zerogpu_startup_check, inputs=None, outputs=None)

    return demo


DARK_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("IBM Plex Sans"),
).set(
    body_background_fill="#0a0c10",
    body_background_fill_dark="#0a0c10",
    background_fill_primary="#12151c",
    background_fill_primary_dark="#12151c",
    background_fill_secondary="#0a0c10",
    background_fill_secondary_dark="#0a0c10",
    border_color_primary="#2a3140",
    border_color_primary_dark="#2a3140",
    body_text_color="#e8ecf2",
    body_text_color_dark="#e8ecf2",
    block_background_fill="#12151c",
    block_background_fill_dark="#12151c",
    block_border_color="#2a3140",
    block_border_color_dark="#2a3140",
    block_label_text_color="#8b95a8",
    block_label_text_color_dark="#8b95a8",
    button_primary_background_fill="#5ec8ff",
    button_primary_background_fill_dark="#5ec8ff",
    button_primary_text_color="#041018",
    button_primary_text_color_dark="#041018",
)


fastapi_app = App(title="EyeWitness")

_CAPTURE_HEADERS = {
    "Permissions-Policy": "camera=*, microphone=*, fullscreen=*",
}


@fastapi_app.middleware("http")
async def add_permissions_policy(request, call_next):
    response = await call_next(request)
    response.headers["Permissions-Policy"] = (
        "camera=*, microphone=*, fullscreen=*"
    )
    return response


@fastapi_app.get("/capture/{session_id}")
def serve_video_capture(session_id: str) -> HTMLResponse:
    resolve_session_folder(session_id, create=True)
    html = VIDEO_CAPTURE_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html, headers=_CAPTURE_HEADERS)


@fastapi_app.post("/session/{session_id}/video")
async def upload_session_video(
    session_id: str,
    file: UploadFile = File(...),
) -> dict[str, bool]:
    folder = resolve_session_folder(session_id, create=True)
    sid = folder.name

    original = file.filename or "recording.webm"
    suffix = Path(original).suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
        suffix = ".webm"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file")

    for old_input in folder.glob("input.*"):
        try:
            old_input.unlink()
        except OSError:
            pass

    dest = folder / f"input{suffix}"
    dest.write_bytes(content)

    write_session_meta(
        sid,
        video_path=str(dest),
        chin_y="",
        chin_frame_path="",
    )
    return {"ok": True}


@fastapi_app.get("/explorer/{session_id}")
def serve_explorer(session_id: str) -> HTMLResponse:
    """Always serve the current sphere_explorer.html (no stale session copies)."""
    resolve_session_folder(session_id, create=False)
    html = EXPLORER_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html)


@fastapi_app.get("/chin/{session_id}")
def serve_chin_picker(session_id: str) -> HTMLResponse:
    resolve_session_folder(session_id, create=False)
    html = CHIN_PICKER_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html)


class ChinPayload(BaseModel):
    y: int


@fastapi_app.post("/session/{session_id}/chin")
def save_chin_line(session_id: str, payload: ChinPayload) -> dict[str, bool]:
    folder = resolve_session_folder(session_id, create=False)
    sid = folder.name
    frame = load_chin_frame_bgr(sid)
    if frame is None:
        raise HTTPException(status_code=400, detail="Reference frame missing")
    y = min(max(int(payload.y), 1), frame.shape[0] - 1)
    write_session_meta(sid, chin_y=str(y))
    return {"ok": True}


@fastapi_app.post("/session/{session_id}/start-scan")
def start_scan(session_id: str) -> dict[str, bool]:
    folder = resolve_session_folder(session_id, create=False)
    sid = folder.name
    if get_chin_y(sid) is None:
        raise HTTPException(status_code=400, detail="Chin line not set")
    start_scan_session(sid)
    return {"ok": True}


@fastapi_app.get("/session/{session_id}/scan-progress")
def read_scan_progress(session_id: str) -> dict[str, int | str | bool]:
    sid = normalize_session_id(session_id)
    if not sid:
        raise HTTPException(status_code=400, detail="Invalid session id")
    state = _SCAN_RESULTS.get(sid)
    if state and state.get("status") == "done":
        return {"pct": 100, "detail": "Done", "done": True}
    if state and state.get("status") == "error":
        return {
            "pct": 0,
            "detail": state.get("error", "Processing error"),
            "error": True,
            "done": True,
        }

    tracker = get_scan_progress(sid)
    if tracker is not None:
        pct, detail = tracker.snapshot()
        return {"pct": pct, "detail": detail, "done": False}

    if sid in _RUNNING_SCANS:
        return {"pct": 0, "detail": "Starting…", "done": False}

    return {"pct": 0, "detail": "Waiting…", "done": False}


fastapi_app.mount(
    "/sessions",
    StaticFiles(directory=str(SESSIONS)),
    name="sessions",
)

demo = build_ui()
demo.queue(default_concurrency_limit=2)
_gradio_launch = demo.launch


def launch_combined(*args, **kwargs):
    """Launch Gradio and the custom routes in one server."""
    kwargs["_app"] = fastapi_app
    kwargs.setdefault("ssr_mode", False)
    kwargs.setdefault("theme", DARK_THEME)
    kwargs.setdefault("css", CUSTOM_CSS)
    kwargs.setdefault("js", SCAN_COMPLETE_JS)
    kwargs.setdefault("allowed_paths", [str(ROOT), str(SESSIONS)])
    return _gradio_launch(*args, **kwargs)


demo.launch = launch_combined


if __name__ == "__main__":
    import os

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    print(f"[EyeWitness] http://{host}:{port}")
    demo.launch(server_name=host, server_port=port)
