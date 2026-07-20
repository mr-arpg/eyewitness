"""
EyeWitness web app
==================
Gradio + FastAPI UI: import video → chin crop → slit-scan → sphere explorer.
"""

from __future__ import annotations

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

from cylindrical_slitscan import Config, run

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
def new_session() -> str:
    sid = uuid.uuid4().hex[:12]
    (SESSIONS / sid).mkdir(parents=True, exist_ok=True)
    return sid


def session_dir(session_id: str | None) -> Path:
    sid = (session_id or "").strip() or new_session()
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


def capture_iframe(session_id: str) -> str:
    session_dir(session_id)
    url = f"/capture/{session_id}?session={session_id}&v={int(time.time())}"
    return f"""
<div class="fu-capture-wrap">
  <iframe src="{url}" title="Record video"
          allow="camera *; microphone *; fullscreen *"
          allowfullscreen
          style="width:100%;height:100%;border:0;background:#0a0c10;display:block;"></iframe>
</div>
"""


def chin_iframe(session_id: str) -> str:
    frame = f"/sessions/{session_id}/chin_frame.png"
    url = f"/chin/{session_id}?session={session_id}&frame={frame}&v={int(time.time())}"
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
    sid = (signal or session_id or "").strip()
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
            capture_iframe(sid),
            "",
            gr.update(visible=True),
            "Record or import a video first.",
        )

    frame_err = _extract_first_frame(sid, 1.0)
    if frame_err:
        return (
            sid,
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            capture_iframe(sid),
            "",
            gr.update(visible=True),
            frame_err,
        )

    return (
        sid,
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        capture_iframe(sid),
        chin_iframe(sid),
        gr.update(visible=False),
        "",
    )


def _extract_first_frame(session_id: str, time_sec: float = 1.0) -> str | None:
    meta = read_session_meta(session_id)
    video_path = meta.get("video_path")
    if not video_path or not Path(video_path).is_file():
        return "No video."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Could not open the video."

    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_sec)) * 1000.0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return "Could not read the first frame."

    frame_path = session_dir(session_id) / "chin_frame.png"
    if not imwrite_u(frame_path, frame):
        return "Could not save the reference frame."

    default_y = int(frame.shape[0] * 0.78)
    write_session_meta(
        session_id,
        chin_frame_path=str(frame_path),
        chin_y=str(default_y),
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
    sid = (signal or session_id or "").strip()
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
  font-size: 2rem;
  letter-spacing: -0.02em;
  margin: 0;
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
"""

SCAN_COMPLETE_JS = """
function fireSignal(elemId, sessionId, fallback) {
  const root = document.getElementById(elemId);
  const input = root
    ? (root.querySelector('textarea') || root.querySelector('input'))
    : null;
  if (!input) return false;
  const value = sessionId || fallback;
  const setter = Object.getOwnPropertyDescriptor(
    Object.getPrototypeOf(input), 'value'
  )?.set;
  if (setter) setter.call(input, value);
  else input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
}

window.addEventListener('message', (event) => {
  if (!event.data) return;
  if (event.data.type === 'scan-complete') {
    if (!fireSignal('scan-signal', event.data.sessionId, 'done')) {
      console.warn('EyeWitness: could not show explorer');
    }
    return;
  }
  if (event.data.type === 'video-ready') {
    if (!fireSignal('video-signal', event.data.sessionId, 'ready')) {
      console.warn('EyeWitness: could not advance after video');
    }
  }
});

(function resumeAfterCapturePage() {
  const params = new URLSearchParams(window.location.search);
  const sid = params.get('video_ready');
  if (!sid) return;
  if (fireSignal('video-signal', sid, 'ready')) {
    const clean = new URL(window.location.href);
    clean.searchParams.delete('video_ready');
    window.history.replaceState({}, '', clean.pathname + clean.search + clean.hash);
  }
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
                capture_view = gr.HTML(capture_iframe(initial_sid))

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
                capture_view,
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
    "Permissions-Policy": "camera=(self), microphone=(self)",
}


@fastapi_app.middleware("http")
async def add_permissions_policy(request, call_next):
    response = await call_next(request)
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(self), microphone=(self)",
    )
    return response


@fastapi_app.get("/capture/{session_id}")
def serve_video_capture(session_id: str) -> HTMLResponse:
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    html = VIDEO_CAPTURE_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html, headers=_CAPTURE_HEADERS)


@fastapi_app.post("/session/{session_id}/video")
async def upload_session_video(
    session_id: str,
    file: UploadFile = File(...),
) -> dict[str, bool]:
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")

    original = file.filename or "recording.webm"
    suffix = Path(original).suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
        suffix = ".webm"
    dest = folder / f"input{suffix}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty video file")
    dest.write_bytes(content)

    write_session_meta(
        session_id,
        video_path=str(dest),
        chin_y="",
        chin_frame_path="",
    )
    return {"ok": True}


@fastapi_app.get("/explorer/{session_id}")
def serve_explorer(session_id: str) -> HTMLResponse:
    """Always serve the current sphere_explorer.html (no stale session copies)."""
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    html = EXPLORER_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html)


@fastapi_app.get("/chin/{session_id}")
def serve_chin_picker(session_id: str) -> HTMLResponse:
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    html = CHIN_PICKER_SRC.read_text(encoding="utf-8")
    return HTMLResponse(html)


class ChinPayload(BaseModel):
    y: int


@fastapi_app.post("/session/{session_id}/chin")
def save_chin_line(session_id: str, payload: ChinPayload) -> dict[str, bool]:
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    frame = load_chin_frame_bgr(session_id)
    if frame is None:
        raise HTTPException(status_code=400, detail="Reference frame missing")
    y = min(max(int(payload.y), 1), frame.shape[0] - 1)
    write_session_meta(session_id, chin_y=str(y))
    return {"ok": True}


@fastapi_app.post("/session/{session_id}/start-scan")
def start_scan(session_id: str) -> dict[str, bool]:
    folder = SESSIONS / session_id
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    if get_chin_y(session_id) is None:
        raise HTTPException(status_code=400, detail="Chin line not set")
    start_scan_session(session_id)
    return {"ok": True}


@fastapi_app.get("/session/{session_id}/scan-progress")
def read_scan_progress(session_id: str) -> dict[str, int | str | bool]:
    state = _SCAN_RESULTS.get(session_id)
    if state and state.get("status") == "done":
        return {"pct": 100, "detail": "Done", "done": True}
    if state and state.get("status") == "error":
        return {
            "pct": 0,
            "detail": state.get("error", "Processing error"),
            "error": True,
            "done": True,
        }

    tracker = get_scan_progress(session_id)
    if tracker is not None:
        pct, detail = tracker.snapshot()
        return {"pct": pct, "detail": detail, "done": False}

    if session_id in _RUNNING_SCANS:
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
