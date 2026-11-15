"""
cylindrical_slitscan.py
=======================

Build a 2D cylindrical slit-scan ("unrolled" panorama) from a rotating-subject
video.

Pipeline (per frame)
---------------------
1. Lab background-colour segmentation + horizontal centering.
   - Head-only centroid in a thin center strip (top-of-head .. neck band).
   - Per-frame continuity: smoothed cx moves at most CENTROID_MAX_STEP px.
   - Shift frame so the smoothed head centroid sits on the center column.
2. Green tracking-dot detection + velocity estimation.
   - HSV mask for the chroma-green neck-rig dots.
   - Lucas-Kanade optical flow to measure horizontal displacement (delta_x)
     of the dots between consecutive frames. Auto re-detect when the pool
     drops below a minimum.
3. Dynamic slit-scan extraction.
   - Accumulate the measured rotation. Each time the accumulator crosses a
     pixel threshold, grab the 1-px center column of the stabilized frame and
     append it to the output panorama.

Output: 'final_slitscan.png'

Author: Senior Computer Vision Engineer
"""

import os
import sys
import argparse

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
class Config:
    """Central place for all tunable parameters."""

    # I/O
    INPUT_VIDEO = "input_video.mov"   # auto-detected if omitted on CLI
    OUTPUT_IMAGE = "final_slitscan.png"

    # --- Stage 1: segmentation / centering ---
    GAUSSIAN_KERNEL = (5, 5)          # blur to suppress sensor noise
    SEGMENTATION_METHOD = "background"  # "background", "otsu", or "enhanced_otsu"
    # enhanced_otsu: crush shadows, boost highlights and contrast, then Otsu.
    OTSU_SHADOW_GAMMA = 2.2           # >1 darkens/crushes shadows
    OTSU_HIGHLIGHTS = 100.0           # 0..100; brighten the upper tonal range
    OTSU_CONTRAST_FACTOR = 2.0         # 2x approximates an editor's +100
    # Lab distance from a row-wise background colour model. Lower values are
    # more sensitive (include colours closer to the background).
    BACKGROUND_DISTANCE_THRESHOLD = 20.0
    BACKGROUND_SAMPLE_FRACTION = 0.08  # left-edge width used as clean background
    BACKGROUND_PROFILE_BLUR = 51       # vertical smoothing of background colour
    MORPH_OPEN_KERNEL = (5, 5)         # remove isolated distance-mask noise
    MORPH_CLOSE_KERNEL = (20, 20)     # fill holes inside the subject mask
    MIN_CONTOUR_AREA = 500            # ignore tiny noise blobs (in px^2)

    # Head-only centroid: band from top-of-head downward (px). Used until
    # head->tape crop height is locked, then that height is reused.
    HEAD_CENTROID_BAND = 280
    MANUAL_HEAD_HEIGHT = None
    # Absolute lower crop y from an external UI (e.g. Gradio chin click).
    # When set, overrides tape detection and MANUAL_HEAD_HEIGHT.
    FIXED_LOWER_Y = None
    # Lock the crop's upper y-coordinate from the first frame, this many
    # pixels above the detected crown. Both crop boundaries then stay fixed.
    UPPER_LIMIT_PADDING = 10
    SELECT_LOWER_LIMIT = False
    SELECT_LIMIT_TIME = 12.0
    # Max horizontal centroid change allowed per frame (continuity constraint).
    CENTROID_MAX_STEP = 2.0

    # --- Stage 2: rotation measurement ---
    # "face_flow"  : natural facial/hair texture (default; no green dots).
    # "green_dots" : legacy chroma-green neck-rig dots.
    TRACKING_METHOD = "face_flow"
    FACE_FLOW_MAX_CORNERS = 80
    FACE_FLOW_QUALITY = 0.01
    FACE_FLOW_MIN_DISTANCE = 9
    FACE_FLOW_CENTER_FRACTION = 0.4
    FACE_FLOW_EDGE_ERODE = 7
    FACE_FLOW_MIN_POINTS = 8
    FACE_FLOW_REDETECT_EVERY = 12

    # --- Stage 2 (legacy): green dot tracking ---
    # Bright chroma-green range in HSV. OpenCV H is 0-179.
    GREEN_LOWER = np.array([35, 80, 80], dtype=np.uint8)
    GREEN_UPPER = np.array([85, 255, 255], dtype=np.uint8)
    MIN_DOT_AREA = 8                  # min blob area to be considered a dot
    MAX_CORNERS = 50                  # cap for goodFeaturesToTrack fallback
    MIN_DOTS = 2                      # re-detect if tracked pool drops below this
    # Tracked points must stay within this many px of the green mask;
    # otherwise the track has drifted onto skin/background and is dropped.
    GREEN_ANCHOR_RADIUS = 6
    # Rotation is dot motion RELATIVE to the neck. The dots ride along with
    # any body sway, which at slow spin speeds can exceed the rotational
    # signal and even flip its sign. Subtracting the per-frame neck-centroid
    # displacement isolates the true rotation.
    COMPENSATE_BODY_SWAY = True
    BODY_SWAY_MAX = 6.0     # ignore centroid jumps larger than this (px/frame)

    # Lucas-Kanade optical flow parameters
    LK_PARAMS = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    # Forward-backward error gate (px). Tracks above this are rejected.
    FB_ERROR_THRESHOLD = 2.0

    # --- Stage 3: slit-scan extraction ---
    # THE SPEED DIAL: how many pixels of rotation equal one vertical slice?
    #   1.0 = very slow spin, dense / wide image
    #   2.0 = balanced (default)
    #   5.0 = fast spin, skinny image
    # Lower values capture more detail but need a steadier/faster framerate.
    PIXELS_PER_SLICE = 2.0
    SLICE_WIDTH = 1                   # column width in px

    # --- Stage 3 (alternative): fixed-interval mode ---
    # When > 0, the green-dot tracking and rotation accumulator are bypassed
    # entirely: one center column is emitted every FIXED_INTERVAL frames,
    # unconditionally. Useful for constant-speed turntables where motion
    # tracking is unnecessary (or unreliable). 0 = disabled (use dot tracking).
    FIXED_INTERVAL = 0

    # --- Stage 1b: head crop (keep only the head -> tape band) ---
    # Each emitted column is cropped vertically so the TOP OF THE HEAD sits on
    # row 0 (heads aligned across all columns), and the bottom is cut at the
    # white neck-tape. The head-to-tape distance is measured once on the first
    # valid frame and LOCKED for every subsequent column so they stack cleanly.
    CROP_HEAD = True
    CROP_STRIP_WIDTH = 7          # analysis strip width around center column (px)
    AUTO_TRIM_TOP_WALL = True     # remove rows that are wall in any output slice
    TOP_WALL_V_MIN = 150          # wall is bright and weakly saturated
    TOP_WALL_S_MAX = 55
    TOP_WALL_MAX_ROW_FRACTION = 0.0
    TOP_WALL_CLEAR_RUN = 5        # clear rows required to confirm the head
    TOP_WALL_SCAN_FRACTION = 0.90 # inspect up to 90% height for zoomed-out shots
    # "White" tape test in HSV: bright (high Value) + washed-out (low Sat).
    # The tape reads V~195+, S~5-35; skin reads V<160 with S~90-140, so these
    # thresholds give a wide margin against bright/specular skin highlights.
    WHITE_V_MIN = 180            # min HSV Value to count a pixel as white
    WHITE_S_MAX = 45             # max HSV Saturation to count a pixel as white
    WHITE_ROW_FRACTION = 0.6     # fraction of the strip row that must be white
    TAPE_MIN_RUN = 4             # consecutive white rows needed to confirm tape
    TAPE_SEARCH_MIN_OFFSET = 10  # start tape search this far below the head top

    # --- Output / equirectangular UV map ---
    # Final image is stretched to a strict 2:1 ratio (Width = 2 * Height).
    # Use a high-quality kernel since we upscale horizontally.
    RESIZE_INTERPOLATION = cv2.INTER_LANCZOS4   # or cv2.INTER_CUBIC

    # Misc
    SHOW_PROGRESS_EVERY = 30          # log cadence (frames)


# ----------------------------------------------------------------------------
# Stage 1 -- Segmentation & centering
# ----------------------------------------------------------------------------
def preprocess_for_otsu_segmentation(frame_bgr, cfg):
    """Apply extreme tonal separation on L before Otsu (analysis copy only)."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, _, _ = cv2.split(lab)

    gamma = float(cfg.OTSU_SHADOW_GAMMA)
    l_norm = l_channel.astype(np.float32) / 255.0
    shadow_crushed = np.power(l_norm, gamma)

    # Smoothly push only the original upper tonal range toward white.
    highlight_weight = np.clip((l_norm - 0.5) / 0.5, 0.0, 1.0)
    highlight_weight = highlight_weight ** 2 * (3.0 - 2.0 * highlight_weight)
    highlight_amount = np.clip(float(cfg.OTSU_HIGHLIGHTS) / 100.0, 0.0, 1.0)
    highlighted = shadow_crushed + (
        (1.0 - shadow_crushed) * highlight_weight * highlight_amount
    )

    contrast = float(cfg.OTSU_CONTRAST_FACTOR)
    contrasted = (highlighted * 255.0 - 127.5) * contrast + 127.5
    return np.clip(contrasted, 0.0, 255.0).astype(np.uint8)


def _wall_cleanliness_score(lab_rows):
    """Higher score = brighter and closer to neutral (achromatic) wall."""
    chroma_from_neutral = np.hypot(
        lab_rows[:, 1] - 128.0, lab_rows[:, 2] - 128.0
    )
    return lab_rows[:, 0] - 1.8 * chroma_from_neutral


def estimate_background_field(lab, cfg):
    """Estimate a 2D (H, W, 3) Lab background model across the frame.

    Samples both left and right margins (stepping inward if an outer border
    contains a doorframe/curtain in a zoomed-out room shot), smooths each
    vertical profile, and linearly interpolates horizontally to track uneven
    room lighting across wide backgrounds.
    """
    h, w = lab.shape[:2]
    sw = max(8, int(round(w * cfg.BACKGROUND_SAMPLE_FRACTION)))
    sw_inner = min(w // 4, sw * 2)
    stride = max(1, sw // 16)

    bg_l = np.median(lab[:, :sw:stride], axis=1)
    bg_r = np.median(lab[:, w - sw::stride], axis=1)

    if sw_inner > sw + 4:
        inner_l = np.median(lab[:, sw:sw_inner:stride], axis=1)
        inner_r = np.median(lab[:, w - sw_inner:w - sw:stride], axis=1)
        if_better_l = (
            _wall_cleanliness_score(inner_l) - _wall_cleanliness_score(bg_l)
        ) > 25.0
        if_better_r = (
            _wall_cleanliness_score(inner_r) - _wall_cleanliness_score(bg_r)
        ) > 25.0
        bg_l = np.where(if_better_l[:, None], inner_l, bg_l)
        bg_r = np.where(if_better_r[:, None], inner_r, bg_r)

    score_l = _wall_cleanliness_score(bg_l)
    score_r = _wall_cleanliness_score(bg_r)
    bg_l = np.where((score_r - score_l)[:, None] > 25.0, bg_r, bg_l)
    bg_r = np.where((score_l - score_r)[:, None] > 25.0, bg_l, bg_r)

    blur_size = max(1, int(cfg.BACKGROUND_PROFILE_BLUR))
    if blur_size % 2 == 0:
        blur_size += 1
    bg_l = cv2.GaussianBlur(
        bg_l.reshape(h, 1, 3), (1, blur_size), 0
    ).reshape(h, 3)
    bg_r = cv2.GaussianBlur(
        bg_r.reshape(h, 1, 3), (1, blur_size), 0
    ).reshape(h, 3)

    alpha = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    return bg_l[:, None, :] * (1.0 - alpha) + bg_r[:, None, :] * alpha


def build_subject_mask(frame_bgr, cfg):
    """Build the segmentation mask using Lab background distance or Otsu.

    The default method models a 2D Lab background field from clean side margins
    and treats pixels brighter than the background with near-zero chromaticity
    difference as illuminated wall (lens vignette / room spotlight) rather than
    foreground. Applied only to the analysis copy; slit-scan pixels always
    retain the original video colours.
    """
    h, w = frame_bgr.shape[:2]
    blurred = cv2.GaussianBlur(frame_bgr, cfg.GAUSSIAN_KERNEL, 0)

    if cfg.SEGMENTATION_METHOD in ("otsu", "enhanced_otsu"):
        if cfg.SEGMENTATION_METHOD == "enhanced_otsu":
            gray = preprocess_for_otsu_segmentation(blurred, cfg)
        else:
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    elif cfg.SEGMENTATION_METHOD == "background":
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_field = estimate_background_field(lab, cfg)

        # Only darkening (L < bg_L) or chromatic difference counts as subject;
        # achromatic pixels brighter than the margins are lit white wall.
        d_dark = np.maximum(0.0, bg_field[:, :, 0] - lab[:, :, 0])
        d_chroma = np.hypot(
            lab[:, :, 1] - bg_field[:, :, 1],
            lab[:, :, 2] - bg_field[:, :, 2],
        )
        achromatic_wall_shade = (
            (d_chroma < 6.5)
            & (lab[:, :, 0] > 120.0)
            & (bg_field[:, :, 0] > 135.0)
        )
        d_dark = np.where(
            achromatic_wall_shade, np.maximum(0.0, d_dark - 10.0), d_dark
        )
        colour_distance = np.hypot(d_dark, 1.6 * d_chroma)
        mask = np.where(
            colour_distance >= cfg.BACKGROUND_DISTANCE_THRESHOLD, 255, 0
        ).astype(np.uint8)

        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, cfg.MORPH_OPEN_KERNEL
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    else:
        raise ValueError(
            f"Unknown segmentation method: {cfg.SEGMENTATION_METHOD!r}"
        )

    close_kx = max(9, min(int(cfg.MORPH_CLOSE_KERNEL[0]), min(h, w) // 32))
    close_ky = max(9, min(int(cfg.MORPH_CLOSE_KERNEL[1]), min(h, w) // 32))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kx, close_ky)
    )
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)


def largest_subject_contour(mask, cfg):
    """Return the largest valid external foreground contour, or None."""
    h, w = mask.shape[:2]
    min_area = max(40, min(int(cfg.MIN_CONTOUR_AREA), int(h * w * 0.00025)))
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return None
    return contour


def head_subject_contour(mask, cfg, center_col=None, lower_limit=None):
    """Return the head contour, robust to zoomed-out framing and edge clutter.

    When `lower_limit` (chin line) is provided, only foreground above that row
    is considered and contours reaching down toward the chin near `center_col`
    are preferred over detached wall/corner artifacts higher up in the room.
    """
    h, w = mask.shape[:2]
    if center_col is None:
        center_col = w / 2.0

    work_mask = mask
    if lower_limit is not None:
        ly = min(max(int(lower_limit), 1), h)
        work_mask = np.zeros_like(mask)
        work_mask[:ly, :] = mask[:ly, :]
    else:
        ly = h

    min_area = max(40, min(int(cfg.MIN_CONTOUR_AREA), int(ly * w * 0.00025)))
    contours, _ = cv2.findContours(
        work_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return None

    # Ignore objects stuck exclusively in the far left/right 8% frame borders
    # whenever any interior contour exists.
    margin_x = int(round(w * 0.08))
    interior = [
        c for c in valid
        if (cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] > margin_x)
        and (cv2.boundingRect(c)[0] < w - margin_x)
    ]
    pool = interior if interior else valid

    if lower_limit is not None:
        reach_tol = max(30, int(round(ly * 0.18)))
        reaching = [
            c for c in pool
            if (cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3]) >= (ly - reach_tol)
        ]
        if reaching:
            pool = reaching
        # Among chin-connected (or interior) contours, pick the substantial
        # one horizontally aligned with center_col.
        max_area = max(cv2.contourArea(c) for c in pool)
        substantial = [c for c in pool if cv2.contourArea(c) >= 0.2 * max_area]
        return min(
            substantial,
            key=lambda c: abs(
                (cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] * 0.5)
                - float(center_col)
            ),
        )

    return min(pool, key=lambda contour: cv2.boundingRect(contour)[1])


def contour_top(contour):
    """Topmost y coordinate of a contour."""
    return int(contour[:, 0, 1].min()) if contour is not None else None


def compute_subject_centroid(frame_bgr, cfg):
    """Segment the subject and return the full-body contour centroid.

    Kept for compatibility / debugging. The pipeline uses compute_head_centroid.
    """
    mask = build_subject_mask(frame_bgr, cfg)
    largest = largest_subject_contour(mask, cfg)
    if largest is None:
        return None, mask

    M = cv2.moments(largest)
    if abs(M["m00"]) < 1e-6:
        return None, mask

    cx = int(round(M["m10"] / M["m00"]))
    cy = int(round(M["m01"] / M["m00"]))
    return (cx, cy), mask


def compute_head_region(
    frame_bgr,
    cfg,
    center_col=None,
    band_height=None,
    fixed_limits=None,
    lower_limit=None,
):
    """Return the head-only centroid, mask, contour and vertical limits.

    Without `fixed_limits`, the upper limit is detected from the current
    frame (constrained above `lower_limit` when known). With `(upper, lower)`,
    the mask is clipped to that absolute band and contours near `center_col`
    are tracked so zoomed-out room clutter on the sides cannot steal focus.
    """
    h, w = frame_bgr.shape[:2]
    if center_col is None:
        center_col = w // 2
    if band_height is None:
        band_height = cfg.HEAD_CENTROID_BAND

    mask = build_subject_mask(frame_bgr, cfg)
    if fixed_limits is None:
        subject_contour = head_subject_contour(
            mask, cfg, center_col=center_col, lower_limit=lower_limit
        )
        if subject_contour is None:
            return None, mask, None, None
        head_top = contour_top(subject_contour)
        if lower_limit is not None:
            head_bottom = min(max(int(lower_limit), head_top + 1), h)
        else:
            head_bottom = min(head_top + int(band_height), h)
    else:
        head_top = min(max(int(fixed_limits[0]), 0), h)
        head_bottom = min(max(int(fixed_limits[1]), head_top), h)

    band_h = max(1, head_bottom - head_top)
    min_area = max(30, min(int(cfg.MIN_CONTOUR_AREA), int(band_h * band_h * 0.04)))

    head_mask = np.zeros_like(mask)
    head_mask[head_top:head_bottom, :] = mask[head_top:head_bottom, :]
    result_mask = head_mask if fixed_limits is not None else mask
    contours, _ = cv2.findContours(
        head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return None, result_mask, None, (head_top, head_bottom)

    max_dist = max(band_h * 1.6, w * 0.25)
    near = [
        c for c in valid
        if abs(
            (cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] * 0.5)
            - float(center_col)
        ) <= max_dist
    ]
    candidates = near if near else valid
    contour = max(candidates, key=cv2.contourArea)

    M = cv2.moments(contour)
    if abs(M["m00"]) < 1e-6:
        return None, result_mask, contour, (head_top, head_bottom)

    cx = float(M["m10"] / M["m00"])
    cy = float(M["m01"] / M["m00"])
    return (cx, cy), result_mask, contour, (head_top, head_bottom)


def select_head_lower_limit(frame_bgr, cfg, timestamp=None, fixed_upper=None):
    """Interactively select a fixed lower head boundary on a reference frame.

    `fixed_upper` is the absolute y-coordinate locked from the first frame.
    Left-click the chin/lower boundary, then press Enter. The returned value
    is the absolute lower y-coordinate, so neither crop boundary moves.
    Escape cancels.
    """
    mask = build_subject_mask(frame_bgr, cfg)
    subject_contour = head_subject_contour(mask, cfg)
    detected_top = contour_top(subject_contour)
    if subject_contour is None or detected_top is None:
        raise RuntimeError("Could not detect the head top for manual selection.")
    upper = detected_top if fixed_upper is None else int(fixed_upper)

    window = "Select lower head limit"
    state = {"lower": None, "hover": upper + cfg.HEAD_CENTROID_BAND}

    def on_mouse(event, _x, y, _flags, _param):
        state["hover"] = y
        if event == cv2.EVENT_LBUTTONDOWN and y > upper:
            state["lower"] = y

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        view = frame_bgr.copy()
        # Magenta = Lab segmentation contour.
        cv2.drawContours(view, [subject_contour], -1, (255, 0, 255), 2)
        # Cyan = fixed upper limit locked from the first frame.
        cv2.line(view, (0, upper), (view.shape[1] - 1, upper),
                 (255, 255, 0), 2)

        lower = state["lower"] if state["lower"] is not None else state["hover"]
        lower = max(upper + 1, min(int(lower), view.shape[0] - 1))
        # Yellow when selected, orange while hovering.
        color = (0, 255, 255) if state["lower"] is not None else (0, 165, 255)
        cv2.line(view, (0, lower), (view.shape[1] - 1, lower), color, 2)

        cv2.rectangle(view, (0, 0), (view.shape[1], 108), (0, 0, 0), -1)
        time_text = f"Reference time: {timestamp:.2f}s" if timestamp is not None else ""
        cv2.putText(view, time_text, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1)
        cv2.putText(view, "CYAN: fixed upper limit", (10, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)
        cv2.putText(view, "Click chin limit (YELLOW)", (10, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        cv2.putText(view, "ENTER confirm fixed lower limit | ESC cancel", (10, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
        cv2.imshow(window, view)

        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13) and state["lower"] is not None:
            lower_y = int(state["lower"])
            cv2.destroyWindow(window)
            return lower_y
        if key == 27:
            cv2.destroyWindow(window)
            return None


def compute_head_centroid(frame_bgr, cfg, center_col=None, band_height=None):
    """Return the head-only centroid and full Otsu subject mask."""
    centroid, mask, _, _ = compute_head_region(
        frame_bgr, cfg, center_col=center_col, band_height=band_height
    )
    return centroid, mask


def smooth_centroid_cx(raw_cx, prev_cx, max_step):
    """Enforce temporal continuity: limit per-frame centroid change."""
    if raw_cx is None:
        return prev_cx
    if prev_cx is None:
        return float(raw_cx)
    delta = float(raw_cx) - float(prev_cx)
    delta = max(-max_step, min(max_step, delta))
    return prev_cx + delta


def center_frame_on_centroid(frame_bgr, centroid, cfg):
    """Horizontally translate the frame so the subject centroid locks to the
    center column. Vertical position is left untouched.

    ``centroid`` may be (cx, cy) with float cx. If unavailable, unchanged.
    """
    h, w = frame_bgr.shape[:2]
    center_col = w // 2

    if centroid is None:
        return frame_bgr, center_col

    cx, _ = centroid
    shift_x = center_col - cx

    M = np.float32([[1, 0, shift_x], [0, 1, 0]])
    centered = cv2.warpAffine(
        frame_bgr, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return centered, center_col


# ----------------------------------------------------------------------------
# Stage 2 -- Green dot detection & optical-flow velocity
# ----------------------------------------------------------------------------
def build_green_mask(frame_bgr, cfg):
    """Return a binary mask isolating the bright chroma-green tracking dots."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cfg.GREEN_LOWER, cfg.GREEN_UPPER)
    # Light cleanup to merge dot pixels and drop speckle.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    return mask


def detect_green_dots(frame_bgr, cfg):
    """Find the centers of the green tracking dots.

    Strategy: contour centroids within the green mask (robust for round dots).
    Falls back to goodFeaturesToTrack constrained to the mask if no contours
    are found.

    Returns
    -------
    np.ndarray of shape (N, 1, 2), dtype float32 -- LK-compatible points,
    or None if nothing was detected.
    """
    mask = build_green_mask(frame_bgr, cfg)

    points = []
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for c in contours:
        if cv2.contourArea(c) < cfg.MIN_DOT_AREA:
            continue
        M = cv2.moments(c)
        if abs(M["m00"]) < 1e-6:
            continue
        px = M["m10"] / M["m00"]
        py = M["m01"] / M["m00"]
        points.append([[px, py]])

    if not points:
        # Fallback: corner features restricted to the green region.
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=cfg.MAX_CORNERS, qualityLevel=0.2,
            minDistance=7, mask=mask,
        )
        if corners is not None:
            return corners.astype(np.float32)
        return None

    return np.array(points, dtype=np.float32)


def track_dots(prev_gray, curr_gray, prev_pts, cfg):
    """Track dots from prev->curr with Lucas-Kanade and forward-backward
    validation. Returns surviving (prev_pts, curr_pts) pairs.

    Returns
    -------
    good_prev, good_curr : np.ndarray (M, 1, 2) | (None, None)
    """
    if prev_pts is None or len(prev_pts) == 0:
        return None, None

    # Forward pass: prev -> curr
    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, prev_pts, None, **cfg.LK_PARAMS
    )
    if curr_pts is None:
        return None, None

    # Backward pass: curr -> prev (forward-backward consistency check).
    back_pts, status_b, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, curr_pts, None, **cfg.LK_PARAMS
    )
    if back_pts is None:
        return None, None

    fb_error = np.linalg.norm(prev_pts - back_pts, axis=2).reshape(-1)
    status = status.reshape(-1)
    status_b = status_b.reshape(-1)

    valid = (status == 1) & (status_b == 1) & (fb_error < cfg.FB_ERROR_THRESHOLD)
    if not np.any(valid):
        return None, None

    good_prev = prev_pts[valid]
    good_curr = curr_pts[valid]
    return good_prev, good_curr


def filter_tracks_on_green(good_prev, good_curr, frame_bgr, cfg):
    """Drop tracked points that are no longer on a green dot.

    Lucas-Kanade happily keeps following skin/background texture after a dot
    leaves view, and forward-backward validation cannot catch that drift
    because it is self-consistent. Anchoring every surviving track to the
    green mask forces re-detection instead of measuring body sway.
    """
    if good_prev is None or good_curr is None or len(good_curr) == 0:
        return good_prev, good_curr

    mask = build_green_mask(frame_bgr, cfg)
    # Tolerate small localisation error around the dot border.
    radius = int(cfg.GREEN_ANCHOR_RADIUS)
    if radius > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        mask = cv2.dilate(mask, kernel)

    h, w = mask.shape[:2]
    keep = []
    for i, pt in enumerate(good_curr[:, 0]):
        x = int(round(pt[0]))
        y = int(round(pt[1]))
        keep.append(0 <= x < w and 0 <= y < h and mask[y, x] > 0)
    keep = np.array(keep, dtype=bool)
    if not np.any(keep):
        return None, None
    return good_prev[keep], good_curr[keep]


def mean_horizontal_displacement(good_prev, good_curr):
    """Average horizontal displacement (delta_x) over all tracked dots."""
    if good_prev is None or good_curr is None or len(good_curr) == 0:
        return 0.0
    dx = (good_curr[:, 0, 0] - good_prev[:, 0, 0])
    return float(np.mean(dx))


def median_horizontal_displacement(good_prev, good_curr):
    """Median horizontal displacement, robust against a few drifting tracks."""
    if good_prev is None or good_curr is None or len(good_curr) == 0:
        return 0.0
    dx = (good_curr[:, 0, 0] - good_prev[:, 0, 0])
    return float(np.median(dx))


def face_flow_region(frame_bgr, cfg, fixed_limits=None):
    """Head-center mask for rotation measurement (subject × band × mid strip)."""
    mask = build_subject_mask(frame_bgr, cfg)
    h, w = mask.shape[:2]
    region = np.zeros_like(mask)
    if fixed_limits is not None:
        upper = min(max(int(fixed_limits[0]), 0), h)
        lower = min(max(int(fixed_limits[1]), upper), h)
    else:
        upper, lower = 0, h
    region[upper:lower, :] = mask[upper:lower, :]

    columns_with_head = np.where(region.any(axis=0))[0]
    if len(columns_with_head) == 0:
        return None
    x0, x1 = int(columns_with_head[0]), int(columns_with_head[-1])
    head_center = (x0 + x1) / 2.0
    half_width = (x1 - x0) * cfg.FACE_FLOW_CENTER_FRACTION / 2.0
    keep_from = max(int(round(head_center - half_width)), 0)
    keep_to = min(int(round(head_center + half_width)) + 1, w)
    region[:, :keep_from] = 0
    region[:, keep_to:] = 0

    erode = min(
        int(cfg.FACE_FLOW_EDGE_ERODE),
        max(1, (keep_to - keep_from) // 5),
    )
    if erode > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1)
        )
        region = cv2.erode(region, kernel)
    return region if np.any(region) else None


def detect_face_features(frame_bgr, cfg, fixed_limits=None, gray=None):
    """Detect trackable natural-texture features inside the head band."""
    region = face_flow_region(frame_bgr, cfg, fixed_limits=fixed_limits)
    if region is None:
        return None
    if gray is None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=cfg.FACE_FLOW_MAX_CORNERS,
        qualityLevel=cfg.FACE_FLOW_QUALITY,
        minDistance=cfg.FACE_FLOW_MIN_DISTANCE,
        mask=region,
    )
    if corners is None:
        return None
    return corners.astype(np.float32)


def filter_tracks_on_face(good_prev, good_curr, frame_bgr, cfg,
                          fixed_limits=None):
    """Drop tracks that left the valid center-of-head region."""
    if good_prev is None or good_curr is None or len(good_curr) == 0:
        return good_prev, good_curr
    region = face_flow_region(frame_bgr, cfg, fixed_limits=fixed_limits)
    if region is None:
        return None, None
    h, w = region.shape[:2]
    keep = []
    for pt in good_curr[:, 0]:
        x = int(round(pt[0]))
        y = int(round(pt[1]))
        keep.append(0 <= x < w and 0 <= y < h and region[y, x] > 0)
    keep = np.array(keep, dtype=bool)
    if not np.any(keep):
        return None, None
    return good_prev[keep], good_curr[keep]


# ----------------------------------------------------------------------------
# Stage 3 -- Slit-scan accumulation
# ----------------------------------------------------------------------------
def enforce_equirectangular_ratio(panorama, cfg):
    """Stretch the raw slit-scan panorama to a perfect 2:1 equirectangular
    aspect ratio (Width = 2 * Height) for use as a spherical UV map.

    The vertical resolution is preserved; only the width is resampled, so
    high-quality interpolation (Lanczos / cubic) keeps skin texture sharp.
    """
    final_height = panorama.shape[0]
    target_width = final_height * 2  # mandatory equirectangular relationship

    stretched = cv2.resize(
        panorama,
        (target_width, final_height),
        interpolation=cfg.RESIZE_INTERPOLATION,
    )
    return stretched


def extract_center_column(frame_bgr, center_col, width):
    """Return a (H, width, 3) slice centered on `center_col`."""
    h, w = frame_bgr.shape[:2]
    half = max(width // 2, 0)
    x0 = max(center_col - half, 0)
    x1 = min(x0 + width, w)
    x0 = max(x1 - width, 0)  # clamp to keep exact width near the edge
    return frame_bgr[:, x0:x1].copy()


def find_head_top_and_tape(centered, center_col, cfg, known_head_top=None):
    """Locate the global head top and, in a center strip, the white neck-tape.

    - Head top  : first subject row (Otsu foreground) scanning top->bottom.
    - Tape top  : first sustained run of "white" rows (bright + low-saturation)
                  below the head -- i.e. where neck/skin ends and tape begins.

    Returns
    -------
    (head_top, tape_top) : tuple[int | None, int | None]
        Row indices in the centered frame. Either may be None if not found.
    """
    h, w = centered.shape[:2]

    # Subject mask (same recipe as Stage 1) for the head top.
    mask = build_subject_mask(centered, cfg)

    half = max(cfg.CROP_STRIP_WIDTH // 2, 0)
    x0 = max(center_col - half, 0)
    x1 = min(center_col + half + 1, w)

    if known_head_top is None:
        subject_contour = head_subject_contour(mask, cfg)
        if subject_contour is None:
            return None, None
        head_top = contour_top(subject_contour)
    else:
        # Horizontal centering does not change y. Reusing the top detected in
        # the raw frame prevents black warp borders from confusing Otsu.
        head_top = int(known_head_top)

    # White-tape detection in HSV within the same strip.
    strip = centered[:, x0:x1]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.int32)
    V = hsv[:, :, 2].astype(np.int32)
    white = (V >= cfg.WHITE_V_MIN) & (S <= cfg.WHITE_S_MAX)
    white_frac = white.mean(axis=1)

    start = min(head_top + cfg.TAPE_SEARCH_MIN_OFFSET, h)
    run = 0
    tape_top = None
    for r in range(start, h):
        if white_frac[r] >= cfg.WHITE_ROW_FRACTION:
            run += 1
            if run >= cfg.TAPE_MIN_RUN:
                tape_top = r - cfg.TAPE_MIN_RUN + 1
                break
        else:
            run = 0

    return head_top, tape_top


def extract_head_column(centered, center_col, head_top, crop_height, cfg):
    """Like `extract_center_column`, but cropped vertically to the locked
    head->tape band: starts at `head_top` (head aligned to row 0) and spans
    exactly `crop_height` px (bottom-padded with black if the frame is short).
    """
    col = extract_center_column(centered, center_col, cfg.SLICE_WIDTH)
    h, w = col.shape[:2]
    y0 = min(max(head_top, 0), h)
    y1 = min(y0 + crop_height, h)
    crop = col[y0:y1]
    if crop.shape[0] < crop_height:
        pad = np.zeros(
            (crop_height - crop.shape[0], w, col.shape[2]), dtype=col.dtype
        )
        crop = np.vstack([crop, pad])
    return crop


def trim_panorama_top_wall(panorama, cfg, fg_panorama=None):
    """Crop white/background wall from the top of the panorama across all scales.

    Combines the per-column Lab foreground mask (`fg_panorama`, which handles
    warm/cool indoor white balance and dim auto-exposure) with HSV bright-wall
    detection (which also clears bright wall valleys between hair strands).
    """
    h, w = panorama.shape[:2]
    if h < 4 or w < 1:
        return panorama, 0

    hsv = cv2.cvtColor(panorama, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hsv_wall = (
        (value >= int(cfg.TOP_WALL_V_MIN))
        & (saturation <= int(cfg.TOP_WALL_S_MAX))
    )

    if fg_panorama is not None and fg_panorama.shape[:2] == (h, w):
        wall = (fg_panorama == 0) | hsv_wall
    else:
        wall = hsv_wall.copy()
        lab = cv2.cvtColor(panorama, cv2.COLOR_BGR2LAB).astype(np.float32)
        top_med = np.median(lab[:max(1, min(3, h)), :, :], axis=(0, 1))
        top_std = float(np.std(lab[0, :, 0]))
        if top_med[0] > 120.0 and top_std < 22.0:
            d_dark = np.maximum(0.0, top_med[0] - lab[:, :, 0])
            d_chroma = np.hypot(
                lab[:, :, 1] - top_med[1], lab[:, :, 2] - top_med[2]
            )
            wall |= (
                np.hypot(d_dark, 1.6 * d_chroma)
                < float(cfg.BACKGROUND_DISTANCE_THRESHOLD)
            )

    clear_run = min(int(cfg.TOP_WALL_CLEAR_RUN), max(2, h // 25))
    scan_rows = max(clear_run, int(round(h * float(cfg.TOP_WALL_SCAN_FRACTION))))
    scan_rows = min(scan_rows, h)

    # Find where the head begins in each column (first sustained non-wall run).
    crown_rows = np.zeros(w, dtype=np.int32)
    for col_idx in range(w):
        run_len = 0
        found = scan_rows
        col_wall = wall[:scan_rows, col_idx]
        for row_idx in range(scan_rows):
            if not col_wall[row_idx]:
                run_len += 1
                if run_len >= clear_run:
                    found = row_idx - clear_run + 1
                    break
            else:
                run_len = 0
        crown_rows[col_idx] = found

    med_crown = int(np.median(crown_rows))
    max_crown = int(np.max(crown_rows))
    est_head_h = max(1, h - med_crown)

    # Normal spin: trim to the lowest crown so no column retains wall.
    # Outlier dip (e.g. ducking to press Stop): cap global trim so the head is
    # preserved, then vertically stretch only the dipped outlier columns.
    if max_crown - med_crown <= int(round(0.32 * est_head_h)) and max_crown < h - clear_run:
        trim_rows = max_crown
    else:
        p95 = int(np.percentile(crown_rows, 95))
        trim_rows = min(p95, med_crown + int(round(0.28 * est_head_h)), h - clear_run)
        trim_rows = max(0, trim_rows)

    trimmed = panorama[trim_rows:, :].copy()
    new_h = trimmed.shape[0]
    if new_h >= 4 and max_crown > trim_rows:
        for col_idx in range(w):
            extra = int(crown_rows[col_idx]) - trim_rows
            if 0 < extra < new_h - 2:
                valid_slice = trimmed[extra:, col_idx : col_idx + 1]
                trimmed[:, col_idx : col_idx + 1] = cv2.resize(
                    valid_slice,
                    (1, new_h),
                    interpolation=cv2.INTER_LINEAR,
                )

    return trimmed, int(trim_rows)


# ----------------------------------------------------------------------------
# Video I/O helpers
# ----------------------------------------------------------------------------
DEFAULT_INPUT_STEM = "input_video"
SUPPORTED_VIDEO_EXTENSIONS = (".mov", ".mp4", ".avi", ".mkv", ".m4v", ".webm")


def resolve_input_video(explicit_path=None):
    """Return an input video path.

    When *explicit_path* is given, it is returned unchanged. Otherwise the
    first ``input_video.<ext>`` found next to this script is used (``.mov``
    before ``.mp4``, etc.). OpenCV decodes the container; no extra codec
    logic is required beyond what ``VideoCapture`` already supports.
    """
    if explicit_path is not None:
        return explicit_path
    for ext in SUPPORTED_VIDEO_EXTENSIONS:
        candidate = DEFAULT_INPUT_STEM + ext
        if os.path.isfile(candidate):
            return candidate
    return DEFAULT_INPUT_STEM + ".mov"


def open_video(path):
    """Open a video file with OpenCV and raise a clear error on failure."""
    if not os.path.isfile(path):
        exts = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise FileNotFoundError(
            f"Input video not found: '{path}'. "
            f"Place {DEFAULT_INPUT_STEM}.mov or {DEFAULT_INPUT_STEM}.mp4 "
            f"next to this script, or pass --input. Supported extensions: {exts}."
        )

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(
            f"OpenCV could not open '{path}'. "
            "The file exists but its codec may not be available on this machine."
        )
    return cap


def _probe_video_and_sample_frames(path, max_samples=8):
    """Return `(total_frames, sample_frames)` safely for both MP4/MOV and WebM.

    Browser MediaRecorder `.webm` streams lack a seek index and report negative
    or huge `CAP_PROP_FRAME_COUNT`; seeking on them breaks VP9 reference frames.
    When the header count is invalid or the file is `.webm`, we count via a
    single sequential `grab()` pass without ever seeking backwards.
    """
    cap = open_video(path)
    raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ext = os.path.splitext(str(path))[1].lower()
    seekable = (0 < raw_total < 1_000_000) and ext != ".webm"

    samples = []
    if seekable:
        indices = sorted({
            int(round(i * (raw_total - 1) / max(1, max_samples - 1)))
            for i in range(min(max_samples, raw_total))
        })
        for idx in indices:
            if idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                samples.append(frame)
        cap.release()
        if samples:
            return raw_total, samples
        # Fallback to sequential scan if container seeking failed.
        cap = open_video(path)

    count = 0
    sample_stride = 20
    while cap.grab():
        if count == 0 or (count % sample_stride == 0 and len(samples) < max_samples):
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                samples.append(frame)
        count += 1
    cap.release()
    return count, samples


def write_image(path, image):
    """Write an image safely when a Windows path contains Unicode characters."""
    extension = os.path.splitext(str(path))[1] or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise IOError(f"OpenCV could not encode output image as '{extension}'.")
    try:
        encoded.tofile(str(path))
    except OSError as exc:
        raise IOError(f"Could not write output image to '{path}': {exc}") from exc
    if not os.path.isfile(path):
        raise IOError(f"Output image was not created: '{path}'.")


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def run(cfg, progress_callback=None):
    """Process the video end-to-end and write the panorama.

    ``progress_callback(frame, total_frames)`` is optional and lets frontends
    report real progress while the CPU-heavy frame loop is running.
    """
    total_frames, sample_frames = _probe_video_and_sample_frames(
        cfg.INPUT_VIDEO, max_samples=8
    )
    if not sample_frames:
        raise IOError("Could not read the first frame.")
    first_frame = sample_frames[0]

    if progress_callback is not None:
        progress_callback(0, total_frames)
    print(f"[info] Opened '{cfg.INPUT_VIDEO}' ({total_frames} frames).")
    seg_extra = ""
    if cfg.SEGMENTATION_METHOD == "background":
        seg_extra = f" (distance={cfg.BACKGROUND_DISTANCE_THRESHOLD})"
    elif cfg.SEGMENTATION_METHOD == "enhanced_otsu":
        seg_extra = (
            f" (gamma={cfg.OTSU_SHADOW_GAMMA}, "
            f"highlights={cfg.OTSU_HIGHLIGHTS}, "
            f"contrast={cfg.OTSU_CONTRAST_FACTOR})"
        )
    print(f"[info] Segmentation method: {cfg.SEGMENTATION_METHOD}{seg_extra}")
    print(f"[info] Rotation tracking: {cfg.TRACKING_METHOD}")

    # Resolve any externally supplied lower limit (e.g. UI chin line) BEFORE
    # locking the upper limit so head detection ignores torso/shirt below chin
    # and detached ceiling/corner clutter in zoomed-out shots.
    known_lower = None
    if cfg.CROP_HEAD and cfg.FIXED_LOWER_Y is not None:
        known_lower = min(max(int(cfg.FIXED_LOWER_Y), 2), first_frame.shape[0])

    sample_tops = []
    first_centroid = None
    ref_sample_cx = first_frame.shape[1] // 2
    for idx, sframe in enumerate(sample_frames):
        s_centroid, _, _, s_limits = compute_head_region(
            sframe,
            cfg,
            center_col=ref_sample_cx,
            lower_limit=known_lower,
        )
        if idx == 0:
            first_centroid = s_centroid
        if s_centroid is not None:
            ref_sample_cx = int(round(s_centroid[0]))
        if s_limits is not None:
            sample_tops.append(int(s_limits[0]))

    if not sample_tops:
        if cfg.CROP_HEAD:
            raise RuntimeError("Could not detect the head in the video.")
        detected_first_top = 0
    else:
        detected_first_top = int(min(sample_tops))

    if known_lower is not None and known_lower > detected_first_top:
        est_h = known_lower - detected_first_top
        upper_pad = min(int(cfg.UPPER_LIMIT_PADDING), max(2, est_h // 15))
    else:
        upper_pad = int(cfg.UPPER_LIMIT_PADDING)
    fixed_upper = max(0, detected_first_top - upper_pad)

    first_tape = None
    if cfg.CROP_HEAD and known_lower is None:
        first_centered, first_center_col = center_frame_on_centroid(
            first_frame, first_centroid, cfg
        )
        _, first_tape = find_head_top_and_tape(
            first_centered, first_center_col, cfg,
            known_head_top=detected_first_top,
        )

    fixed_lower = known_lower
    if cfg.CROP_HEAD and fixed_lower is None and cfg.MANUAL_HEAD_HEIGHT is not None:
        fixed_lower = fixed_upper + int(cfg.MANUAL_HEAD_HEIGHT)

    if cfg.CROP_HEAD and cfg.SELECT_LOWER_LIMIT and fixed_lower is None:
        ref_cap = open_video(cfg.INPUT_VIDEO)
        ref_cap.set(cv2.CAP_PROP_POS_MSEC, cfg.SELECT_LIMIT_TIME * 1000.0)
        ret, reference_frame = ref_cap.read()
        ref_cap.release()
        if not ret:
            reference_frame = first_frame
        selected = select_head_lower_limit(
            reference_frame, cfg, timestamp=cfg.SELECT_LIMIT_TIME,
            fixed_upper=fixed_upper,
        )
        if selected is not None:
            fixed_lower = selected
            print(f"[info] Fixed lower limit selected at "
                  f"{cfg.SELECT_LIMIT_TIME:.2f}s: y={fixed_lower}px.")
        else:
            print("[info] Manual selection cancelled; using automatic tape detection.")

    if not cfg.CROP_HEAD:
        fixed_upper = 0
        fixed_lower = first_frame.shape[0]
    elif fixed_lower is None:
        fixed_lower = first_tape
    if fixed_lower is None:
        raise RuntimeError(
            "Could not detect the lower limit in the first frame. "
            "Use --select-lower-limit or --head-height N."
        )
    fixed_lower = min(int(fixed_lower), first_frame.shape[0])
    if fixed_lower <= fixed_upper:
        raise RuntimeError(
            f"Invalid fixed crop limits: upper={fixed_upper}, lower={fixed_lower}."
        )
    crop_height = fixed_lower - fixed_upper

    fixed_mode = cfg.FIXED_INTERVAL and cfg.FIXED_INTERVAL > 0
    if fixed_mode:
        print(f"[info] Fixed-interval mode: emitting one column every "
              f"{cfg.FIXED_INTERVAL} frame(s) (green-dot tracking disabled).")
    if cfg.CROP_HEAD:
        print(
            f"[info] Fixed crop limits: upper y={fixed_upper}px "
            f"(detected {detected_first_top}px, padding "
            f"{upper_pad}px), lower y={fixed_lower}px, "
            f"height={crop_height}px."
        )
    print(f"[info] Head-only centroid with continuity "
          f"(base step {cfg.CENTROID_MAX_STEP} px/frame).")

    # Open a fresh sequential reader from frame 0 (never seek backwards, so
    # browser MediaRecorder WebM VP8/VP9 files decode every frame cleanly).
    cap = open_video(cfg.INPUT_VIDEO)

    columns = []                # accumulated vertical slices (subject present)
    fg_columns = []             # matching foreground-mask columns
    all_columns = []            # fallback if subject mask is sparse everywhere
    all_fg_columns = []
    accumulated_rotation = 0.0  # signed running sum of delta_x
    prev_gray = None            # previous RAW grayscale frame (never centered)
    prev_pts = None             # previous green-dot points in RAW coordinates
    frame_idx = 0
    smooth_cx = None            # temporally smoothed head centroid x
    prev_raw_cx = None          # previous raw neck centroid (sway reference)

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of stream

        frame_idx += 1
        if progress_callback is not None:
            progress_callback(frame_idx, max(total_frames, frame_idx))

        # --- Stage 1: head centroid + continuous centering ------------------
        frame_h, frame_w = frame.shape[:2]
        band_h = crop_height if crop_height is not None else cfg.HEAD_CENTROID_BAND
        otsu_limits = (fixed_upper, fixed_lower) if cfg.CROP_HEAD else None
        ref_cx = int(round(smooth_cx)) if smooth_cx is not None else (frame_w // 2)
        raw_centroid, head_mask, head_contour, _ = compute_head_region(
            frame,
            cfg,
            center_col=ref_cx,
            band_height=band_h,
            fixed_limits=otsu_limits,
        )
        raw_cx = raw_centroid[0] if raw_centroid is not None else None

        # Per-frame body translation (sway) of the neck axis, gated against
        # segmentation glitches. Subtracted from dot motion further below.
        body_dx = 0.0
        if (cfg.COMPENSATE_BODY_SWAY and raw_cx is not None
                and prev_raw_cx is not None):
            d_cx = raw_cx - prev_raw_cx
            if abs(d_cx) <= cfg.BODY_SWAY_MAX:
                body_dx = d_cx
        if raw_cx is not None:
            prev_raw_cx = raw_cx

        step_limit = max(float(cfg.CENTROID_MAX_STEP), frame_w * 0.008)
        smooth_cx = smooth_centroid_cx(raw_cx, smooth_cx, step_limit)
        if (
            smooth_cx is not None
            and head_contour is not None
            and raw_cx is not None
        ):
            hx, _, hw, _ = cv2.boundingRect(head_contour)
            if hw >= 6 and abs(raw_cx - smooth_cx) <= max(hw * 1.5, frame_w * 0.15):
                smooth_cx = min(max(smooth_cx, hx + 0.25 * hw), hx + 0.75 * hw)

        if smooth_cx is None:
            centroid = None
        else:
            cy = raw_centroid[1] if raw_centroid is not None else 0.0
            centroid = (smooth_cx, cy)
        centered, center_col = center_frame_on_centroid(frame, centroid, cfg)

        def _extract_fg_slice():
            src_x = int(round(smooth_cx)) if smooth_cx is not None else center_col
            src_x = min(max(src_x, 0), frame_w - 1)
            x0 = max(0, src_x - 1)
            x1 = min(frame_w, src_x + 2)
            if cfg.CROP_HEAD:
                y0 = min(max(fixed_upper, 0), frame_h)
                y1 = min(y0 + crop_height, frame_h)
                fg_slice = head_mask[y0:y1, x0:x1].max(axis=1, keepdims=True)
                if fg_slice.shape[0] < crop_height:
                    pad = np.zeros(
                        (crop_height - fg_slice.shape[0], 1), dtype=np.uint8
                    )
                    fg_slice = np.vstack([fg_slice, pad])
                if cfg.SLICE_WIDTH > 1:
                    fg_slice = np.repeat(fg_slice, cfg.SLICE_WIDTH, axis=1)
                return fg_slice
            fg_slice = head_mask[:, x0:x1].max(axis=1, keepdims=True)
            if cfg.SLICE_WIDTH > 1:
                fg_slice = np.repeat(fg_slice, cfg.SLICE_WIDTH, axis=1)
            return fg_slice

        def emit_column():
            """Append one (head-cropped, if enabled) column for this frame."""
            if cfg.CROP_HEAD:
                col = extract_head_column(
                    centered, center_col, fixed_upper, crop_height, cfg
                )
            else:
                col = extract_center_column(
                    centered, center_col, cfg.SLICE_WIDTH
                )
            fg_col = _extract_fg_slice()
            all_columns.append(col)
            all_fg_columns.append(fg_col)
            # Drop pure-background frames (e.g. subject stepped out of frame).
            if raw_centroid is not None or float(np.mean(fg_col > 0)) >= 0.06:
                columns.append(col)
                fg_columns.append(fg_col)

        if fixed_mode:
            # --- Stage 3 (alternative): emit unconditionally every N frames -
            # No dot tracking, no rotation accumulator: just sample the center
            # column on a fixed temporal cadence.
            if (frame_idx - 1) % cfg.FIXED_INTERVAL == 0:
                emit_column()

            if frame_idx % cfg.SHOW_PROGRESS_EVERY == 0:
                print(f"[info] frame {frame_idx}/{total_frames} | "
                      f"columns={len(columns)}")
            continue

        # IMPORTANT: rotation velocity is measured exclusively in the original
        # frames. Centering adds an artificial translation to every feature:
        # dx_centered = dx_raw + shift_current - shift_previous.
        # Therefore Otsu/centroid changes must never enter this measurement.
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face_flow = cfg.TRACKING_METHOD == "face_flow"

        def detect_points():
            if face_flow:
                return detect_face_features(
                    frame, cfg, fixed_limits=otsu_limits, gray=curr_gray
                )
            return detect_green_dots(frame, cfg)

        min_points = cfg.FACE_FLOW_MIN_POINTS if face_flow else cfg.MIN_DOTS

        # --- Stage 2: detect + track features -------------------------------
        needs_detection = prev_pts is None or len(prev_pts) < min_points
        if face_flow and frame_idx % cfg.FACE_FLOW_REDETECT_EVERY == 0:
            needs_detection = True
        if needs_detection:
            prev_pts = detect_points()

        delta_x = 0.0
        if prev_gray is not None and prev_pts is not None:
            try:
                good_prev, good_curr = track_dots(
                    prev_gray, curr_gray, prev_pts, cfg
                )
                if face_flow:
                    good_prev, good_curr = filter_tracks_on_face(
                        good_prev, good_curr, frame, cfg,
                        fixed_limits=otsu_limits,
                    )
                    delta_x = median_horizontal_displacement(
                        good_prev, good_curr
                    )
                else:
                    good_prev, good_curr = filter_tracks_on_green(
                        good_prev, good_curr, frame, cfg
                    )
                    delta_x = mean_horizontal_displacement(
                        good_prev, good_curr
                    )
                if delta_x != 0.0:
                    delta_x -= body_dx

                if good_curr is not None and len(good_curr) >= min_points:
                    prev_pts = good_curr.reshape(-1, 1, 2).astype(np.float32)
                else:
                    prev_pts = detect_points()
            except cv2.error as e:
                print(f"[warn] frame {frame_idx}: optical flow error ({e}); "
                      "re-detecting features.")
                prev_pts = detect_points()
                delta_x = 0.0

        # --- Stage 3: accumulate rotation + slice --------------------------
        # Accumulate the ABSOLUTE displacement. Using magnitude (not signed)
        # means the subject's spin is treated as monotonic forward motion, so
        # optical-flow sign jitter can never stall or reverse the accumulator.
        accumulated_rotation += abs(delta_x)

        # THE ACCUMULATOR LOOP: emit one column per PIXELS_PER_SLICE of motion.
        # If the chair stutters and a dot leaps, say, 11 px in a single frame
        # (with PIXELS_PER_SLICE=2), this loops 5 times -- dropping 5 slices on
        # that frame and rolling the leftover 1.0 px into the next frame. This
        # keeps physical rotation and pixel width locked 1:1 and fills the leaps.
        while accumulated_rotation >= cfg.PIXELS_PER_SLICE:
            emit_column()
            # Subtract one slice's worth but KEEP the remainder for next frame.
            accumulated_rotation -= cfg.PIXELS_PER_SLICE

        # Advance temporal state.
        prev_gray = curr_gray

        if frame_idx % cfg.SHOW_PROGRESS_EVERY == 0:
            print(f"[info] frame {frame_idx}/{total_frames} | "
                  f"dots={0 if prev_pts is None else len(prev_pts)} | "
                  f"dx={delta_x:+.2f} | columns={len(columns)}")

    cap.release()

    # --- Assemble + save ---------------------------------------------------
    if len(columns) < max(8, int(0.2 * len(all_columns))):
        columns = all_columns
        fg_columns = all_fg_columns

    if not columns:
        raise RuntimeError(
            "No slit-scan columns were produced. The subject may not have "
            "rotated, or the green dots were never detected. Try lowering "
            "PIXELS_PER_SLICE or widening the GREEN_LOWER/UPPER HSV range. "
            "If head-crop is on, the white neck-tape may never have been "
            "detected (no height lock) -- tune WHITE_V_MIN/WHITE_S_MAX or "
            "pass --no-crop-head."
        )

    panorama = np.hstack(columns)
    fg_panorama = np.hstack(fg_columns) if fg_columns else None
    print(f"[info] Raw panorama: {panorama.shape[1]} x {panorama.shape[0]} px "
          f"({len(columns)} columns).")

    if cfg.CROP_HEAD and cfg.AUTO_TRIM_TOP_WALL:
        panorama, trim_rows = trim_panorama_top_wall(
            panorama, cfg, fg_panorama=fg_panorama
        )
        if trim_rows:
            print(
                f"[info] Removed {trim_rows}px from panorama top; "
                "this is the minimum common head height."
            )
        else:
            print("[info] No wall detected above the common head top.")

    # --- Force a perfect 2:1 equirectangular aspect ratio ------------------
    # An equirectangular UV map must be exactly Width = 2 * Height so it wraps
    # a sphere with no seam overlap or polar gap. The slit-scan produces a
    # "skinny" image whose width depends on rotation speed, so we stretch it
    # horizontally to the mandatory 2:1 ratio. Horizontal upscaling uses a
    # high-quality interpolation kernel to keep skin texture crisp.
    final_image = enforce_equirectangular_ratio(panorama, cfg)

    write_image(cfg.OUTPUT_IMAGE, final_image)
    print(f"[done] Wrote '{cfg.OUTPUT_IMAGE}' "
          f"({final_image.shape[1]} x {final_image.shape[0]} px, "
          f"2:1 equirectangular).")
    return final_image


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args():
    cfg = Config()
    p = argparse.ArgumentParser(
        description="Build a cylindrical slit-scan panorama from a video."
    )
    p.add_argument("--input", default=None,
                   help="Input video path (.mov, .mp4, …). "
                        "Default: auto-detect input_video.mov/mp4/…")
    p.add_argument("--output", default=cfg.OUTPUT_IMAGE,
                   help="Output PNG path (default: final_slitscan.png)")
    p.add_argument("--pixels-per-slice", type=float, default=cfg.PIXELS_PER_SLICE,
                   help="Speed dial: pixels of rotation per emitted column. "
                        "Lower = denser/wider, higher = skinnier (default: 2.0)")
    p.add_argument("--frame-interval", type=int, default=cfg.FIXED_INTERVAL,
                   help="Fixed-interval mode: ignore green-dot tracking and "
                        "emit one column every N frames unconditionally. "
                        "0 = disabled / use dot tracking (default: 0)")
    p.add_argument("--crop-head", dest="crop_head", action="store_true",
                   default=cfg.CROP_HEAD,
                   help="Crop each column to the head->white-tape band, with "
                        "the head top aligned to the image top (default: on).")
    p.add_argument("--no-crop-head", dest="crop_head", action="store_false",
                   help="Disable head cropping; keep full-height columns.")
    p.add_argument("--select-lower-limit", action="store_true",
                   help="Before processing, show a reference frame and let "
                        "the user click a fixed lower/chin limit.")
    p.add_argument("--limit-time", type=float, default=cfg.SELECT_LIMIT_TIME,
                   help="Reference time in seconds for manual lower-limit "
                        "selection (default: 12.0).")
    p.add_argument("--head-height", type=int, default=None,
                   help="Fixed top-of-head to lower-limit height in pixels. "
                        "Skips automatic tape detection.")
    p.add_argument("--upper-padding", type=int,
                   default=cfg.UPPER_LIMIT_PADDING,
                   help="Pixels kept above the head top detected in the first "
                        "frame (default: 10).")
    p.add_argument("--no-auto-trim-top", dest="auto_trim_top",
                   action="store_false", default=cfg.AUTO_TRIM_TOP_WALL,
                   help="Keep the fixed upper padding even where it shows wall.")
    p.add_argument("--segmentation",
                   choices=("background", "otsu", "enhanced_otsu"),
                   default=cfg.SEGMENTATION_METHOD,
                   help="Head segmentation method (default: background).")
    p.add_argument("--background-distance", type=float,
                   default=cfg.BACKGROUND_DISTANCE_THRESHOLD,
                   help="Lab background-distance threshold. Lower = more "
                        "sensitive; higher = stricter (default: 20).")
    p.add_argument("--otsu-shadow-gamma", type=float,
                   default=cfg.OTSU_SHADOW_GAMMA,
                   help="Shadow crush for enhanced_otsu: gamma on L channel, "
                        ">1 darkens shadows (default: 2.2).")
    p.add_argument("--otsu-highlights", type=float,
                   default=cfg.OTSU_HIGHLIGHTS,
                   help="Highlight boost for enhanced_otsu, 0..100 "
                        "(default: 100).")
    p.add_argument("--otsu-contrast", type=float,
                   default=cfg.OTSU_CONTRAST_FACTOR,
                   help="Global contrast factor for enhanced_otsu "
                        "(default: 2.0, roughly +100).")
    args = p.parse_args()

    cfg.INPUT_VIDEO = resolve_input_video(args.input)
    cfg.OUTPUT_IMAGE = args.output
    cfg.PIXELS_PER_SLICE = args.pixels_per_slice
    cfg.FIXED_INTERVAL = args.frame_interval
    cfg.CROP_HEAD = args.crop_head
    cfg.SELECT_LOWER_LIMIT = args.select_lower_limit
    cfg.SELECT_LIMIT_TIME = args.limit_time
    cfg.MANUAL_HEAD_HEIGHT = args.head_height
    cfg.UPPER_LIMIT_PADDING = max(0, args.upper_padding)
    cfg.AUTO_TRIM_TOP_WALL = args.auto_trim_top
    cfg.SEGMENTATION_METHOD = args.segmentation
    cfg.BACKGROUND_DISTANCE_THRESHOLD = args.background_distance
    cfg.OTSU_SHADOW_GAMMA = args.otsu_shadow_gamma
    cfg.OTSU_HIGHLIGHTS = args.otsu_highlights
    cfg.OTSU_CONTRAST_FACTOR = args.otsu_contrast
    return cfg


def main():
    cfg = parse_args()
    try:
        run(cfg)
    except (FileNotFoundError, IOError, RuntimeError) as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
