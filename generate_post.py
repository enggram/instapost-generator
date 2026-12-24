#!/usr/bin/env python3
"""
Cricket Instagram Post Generator
Generates a 1080x1080 Instagram-ready collage from 2 or 3 cricket match photos.
"""

import argparse
import sys
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ─── Constants ────────────────────────────────────────────────────────────────

CANVAS_SIZE   = 1080
HEADER_H      = 40
FOOTER_H      = 40
GAP           = 4
BG_COLOR      = (26, 26, 46)       # #1a1a2e  (R, G, B)
HEADER_LEFT   = (26, 35, 126)      # #1a237e
HEADER_RIGHT  = (13, 71, 161)      # #0d47a1
LABEL_ALPHA   = 165                # ~0.65 × 255
LABEL_H       = 36

ROLE_LABELS = {
    "batsman": "BATSMAN",
    "bowler":  "BOWLER",
    "mom":     "MAN OF THE MATCH",
}

# ─── Face-aware cropping ──────────────────────────────────────────────────────

_cascade = None

def _get_cascade():
    global _cascade
    if _cascade is None:
        path = os.path.join(cv2.data.haarcascades,
                            "haarcascade_frontalface_default.xml")
        _cascade = cv2.CascadeClassifier(path)
    return _cascade


def detect_faces(cv_img):
    """Return list of (x, y, w, h) face rectangles, largest first.

    Filtering strategy (all three must pass):
      1. Face centre must be between 15% and 72% from the top — eliminates
         sky/banner false-positives near the very top and ground/logo hits
         near the bottom.
      2. Face must be at least 7% of the image height in size — eliminates
         tiny false-positives from text logos and crowd.
      3. Face must be at least 40% the size of the largest detected face —
         eliminates small outliers when two clear large faces are present.

    If the strict filter leaves nothing, fall back to the looser top-55% rule,
    and if that also leaves nothing, return all faces unfiltered.
    """
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    cascade = _get_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,   # slightly stricter than before
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return []

    faces = sorted(faces.tolist(), key=lambda f: f[2] * f[3], reverse=True)
    img_h = cv_img.shape[0]
    largest_area = faces[0][2] * faces[0][3]
    min_face_px  = img_h * 0.07          # 7% of image height

    def strict_ok(f):
        cx = f[1] + f[3] / 2
        return (img_h * 0.10 <= cx <= img_h * 0.65          # centre in middle band
                and f[3] >= min_face_px                       # large enough
                and f[2] * f[3] >= largest_area * 0.40)       # not tiny outlier

    strict = [f for f in faces if strict_ok(f)]
    if strict:
        return strict

    # Fallback 1 — just top-55% centre filter
    upper = [f for f in faces if (f[1] + f[3] / 2) < img_h * 0.55]
    if upper:
        return upper

    # Fallback 2 — return everything
    return faces


def smart_crop_to_ratio(pil_img, target_w, target_h):
    """
    Crop pil_img to match target_w:target_h aspect ratio using face detection,
    then resize to (target_w, target_h). Never stretches.
    """
    img_w, img_h = pil_img.size
    target_ratio = target_w / target_h
    src_ratio    = img_w / img_h

    # --- Face detection on the original image (via OpenCV) ---
    cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    faces  = detect_faces(cv_img)

    # Decide crop box
    if src_ratio > target_ratio:
        # Image is wider than needed → crop sides
        new_w = int(img_h * target_ratio)
        new_h = img_h
        if faces:
            # Centre crop around face cluster
            face_cx = int(np.mean([f[0] + f[2] / 2 for f in faces]))
            left = max(0, min(face_cx - new_w // 2, img_w - new_w))
        else:
            left = (img_w - new_w) // 2
        top = 0
    else:
        # Image is taller than needed → crop vertically
        new_w = img_w
        new_h = int(img_w / target_ratio)
        if faces:
            # Find the topmost pixel of any face and the vertical center of all faces
            face_top = min(f[1] for f in faces)
            face_cy  = int(np.mean([f[1] + f[3] / 2 for f in faces]))

            # We want faces centred at ~35% down from the crop top,
            # but we must never clip above the topmost face.
            # Minimum top: leave at least 8% of new_h as headroom above faces.
            head_room   = int(new_h * 0.08)
            top_centered = face_cy - int(new_h * 0.35)
            top_headroom = face_top - head_room   # guarantees forehead is visible
            # Use whichever starting point keeps faces higher in frame, clamped to image bounds
            top = max(0, min(min(top_centered, top_headroom), img_h - new_h))
        else:
            # Portrait heuristic: keep upper portion (faces are almost always near top)
            if img_h > img_w:
                top = 0
            else:
                top = (img_h - new_h) // 2
        left = 0

    cropped = pil_img.crop((left, top, left + new_w, top + new_h))
    return cropped.resize((target_w, target_h), Image.LANCZOS)


# ─── Drawing helpers ──────────────────────────────────────────────────────────

def _load_font(size):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_gradient_bar(draw, x0, y0, x1, y1, left_color, right_color):
    """Draw a horizontal left→right gradient rectangle."""
    w = x1 - x0
    for i in range(w):
        t  = i / max(w - 1, 1)
        r  = int(left_color[0] + t * (right_color[0] - left_color[0]))
        g  = int(left_color[1] + t * (right_color[1] - left_color[1]))
        b  = int(left_color[2] + t * (right_color[2] - left_color[2]))
        draw.line([(x0 + i, y0), (x0 + i, y1)], fill=(r, g, b))


def draw_label(canvas, text, x, y, w, h):
    """Draw a semi-transparent label bar with centred white text."""
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw   = ImageDraw.Draw(overlay)
    odraw.rectangle([x, y, x + w, y + h], fill=(0, 0, 0, LABEL_ALPHA))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    font = _load_font(14)
    # Measure text
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw   = bbox[2] - bbox[0]
        th   = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(text, font=font)
    tx = x + (w - tw) // 2
    ty = y + (h - th) // 2
    draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
    return canvas


def draw_header_footer(canvas, title_text, academy_text):
    """Add header and footer gradient bars with centred white text."""
    draw  = ImageDraw.Draw(canvas)
    font  = _load_font(16)
    cw    = canvas.width

    # Header
    draw_gradient_bar(draw, 0, 0, cw, HEADER_H, HEADER_LEFT, HEADER_RIGHT)
    try:
        bbox = draw.textbbox((0, 0), title_text, font=font)
        tw   = bbox[2] - bbox[0]
        th   = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(title_text, font=font)
    draw.text(((cw - tw) // 2, (HEADER_H - th) // 2),
              title_text, fill=(255, 255, 255), font=font)

    # Footer
    fy = canvas.height - FOOTER_H
    draw_gradient_bar(draw, 0, fy, cw, canvas.height, HEADER_LEFT, HEADER_RIGHT)
    try:
        bbox = draw.textbbox((0, 0), academy_text, font=font)
        tw   = bbox[2] - bbox[0]
        th   = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(academy_text, font=font)
    draw.text(((cw - tw) // 2, fy + (FOOTER_H - th) // 2),
              academy_text, fill=(255, 255, 255), font=font)

    return canvas


# ─── Layout builders ──────────────────────────────────────────────────────────

def build_3photo_layout(photos_roles, photo_area_h):
    """
    photos_roles: list of (pil_img, role_str) — must have exactly 3 items.
    Returns a PIL Image of size CANVAS_SIZE × photo_area_h.
    Layout:
      Top row  : MOM photo — full width, top_h tall
      Bottom   : BATSMAN left, BOWLER right — each half width, bot_h tall
    """
    cs = CANVAS_SIZE

    # Sort: mom on top, batsman left, bowler right
    slot_map = {r: img for img, r in photos_roles}
    top_img  = slot_map.get("mom")
    left_img = slot_map.get("batsman")
    rght_img = slot_map.get("bowler")

    # Fallback if roles not cleanly separated
    ordered = [img for img, _ in photos_roles]
    if top_img  is None: top_img  = ordered[0]
    if left_img is None: left_img = ordered[1] if len(ordered) > 1 else ordered[0]
    if rght_img is None: rght_img = ordered[2] if len(ordered) > 2 else ordered[0]

    top_h = (photo_area_h - GAP) // 2
    bot_h = photo_area_h - top_h - GAP
    half  = (cs - GAP) // 2

    top_panel  = smart_crop_to_ratio(top_img,  cs,   top_h)
    left_panel = smart_crop_to_ratio(left_img, half, bot_h)
    rght_panel = smart_crop_to_ratio(rght_img, half, bot_h)

    canvas = Image.new("RGB", (cs, photo_area_h), BG_COLOR)
    canvas.paste(top_panel,  (0, 0))
    canvas.paste(left_panel, (0, top_h + GAP))
    canvas.paste(rght_panel, (half + GAP, top_h + GAP))

    # Labels
    top_role  = next((r for _, r in photos_roles if _ is top_img),  "mom")
    left_role = next((r for _, r in photos_roles if _ is left_img), "batsman")
    rght_role = next((r for _, r in photos_roles if _ is rght_img), "bowler")

    canvas = draw_label(canvas, ROLE_LABELS.get(top_role,  top_role.upper()),
                        0, top_h - LABEL_H, cs, LABEL_H)
    canvas = draw_label(canvas, ROLE_LABELS.get(left_role, left_role.upper()),
                        0, photo_area_h - LABEL_H, half, LABEL_H)
    canvas = draw_label(canvas, ROLE_LABELS.get(rght_role, rght_role.upper()),
                        half + GAP, photo_area_h - LABEL_H, half, LABEL_H)
    return canvas


def build_2photo_layout(photos_roles, photo_area_h):
    """
    photos_roles: list of (pil_img, role_str) — 2 items.
    Layout: left panel | right panel, equal widths, full height.
    """
    cs   = CANVAS_SIZE
    half = (cs - GAP) // 2

    left_img,  left_role  = photos_roles[0]
    right_img, right_role = photos_roles[1]

    left_panel  = smart_crop_to_ratio(left_img,  half, photo_area_h)
    right_panel = smart_crop_to_ratio(right_img, half, photo_area_h)

    canvas = Image.new("RGB", (cs, photo_area_h), BG_COLOR)
    canvas.paste(left_panel,  (0, 0))
    canvas.paste(right_panel, (half + GAP, 0))

    canvas = draw_label(canvas, ROLE_LABELS.get(left_role,  left_role.upper()),
                        0, photo_area_h - LABEL_H, half, LABEL_H)
    canvas = draw_label(canvas, ROLE_LABELS.get(right_role, right_role.upper()),
                        half + GAP, photo_area_h - LABEL_H, half, LABEL_H)
    return canvas


# ─── Main generation function ─────────────────────────────────────────────────

def generate_post(photo_paths, roles, output_path,
                  title="CRICKET MATCH HIGHLIGHTS",
                  academy="WHITE JERSEY CRICKET ACADEMY"):
    """
    photo_paths : list of file paths (2 or 3)
    roles       : list of role strings matching photo_paths ('batsman','bowler','mom')
    output_path : where to save the final JPEG
    """
    if len(photo_paths) != len(roles):
        raise ValueError("Number of photos and roles must match.")
    if len(photo_paths) not in (2, 3):
        raise ValueError("Provide 2 or 3 photos.")
    normalised_roles = [r.lower() for r in roles]
    if len(set(normalised_roles)) != len(normalised_roles):
        raise ValueError(f"Duplicate roles are not allowed: {normalised_roles}")

    photos_roles = []
    for path, role in zip(photo_paths, normalised_roles):
        img = Image.open(path).convert("RGB")
        photos_roles.append((img, role))

    photo_area_h = CANVAS_SIZE - HEADER_H - FOOTER_H

    if len(photos_roles) == 3:
        photo_canvas = build_3photo_layout(photos_roles, photo_area_h)
    else:
        photo_canvas = build_2photo_layout(photos_roles, photo_area_h)

    # Assemble full 1080×1080 canvas
    final = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), BG_COLOR)
    final.paste(photo_canvas, (0, HEADER_H))

    final = draw_header_footer(final, title, academy)
    final.save(output_path, "JPEG", quality=92)
    print(f"Saved → {output_path}  ({final.size[0]}×{final.size[1]})")
    return output_path


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate a 1080×1080 Instagram cricket post collage."
    )
    parser.add_argument("--photos",   nargs="+", required=True,
                        help="2 or 3 photo file paths")
    parser.add_argument("--roles",    nargs="+", required=True,
                        choices=["batsman", "bowler", "mom"],
                        help="Role for each photo (batsman / bowler / mom)")
    parser.add_argument("--output",   default="instagram_post.jpg",
                        help="Output JPEG filename")
    parser.add_argument("--title",    default="CRICKET MATCH HIGHLIGHTS",
                        help="Header text")
    parser.add_argument("--academy",  default="WHITE JERSEY CRICKET ACADEMY",
                        help="Footer academy name")
    args = parser.parse_args()

    if len(args.photos) != len(args.roles):
        parser.error("--photos and --roles must have the same number of items.")
    if len(args.photos) not in (2, 3):
        parser.error("Provide exactly 2 or 3 photos.")

    generate_post(args.photos, args.roles, args.output, args.title, args.academy)


if __name__ == "__main__":
    main()
