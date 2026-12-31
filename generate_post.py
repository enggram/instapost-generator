#!/usr/bin/env python3
"""
Cricket Instagram Post Generator
Generates a 1080x1080 Instagram-ready collage from 2 or 3 cricket match photos.
"""

import argparse
import itertools
import math
import sys
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter, ImageEnhance

# ─── Constants ────────────────────────────────────────────────────────────────

CANVAS_SIZE   = 1080
HEADER_H      = 40
FOOTER_H      = 40
GAP           = 4
BG_COLOR      = (26, 26, 46)       # #1a1a2e  (R, G, B)
HEADER_LEFT   = (26, 35, 126)      # #1a237e
HEADER_RIGHT  = (13, 71, 161)      # #0d47a1
LABEL_ALPHA   = 165                # ~0.65 × 255
LOGO_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")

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


def crop_to_ratio(pil_img, target_ratio):
    """
    Crop pil_img (no resizing) to the given width/height ratio, positioning the
    crop around detected faces so heads are never cut off.
    """
    img_w, img_h = pil_img.size
    src_ratio    = img_w / img_h

    cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    faces  = detect_faces(cv_img)

    if abs(src_ratio - target_ratio) < 1e-6:
        return pil_img

    if src_ratio > target_ratio:
        # Photo is wider than needed -> crop sides, centred on the faces
        new_w = int(round(img_h * target_ratio))
        new_h = img_h
        if faces:
            x0 = min(f[0] for f in faces)
            x1 = max(f[0] + f[2] for f in faces)
            face_cx = (x0 + x1) // 2
            left = max(0, min(face_cx - new_w // 2, img_w - new_w))
        else:
            left = (img_w - new_w) // 2
        top = 0
    else:
        # Photo is taller than needed -> crop top/bottom, keeping headroom
        new_w = img_w
        new_h = int(round(img_w / target_ratio))
        if faces:
            face_top = min(f[1] for f in faces)
            face_cy  = int(np.mean([f[1] + f[3] / 2 for f in faces]))
            head_room    = int(new_h * 0.08)
            top_centered = face_cy - int(new_h * 0.35)
            top_headroom = face_top - head_room
            top = max(0, min(min(top_centered, top_headroom), img_h - new_h))
        else:
            top = 0 if img_h > img_w else (img_h - new_h) // 2
        left = 0

    return pil_img.crop((left, top, left + new_w, top + new_h))


# How much of a photo we are willing to cut away. Beyond this, the photo is
# shown whole-ish on a blurred copy of itself instead of being cropped harder.
MAX_SIDE_CROP = 0.08    # up to 8% of the width (sides cut people/hands, so keep tiny)
MAX_VERT_CROP = 0.35    # up to 35% of the height (legs/ground, much less harmful)


def plan_panel(img_ratio, w, h):
    """
    Decide how to place a photo of ratio img_ratio in a w x h panel.
    Returns (region_ratio, width_kept, height_kept, coverage) where coverage is
    the fraction of the panel filled by the sharp photo.
    """
    pr = w / h
    if img_ratio > pr:                       # photo wider than panel
        rr = max(pr, img_ratio * (1 - MAX_SIDE_CROP))
        wk, hk = rr / img_ratio, 1.0
    else:                                    # photo taller than panel
        rr = min(pr, img_ratio / (1 - MAX_VERT_CROP))
        wk, hk = 1.0, img_ratio / rr
    coverage = min(pr / rr, rr / pr)
    return rr, wk, hk, coverage


def _blurred_backdrop(img, w, h):
    """Fill a w x h area with a dimmed, blurred, cover-cropped copy of the photo."""
    bg = crop_to_ratio(img, w / h).resize((w, h), Image.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 40))
    return ImageEnhance.Brightness(bg).enhance(0.55)


def fit_photo_to_panel(img, w, h):
    """
    Return a w x h image: the photo, cropped only a little (faces kept), scaled
    to fit, and centred on a blurred backdrop if it does not fill the panel.
    """
    rr, _, _, _ = plan_panel(img.width / img.height, w, h)
    region = crop_to_ratio(img, rr)
    scale = min(w / region.width, h / region.height)
    sw, sh = max(1, round(region.width * scale)), max(1, round(region.height * scale))
    sharp = region.resize((sw, sh), Image.LANCZOS)
    if sw >= w - 1 and sh >= h - 1:
        return sharp.resize((w, h), Image.LANCZOS)
    panel = _blurred_backdrop(img, w, h)
    panel.paste(sharp, ((w - sw) // 2, (h - sh) // 2))
    return panel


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

    # Footer (bar only; text is optional)
    fy = canvas.height - FOOTER_H
    draw_gradient_bar(draw, 0, fy, cw, canvas.height, HEADER_LEFT, HEADER_RIGHT)
    if academy_text:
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

def _candidate_layouts(n, W, H):
    """Return a list of layouts; each layout is a list of n (x, y, w, h) rects."""
    g = GAP
    hw, hh = (W - g) // 2, (H - g) // 2
    rw, rh = W - hw - g, H - hh - g          # remainder after a half split
    if n == 2:
        return [
            [(0, 0, hw, H), (hw + g, 0, rw, H)],          # side by side
            [(0, 0, W, hh), (0, hh + g, W, rh)],          # stacked
        ]
    tw = (W - 2 * g) // 3
    th = (H - 2 * g) // 3
    return [
        # one wide on top, two below
        [(0, 0, W, hh), (0, hh + g, hw, rh), (hw + g, hh + g, rw, rh)],
        # one wide on bottom, two above
        [(0, hh + g, W, rh), (0, 0, hw, hh), (hw + g, 0, rw, hh)],
        # one tall on left, two stacked on right
        [(0, 0, hw, H), (hw + g, 0, rw, hh), (hw + g, hh + g, rw, rh)],
        # one tall on right, two stacked on left
        [(hw + g, 0, rw, H), (0, 0, hw, hh), (0, hh + g, hw, rh)],
        # three columns
        [(0, 0, tw, H), (tw + g, 0, tw, H), (2 * (tw + g), 0, W - 2 * (tw + g), H)],
        # three rows
        [(0, 0, W, th), (0, th + g, W, th), (0, 2 * (th + g), W, H - 2 * (th + g))],
    ]


def _panel_score(img, w, h):
    """Higher is better: sharp coverage of the panel, penalising lost width/height."""
    _, wk, hk, coverage = plan_panel(img.width / img.height, w, h)
    return coverage * (wk ** 3) * hk


def choose_layout(photos, W, H):
    """Pick the layout and photo-to-panel assignment that shows the photos best."""
    best_score, best = -1.0, None
    for rects in _candidate_layouts(len(photos), W, H):
        for perm in itertools.permutations(range(len(photos))):
            score = sum(_panel_score(photos[i], r[2], r[3])
                        for i, r in zip(perm, rects))
            if score > best_score + 1e-9:      # strict: ties keep upload order
                best_score, best = score, (rects, perm)
    return best


def build_layout(photos, photo_area_h):
    """Arrange 2 or 3 photos on a CANVAS_SIZE x photo_area_h canvas based on their shapes."""
    rects, perm = choose_layout(photos, CANVAS_SIZE, photo_area_h)
    canvas = Image.new("RGB", (CANVAS_SIZE, photo_area_h), BG_COLOR)
    for i, (x, y, w, h) in zip(perm, rects):
        canvas.paste(fit_photo_to_panel(photos[i], w, h), (x, y))
    return canvas


# ─── Main generation function ─────────────────────────────────────────────────

# ─── Auto brightness / contrast ───────────────────────────────────────────────

def auto_enhance(img):
    """
    Fix dull photos without touching good ones.
      * Contrast: stretch the tonal range if the photo does not use it fully
        (ignores the darkest/brightest 1% so specks do not block the stretch).
      * Brightness: lift dark photos, tame very bright ones. Photos with a normal
        average brightness are left alone.
    Uses one lookup table for all channels, so colours do not shift.
    """
    hist  = img.convert("L").histogram()
    total = sum(hist)

    lo, hi, cum = 0, 255, 0
    found_lo = False
    for v, c in enumerate(hist):
        cum += c
        if not found_lo and cum >= total * 0.01:
            lo, found_lo = v, True
        if cum >= total * 0.99:
            hi = v
            break

    lo_use = lo * 0.8                         # stay a little gentle
    hi_use = hi + (255 - hi) * 0.3
    scale  = min(255.0 / max(hi_use - lo_use, 1.0), 1.4)   # cap the gain

    def levels(v):
        return min(255.0, max(0.0, (v - lo_use) * scale))

    orig_mean = sum(v * c for v, c in enumerate(hist)) / total

    # Brightness target: lift dull photos, ease very bright ones, and for normal
    # photos keep the brightness they already have (only the contrast improves).
    if orig_mean < 105:
        target = 118.0
    elif orig_mean > 175:
        target = 150.0
    else:
        target = orig_mean

    def out_mean(gamma):
        return sum(255.0 * (levels(v) / 255.0) ** gamma * c
                   for v, c in enumerate(hist)) / total

    # Find the gamma that gives the target mean (bisection; higher gamma = darker).
    g_lo, g_hi = 0.55, 1.4                    # g_lo = brightest, g_hi = darkest
    if out_mean(g_hi) > target:               # even the darkest setting is too bright
        gamma = g_hi
    elif out_mean(g_lo) < target:             # even the brightest setting is too dark
        gamma = g_lo
    else:
        for _ in range(18):
            mid = (g_lo + g_hi) / 2
            if out_mean(mid) > target:
                g_lo = mid
            else:
                g_hi = mid
        gamma = (g_lo + g_hi) / 2

    lut = [int(round(255.0 * (levels(v) / 255.0) ** gamma)) for v in range(256)]
    if lut == list(range(256)):
        return img
    return img.point(lut * 3)


# ─── Logo placement ───────────────────────────────────────────────────────────

def _find_people_boxes(canvas):
    """Rough 'person' boxes (face + body + reach of arms) in canvas coordinates."""
    cv_img = cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    faces = _get_cascade().detectMultiScale(gray, scaleFactor=1.1,
                                            minNeighbors=4, minSize=(36, 36))
    if len(faces) == 0:
        return []
    faces = faces.tolist()
    biggest = max(f[2] * f[3] for f in faces)
    boxes = []
    for x, y, w, h in faces:
        if w * h < biggest * 0.30:             # ignore tiny false positives
            continue
        boxes.append((x - 1.7 * w, y - 0.5 * h,       # wide: arms and hands
                      x + w + 1.7 * w, y + h + 6.0 * h))
    return boxes


def _round_logo(logo, d):
    """Logo as a round badge with a thin white ring and a soft shadow."""
    pad = 8
    badge = Image.new("RGBA", (d + 2 * pad, d + 2 * pad), (0, 0, 0, 0))
    shadow = Image.new("RGBA", badge.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse([pad + 2, pad + 3, pad + d + 2, pad + d + 3],
                                   fill=(0, 0, 0, 110))
    badge = Image.alpha_composite(badge, shadow.filter(ImageFilter.GaussianBlur(3)))

    face = logo.convert("RGBA").resize((d, d), Image.LANCZOS)
    mask = Image.new("L", (d * 4, d * 4), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, d * 4 - 1, d * 4 - 1], fill=255)
    mask = mask.resize((d, d), Image.LANCZOS)
    bg = Image.new("RGBA", (d, d), (255, 255, 255, 255))
    bg.alpha_composite(face)
    badge.paste(bg, (pad, pad), mask)
    ImageDraw.Draw(badge).ellipse([pad, pad, pad + d - 1, pad + d - 1],
                                  outline=(255, 255, 255, 255), width=2)
    return badge, pad


def place_logo(canvas, logo, header_h=HEADER_H):
    """
    Put the logo in a corner of the photo area (canvas is the photo area only).
    Picks the largest size, in any corner, that stays clear of every person.
    Returns (badge_image, x, y, in_header) – in_header means no corner was free.
    """
    W, H = canvas.size
    people = _find_people_boxes(canvas)
    margin, gap = 10, 8

    def clear(x0, y0, x1, y1):
        for bx0, by0, bx1, by1 in people:
            if x0 - gap < bx1 and x1 + gap > bx0 and y0 - gap < by1 and y1 + gap > by0:
                return False
        return True

    d = int(W * 0.15)
    while d >= 64:
        corners = [                      # preference order
            (W - margin - d, margin),                    # top right
            (margin, margin),                            # top left
            (W - margin - d, H - margin - d),            # bottom right
            (margin, H - margin - d),                    # bottom left
        ]
        for x, y in corners:
            if clear(x, y, x + d, y + d):
                badge, pad = _round_logo(logo, d)
                return badge, x - pad, y - pad, False
        d = int(d * 0.88)

    # No corner is free of people: use the header bar, which never covers a photo.
    d = header_h - 8
    badge, pad = _round_logo(logo, d)
    return badge, 8 - pad, 4 - pad, True


MAX_SIDE = 1600   # photos are shrunk to this on load: keeps memory low, quality is plenty for 1080px


def load_photo(path, max_side=MAX_SIDE, enhance=True):
    """Open a photo memory-safely: fast JPEG downscale, honour phone rotation, cap size."""
    img = Image.open(path)
    img.draft("RGB", (max_side, max_side))        # JPEG decodes at reduced size
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    return auto_enhance(img) if enhance else img


def generate_post(photo_paths, output_path,
                  title="CRICKET MATCH HIGHLIGHTS",
                  academy="",
                  logo_path=LOGO_PATH, enhance=True):
    """
    photo_paths : list of file paths (2 or 3), laid out in the order given
    output_path : where to save the final JPEG
    title       : text shown in the header bar (e.g. the tournament name)
    logo_path   : logo image placed in a free corner (skipped if the file is missing)
    enhance     : automatically fix dull / dark photos (brightness and contrast)
    """
    if len(photo_paths) not in (2, 3):
        raise ValueError("Provide 2 or 3 photos.")

    photos = [load_photo(path, enhance=enhance) for path in photo_paths]

    photo_area_h = CANVAS_SIZE - HEADER_H - FOOTER_H

    photo_canvas = build_layout(photos, photo_area_h)

    # Assemble full 1080×1080 canvas
    final = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), BG_COLOR)
    final.paste(photo_canvas, (0, HEADER_H))

    final = draw_header_footer(final, title, academy)

    if logo_path and os.path.exists(logo_path):
        logo = Image.open(logo_path)
        badge, bx, by, in_header = place_logo(photo_canvas, logo)
        y = by if in_header else by + HEADER_H
        final.paste(badge, (bx, y), badge)     # badge's own alpha is the mask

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
    parser.add_argument("--output",   default="instagram_post.jpg",
                        help="Output JPEG filename")
    parser.add_argument("--title",    default="CRICKET MATCH HIGHLIGHTS",
                        help="Header text (e.g. tournament name)")
    parser.add_argument("--academy",  default="",
                        help="Optional footer text (empty by default)")
    parser.add_argument("--logo",     default=LOGO_PATH,
                        help="Logo image to place in a free corner")
    parser.add_argument("--no-enhance", action="store_true",
                        help="Turn off automatic brightness/contrast correction")
    args = parser.parse_args()

    if len(args.photos) not in (2, 3):
        parser.error("Provide exactly 2 or 3 photos.")

    generate_post(args.photos, args.output, args.title, args.academy,
                  logo_path=args.logo, enhance=not args.no_enhance)


if __name__ == "__main__":
    main()
