#!/usr/bin/env python3
"""
Cricket Instagram Post Generator
Generates a 1080x1080 Instagram-ready collage from 2 to 5 cricket match photos.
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
MIN_PHOTOS    = 2
MAX_PHOTOS    = 5
HEADER_H      = 40
FOOTER_H      = 0                  # no footer bar; photos run to the bottom edge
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


DETECT_SIDE = 640   # faces are searched on a copy this big (long side): much faster than full size


def _detect_raw(pil_img, min_size, neighbors):
    """Run the face detector on a small grayscale copy; return (x, y, w, h) in the ORIGINAL size."""
    w, h = pil_img.size
    scale = min(1.0, DETECT_SIDE / max(w, h))
    small = pil_img if scale == 1.0 else pil_img.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR, reducing_gap=2.0)
    gray = np.asarray(small.convert("L"))
    ms = max(20, int(round(min_size * scale)))
    found = _get_cascade().detectMultiScale(gray, scaleFactor=1.1,
                                            minNeighbors=neighbors, minSize=(ms, ms))
    return [[int(round(v / scale)) for v in f] for f in found.tolist()] if len(found) else []


def raw_faces_of(pil_img):
    """Every face the detector finds in a photo (largest first). Detected once, then remembered."""
    cached = pil_img.info.get("_raw_faces")
    if cached is None:
        cached = sorted(_detect_raw(pil_img, min_size=40, neighbors=5),
                        key=lambda f: f[2] * f[3], reverse=True)
        pil_img.info["_raw_faces"] = cached
    return cached


def detect_faces(pil_img):
    """Faces to keep in frame when cropping, largest first.

    Filtering strategy (all three must pass):
      1. Face centre must be between 10% and 65% from the top - eliminates
         sky/banner false-positives near the very top and ground/logo hits
         near the bottom.
      2. Face must be at least 7% of the image height in size - eliminates
         tiny false-positives from text logos and crowd.
      3. Face must be at least 40% the size of the largest detected face -
         eliminates small outliers when two clear large faces are present.

    If the strict filter leaves nothing, fall back to the looser top-55% rule,
    and if that also leaves nothing, return all faces unfiltered.
    """
    faces = raw_faces_of(pil_img)
    if not faces:
        return []

    img_h = pil_img.height
    largest_area = faces[0][2] * faces[0][3]
    min_face_px  = img_h * 0.07

    def strict_ok(f):
        cx = f[1] + f[3] / 2
        return (img_h * 0.10 <= cx <= img_h * 0.65
                and f[3] >= min_face_px
                and f[2] * f[3] >= largest_area * 0.40)

    strict = [f for f in faces if strict_ok(f)]
    if strict:
        return strict

    upper = [f for f in faces if (f[1] + f[3] / 2) < img_h * 0.55]
    if upper:
        return upper

    return faces


faces_of = detect_faces


def crop_box_for_ratio(pil_img, target_ratio):
    """
    The (left, top, width, height) box to cut from pil_img so it has the given
    width/height ratio, placed around the detected faces so heads are never cut off.
    """
    img_w, img_h = pil_img.size
    src_ratio    = img_w / img_h

    if abs(src_ratio - target_ratio) < 1e-6:
        return 0, 0, img_w, img_h
    faces = faces_of(pil_img)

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
    return left, top, new_w, new_h


def crop_to_ratio(pil_img, target_ratio):
    """Crop pil_img (no resizing) to the given width/height ratio, keeping faces in frame."""
    left, top, w, h = crop_box_for_ratio(pil_img, target_ratio)
    if (w, h) == pil_img.size:
        return pil_img
    return pil_img.crop((left, top, left + w, top + h))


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
    sw, sh = max(8, w // 4), max(8, h // 4)            # blur a small copy: cheaper, same look
    bg = crop_to_ratio(img, w / h).resize((sw, sh), Image.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=max(sw, sh) / 40))
    bg = ImageEnhance.Brightness(bg).enhance(0.55)
    return bg.resize((w, h), Image.BILINEAR)


def fit_photo_to_panel(img, w, h):
    """
    Return (panel, place). panel is a w x h image: the photo, cropped only a little
    (faces kept), scaled to fit, and centred on a blurred backdrop if it does not
    fill the panel. place = (left, top, scale, ox, oy) says where photo pixel
    (left + u, top + v) ended up in the panel: (ox + u*scale, oy + v*scale).
    """
    rr, _, _, _ = plan_panel(img.width / img.height, w, h)
    left, top, rw, rh = crop_box_for_ratio(img, rr)
    region = img if (rw, rh) == img.size else img.crop((left, top, left + rw, top + rh))
    scale = min(w / region.width, h / region.height)
    sw, sh = max(1, round(region.width * scale)), max(1, round(region.height * scale))
    sharp = region.resize((sw, sh), Image.BICUBIC, reducing_gap=2.0)
    if sw >= w - 1 and sh >= h - 1:
        scale = max(w / region.width, h / region.height)
        return sharp.resize((w, h), Image.BICUBIC), (left, top, scale, 0, 0)
    panel = _blurred_backdrop(img, w, h)
    ox, oy = (w - sw) // 2, (h - sh) // 2
    panel.paste(sharp, (ox, oy))
    return panel, (left, top, scale, ox, oy)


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


def draw_header(canvas, title_text):
    """Add the header gradient bar with centred white text."""
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)
    cw   = canvas.width

    draw_gradient_bar(draw, 0, 0, cw, HEADER_H, HEADER_LEFT, HEADER_RIGHT)
    try:
        bbox = draw.textbbox((0, 0), title_text, font=font)
        tw   = bbox[2] - bbox[0]
        th   = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(title_text, font=font)
    draw.text(((cw - tw) // 2, (HEADER_H - th) // 2),
              title_text, fill=(255, 255, 255), font=font)
    return canvas


# ─── Layout builders ──────────────────────────────────────────────────────────

def _justified(ratios, groups, W, H, gap):
    """
    Lay photos out in rows. Each row's photos share its height and get widths in
    proportion to their aspect ratios; row heights share the total height H.
    groups: list of rows, each a list of photo indices.  Returns {index: (x, y, w, h)}.
    """
    nat = [(W - gap * (len(g) - 1)) / sum(ratios[i] for i in g) for g in groups]
    avail_h = H - gap * (len(groups) - 1)
    scale = avail_h / sum(nat)

    heights, acc, prev = [], 0.0, 0
    for k, nh in enumerate(nat):
        acc += nh * scale
        edge = avail_h if k == len(nat) - 1 else round(acc)
        heights.append(max(1, edge - prev))
        prev = edge

    rects, y = {}, 0
    for g, h in zip(groups, heights):
        avail_w = W - gap * (len(g) - 1)
        total_r = sum(ratios[i] for i in g)
        x, accw, prevw = 0, 0.0, 0
        for j, i in enumerate(g):
            accw += avail_w * ratios[i] / total_r
            edge = avail_w if j == len(g) - 1 else round(accw)
            w = max(1, edge - prevw)
            prevw = edge
            rects[i] = (x, y, w, h)
            x += w + gap
        y += h + gap
    return rects


def _justified_columns(ratios, groups, W, H, gap):
    """Same idea turned on its side: each group is a column of stacked photos."""
    t = _justified([1.0 / r for r in ratios], groups, H, W, gap)
    return {i: (y, x, h, w) for i, (x, y, w, h) in t.items()}


MAX_GROUPS = 3   # at most 3 rows (or 3 columns): keeps every panel a decent size


def _candidate_layouts(ratios, W, H):
    """Yield layouts as {photo index: (x, y, w, h)}: every way to split the photos into rows or columns."""
    n = len(ratios)
    for k in range(1, min(MAX_GROUPS, n) + 1):
        for assign in itertools.product(range(k), repeat=n):
            if len(set(assign)) < k:
                continue
            groups = [[i for i in range(n) if assign[i] == b] for b in range(k)]
            yield _justified(ratios, groups, W, H, GAP)
            yield _justified_columns(ratios, groups, W, H, GAP)


GROUP_WEIGHT = 2.0   # a landscape / many-face team photo deserves about twice a portrait's space


def _importance(img):
    """Relative share of the post a photo should get: team photos get more room."""
    wide = img.width / img.height >= 1.2
    return GROUP_WEIGHT if wide or len(detect_faces(img)) >= 4 else 1.0


def _layout_score(ratios, weights, rects, W, H):
    """Higher is better: well-filled panels, little cropped away, sizes in proportion to importance."""
    total_w = sum(weights)
    quality, deficit = 0.0, 0.0
    for i, (x, y, w, h) in rects.items():
        share = (w * h) / (W * H)
        _, wk, hk, coverage = plan_panel(ratios[i], w, h)
        size_ok = min(1.0, min(w, h) / 240.0)            # discourage tiny slivers
        quality += share * coverage * (wk ** 3) * hk * size_ok
        # a big panel is fine; a panel much smaller than its importance deserves is not
        deficit += max(0.0, 0.6 * weights[i] / total_w - share)
    balance = max(0.0, 1.0 - 3.0 * deficit)
    # tiny tie-break: keep the photos in reading order if everything else is equal
    order = sorted(rects, key=lambda i: (rects[i][1], rects[i][0]))
    return quality * balance + (0.002 if order == sorted(rects) else 0.0)


def choose_layout(photos, W, H):
    """Pick the arrangement that shows these photos best. Returns rects, one per photo (same order)."""
    ratios  = [im.width / im.height for im in photos]
    weights = [_importance(im) for im in photos]
    best_score, best = -1.0, None
    for rects in _candidate_layouts(ratios, W, H):
        score = _layout_score(ratios, weights, rects, W, H)
        if score > best_score + 1e-9:                    # strict: ties keep the first found
            best_score, best = score, rects
    return [best[i] for i in range(len(photos))]


def build_layout(photos, photo_area_h):
    """
    Arrange 2 to 5 photos on a CANVAS_SIZE x photo_area_h canvas based on their shapes.
    Returns (canvas, people_boxes) - the boxes tell the logo where NOT to go.
    """
    rects = choose_layout(photos, CANVAS_SIZE, photo_area_h)
    canvas = Image.new("RGB", (CANVAS_SIZE, photo_area_h), BG_COLOR)
    places = []
    for photo, (x, y, w, h) in zip(photos, rects):
        panel, place = fit_photo_to_panel(photo, w, h)
        canvas.paste(panel, (x, y))
        places.append(place)
    return canvas, _people_boxes(photos, rects, places)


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

def _people_boxes(photos, rects, places):
    """
    Where the people are on the finished canvas, as keep-out boxes.
    Faces found in each ORIGINAL photo are mapped onto the canvas, so even small
    faces in a team photo are known. Each face becomes a box that also covers the
    arms (wide) and body (tall), clipped to its own panel. A photo with no
    detectable faces, or a team photo, is kept entirely clear.
    """
    boxes = []
    for img, (px, py, pw, ph), (left, top, scale, ox, oy) in zip(photos, rects, places):
        faces = raw_faces_of(img)
        if faces:
            biggest = faces[0][2] * faces[0][3]
            faces = [f for f in faces if f[2] * f[3] >= biggest * 0.30]
        if len(faces) == 0 or len(faces) >= 3:
            boxes.append((px, py, px + pw, py + ph))
            continue
        for fx, fy, fw, fh in faces:
            cx, cy = px + ox + (fx - left) * scale, py + oy + (fy - top) * scale
            cw, ch = fw * scale, fh * scale
            x0, y0 = cx - 1.7 * cw, cy - 0.5 * ch
            x1, y1 = cx + cw + 1.7 * cw, cy + ch + 6.0 * ch
            boxes.append((max(x0, px), max(y0, py), min(x1, px + pw), min(y1, py + ph)))
    return boxes


_badge_cache = {}


def _round_logo(logo, d):
    """Logo as a round badge with a thin white ring and a soft shadow (cached per size)."""
    key = (id(logo), d)
    if key not in _badge_cache:
        _badge_cache[key] = _render_badge(logo, d)
    return _badge_cache[key]


def _render_badge(logo, d):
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


_logo_cache = {}


def _load_logo(path):
    """Open the logo once and keep a 400 px copy: plenty for a badge of at most ~165 px."""
    key = (path, os.path.getmtime(path))
    if key not in _logo_cache:
        img = Image.open(path).convert("RGBA")
        img.thumbnail((400, 400), Image.LANCZOS)
        _logo_cache.clear()
        _logo_cache[key] = img
    return _logo_cache[key]


def place_logo(canvas, logo, people, header_h=HEADER_H):
    """
    Put the logo in a corner of the photo area (canvas is the photo area only).
    Picks the largest size, in any corner, that stays clear of every person.
    Returns (badge_image, x, y, in_header) – in_header means no corner was free.
    """
    W, H = canvas.size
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


MAX_SIDE = 1200   # photos are shrunk to this on load: keeps memory low, quality is plenty for 1080px


def load_photo(path, max_side=MAX_SIDE, enhance=True):
    """Open a photo memory-safely: fast JPEG downscale, honour phone rotation, cap size."""
    img = Image.open(path)
    img.draft("RGB", (max_side, max_side))        # JPEG decodes at reduced size
    if img.getexif().get(0x0112, 1) != 1:          # only rotate if the phone marked it
        img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.BICUBIC, reducing_gap=2.0)
    return auto_enhance(img) if enhance else img


def generate_post(photo_paths, output_path,
                  title="CRICKET MATCH HIGHLIGHTS",
                  logo_path=LOGO_PATH, enhance=True):
    """
    photo_paths : list of file paths (2 or 3), laid out in the order given
    output_path : where to save the final JPEG
    title       : text shown in the header bar (e.g. the tournament name)
    logo_path   : logo image placed in a free corner (skipped if the file is missing)
    enhance     : automatically fix dull / dark photos (brightness and contrast)
    """
    if not MIN_PHOTOS <= len(photo_paths) <= MAX_PHOTOS:
        raise ValueError(f"Provide {MIN_PHOTOS} to {MAX_PHOTOS} photos.")

    photos = [load_photo(path, enhance=enhance) for path in photo_paths]

    photo_area_h = CANVAS_SIZE - HEADER_H - FOOTER_H

    photo_canvas, people = build_layout(photos, photo_area_h)

    # Assemble full 1080×1080 canvas
    final = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), BG_COLOR)
    final.paste(photo_canvas, (0, HEADER_H))

    final = draw_header(final, title)

    if logo_path and os.path.exists(logo_path):
        logo = _load_logo(logo_path)
        badge, bx, by, in_header = place_logo(photo_canvas, logo, people)
        y = by if in_header else by + HEADER_H
        final.paste(badge, (bx, y), badge)     # badge's own alpha is the mask

    final.save(output_path, "JPEG", quality=90)
    print(f"Saved → {output_path}  ({final.size[0]}×{final.size[1]})")
    return output_path


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate a 1080×1080 Instagram cricket post collage."
    )
    parser.add_argument("--photos",   nargs="+", required=True,
                        help="2 to 5 photo file paths")
    parser.add_argument("--output",   default="instagram_post.jpg",
                        help="Output JPEG filename")
    parser.add_argument("--title",    default="CRICKET MATCH HIGHLIGHTS",
                        help="Header text (e.g. tournament name)")
    parser.add_argument("--logo",     default=LOGO_PATH,
                        help="Logo image to place in a free corner")
    parser.add_argument("--no-enhance", action="store_true",
                        help="Turn off automatic brightness/contrast correction")
    args = parser.parse_args()

    if not MIN_PHOTOS <= len(args.photos) <= MAX_PHOTOS:
        parser.error(f"Provide {MIN_PHOTOS} to {MAX_PHOTOS} photos.")

    generate_post(args.photos, args.output, args.title,
                  logo_path=args.logo, enhance=not args.no_enhance)


if __name__ == "__main__":
    main()
