# Cricket Instagram Post Generator

The generator takes 2 or 3 cricket match photos, smart-crops each one to its assigned slot dimensions using face detection, and assembles a 1080×1080 JPEG with header/footer bars and role labels. The face-detection path uses OpenCV Haar cascades with a center-fallback, making the cropping orientation-agnostic. `batch_generate.py` auto-discovers `N-M.ext` files and assigns roles by slot order.

**Watch for:** The 2-photo role assignment in `batch_generate.py` is inverted — slot 1 gets `batsman` and slot 2 gets `mom`, but the spec says the 2-photo case exists because the batsman *is* the MOM (same person), meaning you'd expect one panel to show the MOM/batsman and the other the bowler. The batch script assigns no `bowler` role at all in the 2-photo case, which silently drops the bowler from a 2-photo set that actually contains a bowler. Additionally, the face-detection fallback for portrait images anchors to the absolute top (`top = 0`), which will cut off the face on any portrait photo where the subject isn't at the very top of the frame.

**Verdict**: NEEDS_CHANGES

---

## High-level view

The face-centering logic works for the landscape-to-portrait crop path (centering horizontally around the face cluster centroid) and for the portrait-to-landscape path when faces are detected. The fallback for portrait-source images with no detected face hard-anchors `top = 0`, which only works if the subject is at the very top of the frame; center-crop would be safer and consistent with the landscape-source fallback.

The 2-photo role assignment in batch mode assigns `["batsman", "mom"]` to slots 1 and 2. The spec describes the 2-photo case as occurring when the best batsman and MOM are the same person — meaning all three roles exist but two are collapsed onto one person. The expected 2-photo set would still contain a bowler. Assigning `["batsman", "mom"]` skips the bowler entirely and mislabels slot 2.

The `--roles` CLI argument uses `choices=["batsman", "bowler", "mom"]` with no validation that at most one of each role is passed. Passing `--roles batsman batsman mom` will produce an output with two batsman labels and no bowler label, with no error.

---

<details>
<summary>Issues (4)</summary>

1. **2-photo batch role assignment** — `batch_generate.py` assigns `["batsman", "mom"]` to 2-photo sets. The spec says the 2-photo case is batsman == MOM, so the second photo is likely the bowler. The correct roles are `["batsman/mom", "bowler"]` or the script should expose a way for the caller to override roles. As written, the bowler photo gets mislabeled as MOM.

2. **Portrait fallback anchors to top** — In `smart_crop_to_ratio`, when the source is taller than the target ratio and no face is detected and the source is portrait, `top = 0`. A subject standing mid-frame or below center gets cropped out of the frame. Replace with `top = (img_h - new_h) // 2` for the no-face portrait case, or use the existing center-crop path that already handles landscape-source no-face.

3. **Duplicate role validation missing** — `generate_post` and the CLI both accept duplicate role values (e.g. `--roles batsman batsman mom`). `build_3photo_layout` uses `slot_map = {r: img for img, r in photos_roles}`, so a duplicate role silently overwrites the first entry. The second batsman photo is used for both the `batsman` and the overwritten slot, and `top_img` or one of the bottom panels comes from the wrong image with no warning.

4. **Emoji in role labels may render as boxes on headless Linux** — `ROLE_LABELS` uses Unicode emoji (🏏, 🎯, ⭐). `_load_font` loads a font from a hard-coded list of system paths. On a headless Linux server, none of those paths exist, the fallback is `ImageFont.load_default()`, and the emoji characters render as replacement boxes. The label text still appears, but the visual output will differ from macOS. Consider providing an emoji-free fallback text or bundling a font.

</details>

---

<details>
<summary>Details</summary>

### 2-photo batch role mismatch

The comment in `batch_generate.py` says `# 2-photo set: Batsman + MOM (same person), Bowler`, which acknowledges that the bowler exists, but the roles list is `["batsman", "mom"]` — no bowler. If a user has a 2-photo set where the bowler is in slot 2, that photo gets labeled "⭐ MAN OF THE MATCH" and the actual MOM/batsman player in slot 1 gets labeled "🏏 BATSMAN", which is doubly wrong. The comment and the code contradict each other, and neither matches the spec cleanly.

The spec says the 2-photo case occurs because "both MOM and Best batsman might be the same person." That still implies the bowler photo should appear. The correct interpretation is: photo 1 is the dual-role batsman/MOM, photo 2 is the bowler. Roles should be `["mom", "bowler"]` (or `["batsman", "bowler"]` if the batsman label is preferred) not `["batsman", "mom"]`.

### Portrait fallback crop

In `smart_crop_to_ratio`, the `else` branch (image taller than target) with no faces detected:

```python
if img_h > img_w:  # portrait source
    top = 0
else:
    top = (img_h - new_h) // 2
```

`top = 0` assumes the face is at the very top of the frame, which is true for tight headshots but not for full-body or mid-distance cricket action shots. A bowler mid-action shot where the subject occupies the vertical center will have their head cropped off. The `else` branch already uses center-crop for landscape sources; applying the same logic to portrait sources is safer and consistent.

### Duplicate role in `build_3photo_layout`

```python
slot_map = {r: img for img, r in photos_roles}
```

If two entries share the same role string, the later one wins silently. The fallback cascade below (`if top_img is None`) won't trigger because `slot_map` will have an entry — it'll just be the wrong image. No error is raised. A one-line guard in `generate_post` (`if len(set(roles)) != len(roles): raise ValueError(...)`) would prevent this.


</details>

---

<details>
<summary>File map</summary>

| File | What changed |
|------|-------------|
| `generate_post.py` | Full implementation: face detection, smart crop, layout builders, header/footer, CLI |
| `batch_generate.py` | Batch discovery of `N-M.ext` sets, role assignment, looped generation |
| `requirements.txt` | Runtime dependencies: opencv-python, Pillow, numpy |
| `README.md` | Usage docs for single and batch mode, install instructions |

Full diff: `git diff main` from the repo root.

</details>
