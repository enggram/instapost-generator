#!/usr/bin/env python3
"""
Batch Cricket Instagram Post Generator
Auto-discovers photo sets named N-1, N-2, N-3 (any image extension)
and generates output_setN.jpg for each set.
"""

import os
import re
import sys
from generate_post import generate_post

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

def find_photo_sets(directory="."):
    """
    Scan directory for files matching the pattern N-M.ext.
    Returns a dict: {set_num: {slot_num: filepath}}.
    """
    sets = {}
    pattern = re.compile(r"^(\d+)-(\d+)(\..+)$", re.IGNORECASE)
    for fname in os.listdir(directory):
        m = pattern.match(fname)
        if not m:
            continue
        ext = m.group(3).lower()
        if ext not in IMAGE_EXTS:
            continue
        set_num  = int(m.group(1))
        slot_num = int(m.group(2))
        sets.setdefault(set_num, {})[slot_num] = os.path.join(directory, fname)
    return sets


def main():
    directory = "."
    sets = find_photo_sets(directory)

    if not sets:
        print("No photo sets found. Expected files like 1-1.jpeg, 1-2.jpeg, 2-1.jpeg …")
        sys.exit(1)

    for set_num in sorted(sets.keys()):
        slots   = sets[set_num]
        n_slots = len(slots)

        if n_slots < 2:
            print(f"Set {set_num}: only {n_slots} photo(s) — skipping (need 2 or 3).")
            continue
        if n_slots > 3:
            print(f"Set {set_num}: {n_slots} photos found — using first 3 slots.")

        # Collect photos in slot order (1, 2, 3)
        ordered_slots = sorted(slots.keys())[:3]
        photos = [slots[s] for s in ordered_slots]

        if len(photos) == 2:
            # 2-photo set: Batsman + MOM (same person), Bowler
            roles = ["batsman", "mom"]
        else:
            # 3-photo set: Batsman, Bowler, MOM
            roles = ["batsman", "bowler", "mom"]

        output = os.path.join(directory, f"output_set{set_num}.jpg")
        print(f"\nSet {set_num}: {len(photos)} photos → {output}")
        for p, r in zip(photos, roles):
            print(f"  [{r:8s}] {p}")

        try:
            generate_post(photos, roles, output)
        except Exception as e:
            print(f"  ERROR generating set {set_num}: {e}")


if __name__ == "__main__":
    main()
