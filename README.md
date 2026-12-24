# Cricket Instagram Post Generator

Generates a **1080 × 1080 px** Instagram-ready collage from 2 or 3 cricket match photos (Batsman, Bowler, Man of the Match).

## Features

- Smart face-detection cropping (OpenCV Haar cascades) — keeps faces centred
- Handles portrait, landscape, and any image size
- 3-photo layout: MOM banner on top, Batsman + Bowler side by side below
- 2-photo layout: left and right panels (when Batsman and MOM are the same person)
- Cricket-themed header / footer gradient bars
- Role labels with semi-transparent overlay
- Pure local stack — no paid APIs

---

## Install

```bash
pip install -r requirements.txt
```

---

## Usage

### Single post

```bash
# 2-photo set
python generate_post.py \
  --photos 1-1.jpeg 1-2.jpeg \
  --roles batsman mom \
  --output output_set1.jpg

# 3-photo set
python generate_post.py \
  --photos 2-1.jpeg 2-2.jpeg 2-3.jpeg \
  --roles batsman bowler mom \
  --output output_set2.jpg

# Custom title / academy name
python generate_post.py \
  --photos 3-1.jpeg 3-2.jpeg 3-3.jpeg \
  --roles batsman bowler mom \
  --output output_set3.jpg \
  --title "🏏 MATCH DAY HIGHLIGHTS" \
  --academy "WHITE JERSEY CRICKET ACADEMY"
```

**--roles** must match the order of **--photos**:
| role | meaning |
|------|---------|
| `batsman` | Best batsman |
| `bowler`  | Best bowler  |
| `mom`     | Man of the Match |

### Batch mode (auto-discover)

Place all photo sets in the same directory using the naming scheme `N-M.jpeg` (e.g. `1-1.jpeg`, `1-2.jpeg`, `2-1.jpeg` …), then run:

```bash
python batch_generate.py
```

This discovers all sets, assigns roles automatically, and writes `output_set1.jpg`, `output_set2.jpg`, etc. in the current directory.

**Role assignment in batch mode:**
- 2-photo set → `batsman`, `mom`
- 3-photo set → `batsman`, `bowler`, `mom`

---

## Output

Output files are saved in the same directory as the script. Each is a JPEG, 1080 × 1080 px, quality 92.
