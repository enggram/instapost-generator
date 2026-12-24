---
title: Cricket Instagram Post Generator
emoji: 🏏
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# 🏏 Cricket Instagram Post Generator

Generate a 1080×1080 Instagram-ready collage from 2–3 cricket match photos (Batsman, Bowler, Man of the Match). The app detects faces to keep them visible, handles landscape and portrait inputs, and deletes all uploaded files from the server immediately after the post is generated.

## Deploy to Hugging Face Spaces (free)

1. Create a free account at <https://huggingface.co>.
2. Click **New Space** → choose **Gradio** as the SDK → name it `cricket-post-generator`.
3. Clone the Space repo:
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/cricket-post-generator
   ```
4. Copy all project files into the cloned folder:
   ```bash
   cp -r /path/to/Instapost-generator/. cricket-post-generator/
   ```
5. Push to Hugging Face:
   ```bash
   cd cricket-post-generator
   git add .
   git commit -m "initial: cricket post generator"
   git push
   ```
6. The Space builds automatically in ~2 minutes. Share the URL — `https://huggingface.co/spaces/YOUR_USERNAME/cricket-post-generator` — with your users.

## Local usage (CLI)

```bash
pip install -r requirements.txt
python generate_post.py --photos 1-1.jpeg 1-2.jpeg --roles batsman bowler --output out.jpg
```

## Photo layout

| Photos | Layout |
|--------|--------|
| 3 | MOM full-width on top; Batsman and Bowler side-by-side on bottom |
| 2 | Left and right panels, equal width |

Face detection centres the crop on the player's face regardless of whether the photo is landscape or portrait.
