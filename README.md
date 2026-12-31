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

## Deploy to Render.com (free, no credit card)

1. Push this project to a GitHub repo (public or private)
2. Go to https://render.com → New → Web Service
3. Connect your GitHub repo
4. Settings auto-detected from render.yaml:
   - Build: `pip install -r requirements.txt`
   - Start: `gunicorn app:app --workers 1 --threads 2 --timeout 120`
5. Click Deploy — live in ~3 minutes at https://cricket-post-generator.onrender.com

Note: Free tier sleeps after 15min inactivity. First visit after sleep takes ~30 seconds to wake up.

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
