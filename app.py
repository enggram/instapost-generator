#!/usr/bin/env python3
"""
Cricket Instagram Post Generator – Flask web UI
Deploy to Render.com or any WSGI host.
"""

import os
import uuid
import tempfile
import threading
import time
import pathlib

from flask import Flask, request, jsonify, send_file, render_template
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from generate_post import generate_post

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024   # 40 MB total upload


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Photos are too large. Please upload smaller photos (under 40 MB total)."}), 413


@app.errorhandler(Exception)
def unexpected(exc):
    from werkzeug.exceptions import HTTPException
    if isinstance(exc, HTTPException):
        return jsonify({"error": exc.description}), exc.code
    return jsonify({"error": f"Server error: {exc}"}), 500

PREVIEWS_DIR = pathlib.Path("/tmp/previews")
PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Cleanup helper
# ---------------------------------------------------------------------------

def delayed_delete(*paths, delay=5):
    def _run():
        time.sleep(delay)
        for p in paths:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
    threading.Thread(target=_run, daemon=True).start()

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    # Called by the page on load so a sleeping free-tier server wakes up
    # while the user is still choosing photos.
    return jsonify({"ok": True})


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    temp_input_paths = []
    output_path = None
    try:
        uploads = [f for f in request.files.getlist("photos") if f and f.filename]
        if len(uploads) < 2:
            return jsonify({"error": "Please choose at least 2 photos."}), 400
        if len(uploads) > 5:
            return jsonify({"error": "Please choose at most 5 photos."}), 400

        photo_paths = []
        for f in uploads:
            suffix = pathlib.Path(secure_filename(f.filename)).suffix or ".jpg"
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            tmp.close()
            f.save(tmp.name)
            temp_input_paths.append(tmp.name)
            photo_paths.append(tmp.name)

        title = request.form.get("title", "").strip() or "CRICKET MATCH HIGHLIGHTS"

        # Unique output file
        filename = f"{uuid.uuid4().hex}.jpg"
        output_path = str(PREVIEWS_DIR / filename)

        generate_post(photo_paths, output_path, title=title)

        # Schedule preview deletion after 120 seconds
        delayed_delete(output_path, delay=120)

        return jsonify({"preview_url": f"/preview/{filename}", "filename": filename})

    except HTTPException:
        raise    # let the 413 / 400 handlers above answer with the right status
    except Exception as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 500

    finally:
        # Always delete input temp files
        for p in temp_input_paths:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


@app.route("/preview/<filename>", methods=["GET"])
def preview(filename):
    # Basic path traversal guard
    safe_name = pathlib.Path(filename).name
    file_path = PREVIEWS_DIR / safe_name
    if not file_path.exists():
        return jsonify({"error": "Preview not found or expired."}), 404
    response = send_file(str(file_path), mimetype="image/jpeg")
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    return response


@app.route("/download/<filename>", methods=["POST"])
def download(filename):
    safe_name = pathlib.Path(filename).name
    file_path = PREVIEWS_DIR / safe_name
    if not file_path.exists():
        return jsonify({"error": "File not found or expired."}), 404
    response = send_file(
        str(file_path),
        mimetype="image/jpeg",
        as_attachment=True,
        download_name="cricket_post.jpg",
    )
    response.headers["Content-Disposition"] = 'attachment; filename="cricket_post.jpg"'
    delayed_delete(str(file_path), delay=5)
    return response


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
