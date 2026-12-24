#!/usr/bin/env python3
"""
Cricket Instagram Post Generator – Gradio web UI
Deploy to Hugging Face Spaces (SDK: Gradio).
"""

import os
import tempfile
import threading
import time

import gradio as gr

from generate_post import generate_post


# ---------------------------------------------------------------------------
# Cleanup helper
# ---------------------------------------------------------------------------

def delayed_delete(*paths, delay=60):
    """Delete files after `delay` seconds (gives browser time to download)."""
    def _delete():
        time.sleep(delay)
        for p in paths:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
    threading.Thread(target=_delete, daemon=True).start()


# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------

def generate(photo1, role1, photo2, role2, photo3, role3, title, academy):
    """Collect uploads, validate, call generate_post, schedule cleanup."""
    # Collect non-empty photos/roles
    pairs = []
    for photo, role in [(photo1, role1), (photo2, role2), (photo3, role3)]:
        if photo is not None:
            pairs.append((photo, role))

    if len(pairs) < 2:
        raise gr.Error("Please upload at least 2 photos.")
    if len(pairs) > 3:
        raise gr.Error("Please upload at most 3 photos.")

    roles_used = [r for _, r in pairs]
    if len(set(roles_used)) != len(roles_used):
        raise gr.Error(
            f"Duplicate roles are not allowed. You selected: {roles_used}. "
            "Each photo must have a unique role."
        )

    photo_paths = [p for p, _ in pairs]
    roles       = [r for _, r in pairs]

    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        output_path = tmp.name
        tmp.close()

        generate_post(photo_paths, roles, output_path,
                      title=title.strip() or "CRICKET MATCH HIGHLIGHTS",
                      academy=academy.strip() or "WHITE JERSEY CRICKET ACADEMY")
    except Exception as exc:
        delayed_delete(*photo_paths)
        raise gr.Error(f"Generation failed: {exc}")

    # Schedule deletion of inputs + output
    delayed_delete(*photo_paths, output_path)

    return output_path, output_path


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Cricket Instagram Post Generator") as demo:
    gr.Markdown(
        """
        # 🏏 Cricket Instagram Post Generator
        Upload **2 or 3** match photos to generate a **1080×1080 Instagram post**.
        Each photo needs a unique role. Photos are deleted from the server after download.
        """
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📷 Photo Uploads")

            with gr.Row():
                photo1 = gr.Image(type="filepath", label="Photo 1 (required)")
                role1  = gr.Dropdown(
                    choices=["batsman", "bowler", "mom"],
                    value="batsman",
                    label="Role for Photo 1",
                )

            with gr.Row():
                photo2 = gr.Image(type="filepath", label="Photo 2 (required)")
                role2  = gr.Dropdown(
                    choices=["batsman", "bowler", "mom"],
                    value="bowler",
                    label="Role for Photo 2",
                )

            with gr.Row():
                photo3 = gr.Image(type="filepath", label="Photo 3 (optional)")
                role3  = gr.Dropdown(
                    choices=["batsman", "bowler", "mom"],
                    value="mom",
                    label="Role for Photo 3",
                )

            gr.Markdown("### 📝 Match Details")

            title   = gr.Textbox(
                label="Match Title",
                value="CRICKET MATCH HIGHLIGHTS",
                placeholder="e.g. CHAMPIONSHIP FINAL 2025",
            )
            academy = gr.Textbox(
                label="Academy Name",
                value="WHITE JERSEY CRICKET ACADEMY",
                placeholder="e.g. MY CRICKET ACADEMY",
            )

            generate_btn = gr.Button("🏏 Generate Instagram Post", variant="primary")

        with gr.Column():
            gr.Markdown("### 🖼 Output")
            preview  = gr.Image(label="Generated Post (1080×1080)", type="filepath")
            download = gr.File(label="⬇ Download Post")

    generate_btn.click(
        fn=generate,
        inputs=[photo1, role1, photo2, role2, photo3, role3, title, academy],
        outputs=[preview, download],
    )


if __name__ == "__main__":
    demo.launch()
