---
title: EyeWitness
emoji: 👁
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
pinned: false
license: mit
short_description: Face video to slit-scan albedo sphere explorer.
---

# EyeWitness

Record or import a face video, set a chin crop line, build a cylindrical slit-scan albedo map, and explore it in a navigable sphere.

**Live demo:** this Hugging Face Space runs the full Gradio app on the free CPU tier.

> **Space settings:** use **SDK = Docker** and **Hardware = CPU basic** (free). Do **not** use ZeroGPU — it only works with the Gradio SDK and this app needs custom FastAPI routes.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Static demo (GitHub Pages)

Landing page + sample sphere explorer: [mr-arpg.github.io/eyewitness](https://mr-arpg.github.io/eyewitness/)

## Source

[github.com/mr-arpg/eyewitness](https://github.com/mr-arpg/eyewitness)

## Notes for the online demo

- **Import video** works reliably in the browser.
- **Camera recording** may be blocked inside embedded iframes on some browsers; use **Import video** or open the capture page in full screen if Record fails.
- Processing runs on the Space CPU; longer videos take more time.

## Project layout

| File | Role |
|------|------|
| `app.py` | Gradio + FastAPI web app |
| `cylindrical_slitscan.py` | Slit-scan pipeline |
| `video_capture.html` | Record / import stage |
| `chin_picker.html` | Chin line picker |
| `sphere_explorer.html` | Three.js sphere explorer |
