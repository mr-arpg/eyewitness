# EyeWitness

Record or import a face video, set a chin crop line, build a cylindrical slit-scan albedo map, and explore it inside a navigable sphere.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## GitHub Pages (static demo)

The [project site](https://mr-arpg.github.io/eyewitness/) hosts a landing page and a **static sphere explorer demo** with a sample albedo map.

The full pipeline (camera capture, video upload, slit-scan processing) requires Python and **cannot** run on GitHub Pages alone. Host the complete app on a Python platform such as [Hugging Face Spaces](https://huggingface.co/spaces), Render, or Railway.

## Project layout

| File | Role |
|------|------|
| `app.py` | Gradio + FastAPI web app |
| `cylindrical_slitscan.py` | Slit-scan pipeline |
| `video_capture.html` | Record / import stage |
| `chin_picker.html` | Chin line picker |
| `sphere_explorer.html` | Three.js sphere explorer |
| `docs/` | GitHub Pages static site |

## License

See repository owner for licensing terms.
