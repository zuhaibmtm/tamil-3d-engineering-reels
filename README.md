# Tamil 3D Engineering Reels (9:16 / 1080x1920)

Automated pipeline for generating vertical 9:16 Tamil 3D engineering explainer Reels (inspired by `@ullaennairukku`) using Gemini, Blender EEVEE cutaways, Manim 2D physics diagrams, Edge-TTS, `faster-whisper`, HarfBuzz + Skia Tamil shaping, and MoviePy.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/tamil-3d-engineering-reels/blob/main/colab_runner.ipynb)

## Project Structure
- `src/script_generator.py`: Generates structured JSON plans (Tamil narration, 4-item progressive checklist, 2–3 word kinetic caption cues, `blender_3d` vs `manim_2d` scenes).
- `src/blender_cutaway.py`: Headless Blender script rendering 1080×1920 EEVEE animated Boolean cutaways with smooth camera orbit.
- `src/manim_physics.py`: Transparent 9:16 Manim 2D physics/efficiency comparison diagrams.
- `src/hud_compositor.py`: HarfBuzz + Skia Tamil shaping, top-left progressive checklist HUD, `faster-whisper` word-timestamp alignment, and MoviePy compositing.
- `main.py`: End-to-end CLI orchestrator.
- `colab_runner.ipynb`: Ready-to-run Google Colab T4 GPU notebook.

## Quick Start (Google Colab + GitHub)
1. Push this repo to GitHub (`.env` is gitignored so your API key stays private).
2. Update `YOUR_USERNAME` in `colab_runner.ipynb` (Cell 1) and the badge URL above.
3. Open `colab_runner.ipynb` in Google Colab with **Runtime → Change runtime type → T4 GPU**.
4. Add `GEMINI_API_KEY` under **Colab Secrets** (🔑 icon) if generating new scripts from `--topic`, then run Cells 1–6.

## Quick Start (Local)
```powershell
copy .env.example .env
pip install -r requirements.txt
python main.py --topic "How a Jet Engine Works" --preview-hud
python main.py --topic "How a Jet Engine Works" --demo-procedural
```
