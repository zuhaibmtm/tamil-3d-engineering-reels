"""Manim Community Edition 9:16 (1080x1920) transparent 2D physics/comparison diagrams.

Can be invoked directly via Manim CLI:
    manim render -r 1080,1920 --fps 30 --transparent --format mov \
        src/manim_physics.py EngineeringDiagramScene

Or programmatically via `render_manim_scene(...)` from `main.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import manim as _manim
    from manim import (
        BLUE_C,
        DOWN,
        GRAY_B,
        GREEN_C,
        LEFT,
        ORANGE,
        RIGHT,
        UP,
        WHITE,
        Create,
        FadeIn,
        GrowArrow,
        GrowFromEdge,
        RoundedRectangle,
        Scene,
        Text,
        VGroup,
        Write,
        Arrow,
        Line,
        config as manim_config,
    )

    MANIM_AVAILABLE = True
except ImportError:
    _manim = None
    MANIM_AVAILABLE = False
    Scene = object  # type: ignore


DEFAULT_SCENE_CONFIG: dict[str, Any] = {
    "diagram_type": "comparison",
    "title_ta": "செயல்திறன் ஒப்பீடு",
    "left_label_ta": "பழைய முறை",
    "right_label_ta": "புதிய முறை",
    "left_value": 42.0,
    "right_value": 88.0,
    "unit": "%",
    "steps_ta": ["உள்ளீடு", "மைய இயக்கம்", "ஆற்றல் மாற்றம்", "வெளியீடு"],
    "duration_sec": 7.0,
}

CYAN_ACCENT = "#00E5FF"
AMBER_ACCENT = "#FF8C00"
CARD_FILL = "#0D1522"


def load_scene_config() -> dict[str, Any]:
    """Load diagram parameters from MANIM_SCENE_CONFIG or built-in defaults."""
    cfg_path = os.environ.get("MANIM_SCENE_CONFIG", "").strip()
    merged = dict(DEFAULT_SCENE_CONFIG)
    if cfg_path:
        path = Path(cfg_path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            merged.update(data)
    return merged


def _pick_tamil_font_name() -> str:
    """Return preferred Tamil font family available on the host."""
    project_font = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "NotoSansTamil-Bold.ttf"
    if project_font.exists():
        return "Noto Sans Tamil"
    if sys.platform.startswith("win"):
        return "Nirmala UI"
    return "Noto Sans Tamil"


if MANIM_AVAILABLE:

    class EngineeringDiagramScene(Scene):
        """Transparent 9:16 engineering diagram rendered in the middle safe band."""

        def setup(self) -> None:
            # Configure 9:16 coordinate frame (9 units wide x 16 units tall)
            self.camera.frame_width = 9.0
            self.camera.frame_height = 16.0
            manim_config.frame_width = 9.0
            manim_config.frame_height = 16.0

        def construct(self) -> None:
            cfg = load_scene_config()
            font_name = _pick_tamil_font_name()
            diagram_type = cfg.get("diagram_type", "comparison")
            target_duration = float(cfg.get("duration_sec", 7.0))

            start_t = time.monotonic()

            # Translucent frosted backing card centered in safe zone (y in [-3.2, +3.2])
            card = RoundedRectangle(
                corner_radius=0.35,
                width=7.8,
                height=6.2,
                stroke_color=CYAN_ACCENT,
                stroke_width=2.5,
                stroke_opacity=0.65,
                fill_color=CARD_FILL,
                fill_opacity=0.78,
            )
            card.move_to([0.0, -0.2, 0.0])

            title_text = Text(
                str(cfg.get("title_ta") or DEFAULT_SCENE_CONFIG["title_ta"]),
                font=font_name,
                font_size=34,
                color=WHITE,
                weight="BOLD",
            )
            if title_text.width > 7.0:
                title_text.scale_to_fit_width(7.0)
            title_text.next_to(card.get_top(), DOWN, buff=0.45)

            self.play(FadeIn(card, run_time=0.45), Write(title_text, run_time=0.6))

            if diagram_type == "force_flow":
                self._render_force_flow(cfg, card, title_text, font_name)
            elif diagram_type == "cycle_bars":
                self._render_cycle_bars(cfg, card, title_text, font_name)
            else:
                self._render_comparison(cfg, card, title_text, font_name)

            elapsed = self.renderer.time if hasattr(self.renderer, "time") else (time.monotonic() - start_t)
            remaining = max(0.3, target_duration - float(elapsed))
            self.wait(remaining)

        def _render_comparison(
            self,
            cfg: dict[str, Any],
            card: Any,
            title_text: Any,
            font_name: str,
        ) -> None:
            left_val = float(cfg.get("left_value", 42.0))
            right_val = float(cfg.get("right_value", 88.0))
            unit = str(cfg.get("unit", "%"))
            max_val = max(left_val, right_val, 1.0)

            max_bar_h = 3.1
            left_h = max(0.35, (left_val / max_val) * max_bar_h)
            right_h = max(0.35, (right_val / max_val) * max_bar_h)

            baseline_y = card.get_bottom()[1] + 1.25
            baseline = Line([-2.8, baseline_y, 0], [2.8, baseline_y, 0], color=GRAY_B, stroke_width=2)

            left_bar = RoundedRectangle(
                corner_radius=0.14,
                width=1.45,
                height=left_h,
                stroke_color=AMBER_ACCENT,
                stroke_width=4,
                fill_color=ORANGE,
                fill_opacity=0.65,
            )
            left_bar.move_to([-1.65, baseline_y + left_h * 0.5, 0])

            right_bar = RoundedRectangle(
                corner_radius=0.14,
                width=1.45,
                height=right_h,
                stroke_color=CYAN_ACCENT,
                stroke_width=4,
                fill_color=BLUE_C,
                fill_opacity=0.72,
            )
            right_bar.move_to([1.65, baseline_y + right_h * 0.5, 0])

            left_val_txt = Text(
                f"{left_val:g}{unit}", font=font_name, font_size=30, color=AMBER_ACCENT, weight="BOLD"
            ).next_to(left_bar, UP, buff=0.18)
            right_val_txt = Text(
                f"{right_val:g}{unit}", font=font_name, font_size=30, color=CYAN_ACCENT, weight="BOLD"
            ).next_to(right_bar, UP, buff=0.18)

            left_lbl = Text(
                str(cfg.get("left_label_ta") or "பழைய முறை"),
                font=font_name,
                font_size=24,
                color=WHITE,
            )
            if left_lbl.width > 2.6:
                left_lbl.scale_to_fit_width(2.6)
            left_lbl.next_to(left_bar, DOWN, buff=0.28)

            right_lbl = Text(
                str(cfg.get("right_label_ta") or "புதிய முறை"),
                font=font_name,
                font_size=24,
                color=WHITE,
            )
            if right_lbl.width > 2.6:
                right_lbl.scale_to_fit_width(2.6)
            right_lbl.next_to(right_bar, DOWN, buff=0.28)

            self.play(Create(baseline, run_time=0.35))
            self.play(
                GrowFromEdge(left_bar, DOWN, run_time=0.9),
                GrowFromEdge(right_bar, DOWN, run_time=1.1),
            )
            self.play(
                FadeIn(left_val_txt, shift=UP * 0.15, run_time=0.45),
                FadeIn(right_val_txt, shift=UP * 0.15, run_time=0.45),
                Write(left_lbl, run_time=0.5),
                Write(right_lbl, run_time=0.5),
            )

        def _render_force_flow(
            self,
            cfg: dict[str, Any],
            card: Any,
            title_text: Any,
            font_name: str,
        ) -> None:
            raw_steps = cfg.get("steps_ta") or ["உள்ளீடு", "மைய இயக்கம்", "வெளியீடு"]
            steps = [str(s) for s in raw_steps[:3]]
            while len(steps) < 3:
                steps.append(f"நிலை {len(steps) + 1}")

            colors = [AMBER_ACCENT, CYAN_ACCENT, GREEN_C]
            y_positions = [1.05, -0.35, -1.75]
            boxes: list[Any] = []
            labels: list[Any] = []

            for idx, (label_str, y_pos, col) in enumerate(zip(steps, y_positions, colors)):
                box = RoundedRectangle(
                    corner_radius=0.2,
                    width=5.6,
                    height=0.92,
                    stroke_color=col,
                    stroke_width=3.5,
                    fill_color="#111C2D",
                    fill_opacity=0.9,
                ).move_to([0.0, y_pos, 0.0])

                txt = Text(label_str, font=font_name, font_size=26, color=WHITE, weight="BOLD")
                if txt.width > 5.0:
                    txt.scale_to_fit_width(5.0)
                txt.move_to(box.get_center())
                boxes.append(box)
                labels.append(txt)

            arrows = [
                Arrow(
                    boxes[i].get_bottom() + DOWN * 0.04,
                    boxes[i + 1].get_top() + UP * 0.04,
                    color=CYAN_ACCENT,
                    buff=0.04,
                    stroke_width=5,
                )
                for i in range(len(boxes) - 1)
            ]

            for i in range(len(boxes)):
                self.play(FadeIn(boxes[i], run_time=0.4), Write(labels[i], run_time=0.45))
                if i < len(arrows):
                    self.play(GrowArrow(arrows[i], run_time=0.4))

        def _render_cycle_bars(
            self,
            cfg: dict[str, Any],
            card: Any,
            title_text: Any,
            font_name: str,
        ) -> None:
            raw_steps = cfg.get("steps_ta") or ["நிலை 1", "நிலை 2", "நிலை 3", "நிலை 4"]
            steps = [str(s) for s in raw_steps[:4]]
            fractions = [0.35, 0.58, 0.78, 0.94]

            y_start = 1.25
            y_step = 1.05
            max_w = 5.4

            for idx, step_str in enumerate(steps):
                y_pos = y_start - idx * y_step
                frac = fractions[idx % len(fractions)]
                track = RoundedRectangle(
                    corner_radius=0.12,
                    width=max_w,
                    height=0.42,
                    stroke_color=GRAY_B,
                    stroke_width=1.8,
                    fill_color="#162234",
                    fill_opacity=0.75,
                ).move_to([0.0, y_pos - 0.25, 0.0])

                fill_w = max(0.5, max_w * frac)
                fill_bar = RoundedRectangle(
                    corner_radius=0.12,
                    width=fill_w,
                    height=0.42,
                    stroke_width=0,
                    fill_color=CYAN_ACCENT if idx % 2 == 0 else AMBER_ACCENT,
                    fill_opacity=0.9,
                )
                fill_bar.align_to(track, LEFT)
                fill_bar.move_to([track.get_left()[0] + fill_w * 0.5, track.get_center()[1], 0.0])

                lbl = Text(step_str, font=font_name, font_size=22, color=WHITE)
                if lbl.width > 4.2:
                    lbl.scale_to_fit_width(4.2)
                lbl.next_to(track, UP, buff=0.1, aligned_edge=LEFT)

                pct = Text(
                    f"{int(frac * 100)}%",
                    font=font_name,
                    font_size=22,
                    color=CYAN_ACCENT,
                    weight="BOLD",
                ).next_to(track, UP, buff=0.1, aligned_edge=RIGHT)

                self.play(
                    FadeIn(VGroup(track, lbl, pct), run_time=0.25),
                    GrowFromEdge(fill_bar, LEFT, run_time=0.55),
                )


def render_manim_scene(
    visual_config: dict[str, Any],
    duration_sec: float,
    out_path: Path,
    quality: str = "h",
    manim_bin: str | None = None,
) -> Path:
    """Invoke Manim via subprocess to render a transparent 9:16 .mov diagram."""
    resolved_out = out_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    exe = manim_bin or shutil.which("manim")
    cmd_prefix = [exe] if exe else [sys.executable, "-m", "manim"]

    payload = dict(visual_config)
    payload["duration_sec"] = duration_sec

    script_path = Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="manim_reel_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg_file = tmp_path / "scene_config.json"
        cfg_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        media_dir = tmp_path / "media"
        env = os.environ.copy()
        env["MANIM_SCENE_CONFIG"] = str(cfg_file)

        cmd = [
            *cmd_prefix,
            "render",
            f"-q{quality}",
            "-r",
            "1080,1920",
            "--fps",
            "30",
            "--transparent",
            "--format",
            "mov",
            "--media_dir",
            str(media_dir),
            str(script_path),
            "EngineeringDiagramScene",
        ]

        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Manim render failed (exit {result.returncode}):\n"
                f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )

        mov_files = list(media_dir.rglob("*.mov"))
        if not mov_files:
            raise FileNotFoundError(
                f"Manim succeeded but no .mov output was found inside {media_dir}"
            )

        shutil.move(str(mov_files[0]), str(resolved_out))

    return resolved_out


if __name__ == "__main__" and not MANIM_AVAILABLE:
    print(
        "Manim is not installed in the current Python environment.\n"
        "Install dependencies with: pip install -r requirements.txt",
        file=sys.stderr,
    )
    sys.exit(1)
