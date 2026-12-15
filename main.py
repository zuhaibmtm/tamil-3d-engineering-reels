"""End-to-end pipeline orchestrator for 9:16 Tamil 3D engineering Reels."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.hud_compositor import compose_reel, render_hud_preview_frame
from src.manim_physics import render_manim_scene
from src.script_generator import (
    BlenderVisualConfig,
    ReelScriptPlan,
    generate_script_plan,
    load_plan,
    save_plan,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger("reel_pipeline")

PROJECT_ROOT = Path(__file__).resolve().parent


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def discover_blender_binary(explicit_path: Path | None = None) -> Path | None:
    """Locate the Blender executable from CLI arg, env var, PATH, or Program Files."""
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None

    env_path = os.environ.get("BLENDER_PATH", "").strip().strip('"').strip("'")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate

    which_path = shutil.which("blender")
    if which_path:
        return Path(which_path)

    win_base = Path(r"C:\Program Files\Blender Foundation")
    if win_base.exists():
        matches = sorted(win_base.glob("Blender */blender.exe"), reverse=True)
        if matches:
            return matches[0]

    return None


async def _synthesize_edge_tts_segment(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_mp3))


def _probe_audio_duration(audio_path: Path) -> float | None:
    """Inspect audio duration via ffprobe or MoviePy if available."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            try:
                return float(res.stdout.strip())
            except ValueError:
                pass

    try:
        try:
            from moviepy import AudioFileClip  # type: ignore
        except ImportError:
            from moviepy.editor import AudioFileClip  # type: ignore

        clip = AudioFileClip(str(audio_path))
        dur = float(clip.duration)
        clip.close()
        return dur
    except Exception:
        return None


def _stitch_audio_segments(segment_mp3s: list[Path], out_mp3: Path) -> Path:
    """Concatenate per-segment MP3 files into one master narration track."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        concat_list = out_mp3.parent / "_audio_concat.txt"
        lines = [f"file '{p.resolve().as_posix()}'" for p in segment_mp3s]
        concat_list.write_text("\n".join(lines), encoding="utf-8")
        try:
            res = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    str(out_mp3),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and out_mp3.exists():
                return out_mp3
        finally:
            if concat_list.exists():
                concat_list.unlink(missing_ok=True)

    # Fallback: MoviePy concatenation
    try:
        from moviepy import AudioFileClip, concatenate_audioclips  # type: ignore
    except ImportError:
        from moviepy.editor import AudioFileClip, concatenate_audioclips  # type: ignore

    clips = [AudioFileClip(str(p)) for p in segment_mp3s]
    try:
        stitched = concatenate_audioclips(clips)
        stitched.write_audiofile(str(out_mp3))
    finally:
        for c in clips:
            c.close()
    return out_mp3


def generate_narration_audio(
    plan: ReelScriptPlan,
    work_dir: Path,
    voice: str,
) -> tuple[Path, list[float]]:
    """Synthesize Tamil Edge-TTS audio per segment and return stitched MP3 + durations."""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    seg_mp3s: list[Path] = []
    durations: list[float] = []

    for seg in plan.segments:
        mp3_path = audio_dir / f"seg_{seg.segment_id:02d}.mp3"
        logger.info("Generating Tamil TTS for segment %d...", seg.segment_id)
        asyncio.run(_synthesize_edge_tts_segment(seg.narration_ta, voice=voice, out_mp3=mp3_path))
        seg_mp3s.append(mp3_path)

        measured = _probe_audio_duration(mp3_path)
        durations.append(max(seg.duration_sec, measured or seg.duration_sec))

    master_mp3 = work_dir / "narration.mp3"
    _stitch_audio_segments(seg_mp3s, master_mp3)
    return master_mp3, durations


def _render_blender_segment(
    blender_bin: Path,
    model_path: Path | None,
    demo_procedural: bool,
    out_mp4: Path,
    duration_sec: float,
    visual_cfg: dict,
) -> Path:
    cfg = BlenderVisualConfig.model_validate(visual_cfg)
    blender_script = PROJECT_ROOT / "src" / "blender_cutaway.py"

    cmd = [
        str(blender_bin),
        "--background",
        "--python",
        str(blender_script),
        "--",
        "--out",
        str(out_mp4),
        "--duration",
        f"{duration_sec:.2f}",
        "--axis",
        cfg.cutaway_axis,
        "--cutaway-depth",
        f"{cfg.cutaway_depth:.2f}",
        "--orbit-deg",
        f"{cfg.orbit_degrees:.1f}",
        "--elevation-deg",
        f"{cfg.camera_elevation_deg:.1f}",
    ]
    if demo_procedural or model_path is None:
        cmd.append("--demo-procedural")
    else:
        cmd.extend(["--model", str(model_path)])

    logger.info("Rendering Blender 3D cutaway -> %s", out_mp4.name)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender cutaway render failed (exit {res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    return out_mp4


def run_pipeline(args: argparse.Namespace) -> Path:
    """Execute the full Tamil 3D engineering Reel pipeline."""
    _load_dotenv_if_available()

    if args.plan is not None:
        plan = load_plan(args.plan)
        logger.info("Loaded existing script plan -> %s", args.plan)
    else:
        if not args.topic:
            raise ValueError("Provide either --topic or --plan.")
        plan = generate_script_plan(
            topic=args.topic,
            use_mock=args.mock_script,
            model_name="gemini-3.5-flash-lite",
        )

    work_dir = PROJECT_ROOT / "output" / plan.slug
    work_dir.mkdir(parents=True, exist_ok=True)
    plan_path = work_dir / "plan.json"
    save_plan(plan, plan_path)
    logger.info("Saved script plan -> %s", plan_path)

    if args.script_only:
        return plan_path

    if args.preview_hud:
        preview_png = work_dir / "hud_preview.png"
        render_hud_preview_frame(
            plan=plan,
            out_png=preview_png,
            font_path=args.font,
            segment_index=1 if len(plan.segments) > 1 else 0,
        )
        logger.info("Saved 1080x1920 HUD preview -> %s", preview_png)
        return preview_png

    # Step 4: Voiceover & segment durations
    audio_path: Path | None = None
    segment_durations = [seg.duration_sec for seg in plan.segments]

    if args.audio is not None:
        audio_path = args.audio
        total_audio = _probe_audio_duration(audio_path)
        if total_audio and sum(segment_durations) > 0:
            scale = total_audio / sum(segment_durations)
            segment_durations = [d * scale for d in segment_durations]
    elif not args.skip_tts:
        voice = args.voice or os.environ.get("TAMIL_VOICE", "ta-IN-ValluvarNeural")
        audio_path, segment_durations = generate_narration_audio(
            plan=plan,
            work_dir=work_dir,
            voice=voice,
        )

    # Step 5: Render 3D (Blender) & 2D (Manim) clips
    blender_bin = discover_blender_binary(args.blender_bin)
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    segment_clips: list[Path | None] = []

    for seg, seg_dur in zip(plan.segments, segment_durations):
        if seg.scene_type == "blender_3d":
            clip_out = clips_dir / f"seg_{seg.segment_id:02d}_3d.mp4"
            cfg_model_name = seg.visual_config.get("model_filename", "sample_model.glb")
            candidate_model = args.model or (PROJECT_ROOT / "assets" / "3d_models" / cfg_model_name)
            use_procedural = args.demo_procedural or not candidate_model.exists()

            if blender_bin is None:
                if args.allow_placeholders:
                    logger.warning(
                        "Blender binary not found; using placeholder card for segment %d.",
                        seg.segment_id,
                    )
                    segment_clips.append(None)
                    continue
                raise RuntimeError(
                    "Blender executable not found. Install Blender 4.x+, pass --blender-bin, "
                    "or pass --allow-placeholders."
                )

            if use_procedural and not args.demo_procedural:
                logger.info(
                    "3D model %s not found; using procedural demo geometry in Blender.",
                    candidate_model,
                )

            rendered = _render_blender_segment(
                blender_bin=blender_bin,
                model_path=candidate_model if candidate_model.exists() else None,
                demo_procedural=use_procedural,
                out_mp4=clip_out,
                duration_sec=seg_dur,
                visual_cfg=seg.visual_config,
            )
            segment_clips.append(rendered)
        else:
            clip_out = clips_dir / f"seg_{seg.segment_id:02d}_2d.mov"
            try:
                logger.info("Rendering Manim 2D diagram -> %s", clip_out.name)
                rendered = render_manim_scene(
                    visual_config=seg.visual_config,
                    duration_sec=seg_dur,
                    out_path=clip_out,
                )
                segment_clips.append(rendered)
            except Exception as exc:
                if args.allow_placeholders:
                    logger.warning(
                        "Manim render failed for segment %d (%s); using placeholder card.",
                        seg.segment_id,
                        exc,
                    )
                    segment_clips.append(None)
                else:
                    raise

    # Step 6: HUD & kinetic Tamil caption compositing
    final_out = args.out or (PROJECT_ROOT / "output" / f"{plan.slug}_reel_1080x1920.mp4")
    whisper_model = args.whisper_model or os.environ.get("WHISPER_MODEL", "small")
    compose_reel(
        plan=plan,
        segment_clips=segment_clips,
        segment_durations=segment_durations,
        audio_path=audio_path,
        out_path=final_out,
        font_path=args.font,
        whisper_model=whisper_model,
        use_whisper=not args.no_whisper,
        fps=30,
    )
    logger.info("Final 9:16 Tamil Reel exported -> %s", final_out)
    return final_out


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end 9:16 Tamil 3D engineering explainer Reel pipeline."
    )
    parser.add_argument("--topic", type=str, default=None, help="Engineering topic to explain")
    parser.add_argument("--plan", type=Path, default=None, help="Existing script plan JSON path")
    parser.add_argument("--model", type=Path, default=None, help="Override .glb model path")
    parser.add_argument("--font", type=Path, default=None, help="Override Tamil TTF font path")
    parser.add_argument("--voice", type=str, default=None, help="Edge-TTS Tamil voice name")
    parser.add_argument("--audio", type=Path, default=None, help="Pre-recorded narration audio")
    parser.add_argument("--skip-tts", action="store_true", help="Skip Edge-TTS voice generation")
    parser.add_argument("--whisper-model", type=str, default=None, help="faster-whisper model size")
    parser.add_argument("--no-whisper", action="store_true", help="Skip faster-whisper alignment")
    parser.add_argument("--blender-bin", type=Path, default=None, help="Path to blender executable")
    parser.add_argument(
        "--demo-procedural",
        action="store_true",
        help="Use Blender procedural core when no .glb is supplied",
    )
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Render engineering placeholder cards if Blender or Manim is unavailable",
    )
    parser.add_argument(
        "--mock-script",
        action="store_true",
        help="Use offline Tamil script template instead of calling Gemini",
    )
    parser.add_argument(
        "--script-only",
        action="store_true",
        help="Stop after generating and saving the JSON script plan",
    )
    parser.add_argument(
        "--preview-hud",
        action="store_true",
        help="Render a 1080x1920 PNG preview of the Pillow HUD and Tamil captions",
    )
    parser.add_argument("--out", type=Path, default=None, help="Final output MP4 path")
    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()
    if args.topic is None and args.plan is None:
        parser.error("Either --topic or --plan is required.")
    result = run_pipeline(args)
    print(f"Done -> {result}")


if __name__ == "__main__":
    main()
