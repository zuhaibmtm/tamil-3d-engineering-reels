"""Structured Tamil engineering Reel script generator (@ullaennairukku style).

Generates a JSON plan containing:
- Tamil narration segments
- Progressive top-left checklist items
- Kinetic 2-3 word Tamil caption cues
- Scene types (blender_3d vs manim_2d) with visual configurations
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ChecklistItem(BaseModel):
    """Single item in the progressive top-left HUD checklist."""

    id: int = Field(..., ge=1)
    label_ta: str = Field(..., min_length=1, description="Short Tamil checklist label (2-4 words)")
    label_en: str = Field(..., min_length=1, description="Concise English reference label")


class BlenderVisualConfig(BaseModel):
    """Parameters consumed by src/blender_cutaway.py."""

    model_filename: str = "sample_model.glb"
    cutaway_axis: Literal["X", "Y", "Z"] = "X"
    cutaway_depth: float = Field(default=0.55, ge=0.05, le=0.95)
    orbit_degrees: float = Field(default=140.0, ge=-360.0, le=360.0)
    camera_elevation_deg: float = Field(default=20.0, ge=-45.0, le=75.0)


class ManimVisualConfig(BaseModel):
    """Parameters consumed by src/manim_physics.py."""

    diagram_type: Literal["comparison", "force_flow", "cycle_bars"] = "comparison"
    title_ta: str = ""
    left_label_ta: str = ""
    right_label_ta: str = ""
    left_value: float = 100.0
    right_value: float = 40.0
    unit: str = "%"
    steps_ta: list[str] = Field(default_factory=list)


def _chunk_words_2_to_3(text: str) -> list[str]:
    """Split an overlong phrase into kinetic 2-3 word chunks."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    if len(words) <= 3:
        return [" ".join(words)]
    chunks: list[str] = []
    idx = 0
    while idx < len(words):
        remaining = len(words) - idx
        if remaining == 4:
            chunks.append(" ".join(words[idx : idx + 2]))
            chunks.append(" ".join(words[idx + 2 : idx + 4]))
            break
        take = 3 if remaining >= 3 else remaining
        chunks.append(" ".join(words[idx : idx + take]))
        idx += take
    return chunks


class SceneSegment(BaseModel):
    """One narrative & visual segment in the 9:16 Reel."""

    segment_id: int = Field(..., ge=1)
    scene_type: Literal["blender_3d", "manim_2d"]
    duration_sec: float = Field(..., gt=1.0, le=30.0)
    narration_ta: str = Field(..., min_length=1)
    caption_cues: list[str] = Field(..., min_length=1)
    active_checklist_index: int = Field(..., ge=0)
    visual_config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("caption_cues")
    @classmethod
    def validate_kinetic_cues(cls, cues: list[str]) -> list[str]:
        normalized: list[str] = []
        for cue in cues:
            cleaned = " ".join(cue.strip().split())
            if not cleaned:
                continue
            words = cleaned.split()
            if len(words) > 3:
                normalized.extend(_chunk_words_2_to_3(cleaned))
            else:
                normalized.append(cleaned)
        if not normalized:
            raise ValueError("caption_cues must contain at least one non-empty cue")
        return normalized


class ReelScriptPlan(BaseModel):
    """Complete structured plan for a 9:16 Tamil engineering Reel."""

    topic: str = Field(..., min_length=1)
    slug: str = Field(..., min_length=1)
    title_ta: str = Field(..., min_length=1)
    hook_ta: str = Field(..., min_length=1)
    target_duration_sec: float = Field(..., gt=5.0, le=120.0)
    checklist_items: list[ChecklistItem] = Field(..., min_length=2, max_length=6)
    segments: list[SceneSegment] = Field(..., min_length=2)


# Gemini structured-output helper schemas (avoids open-ended dict in JSON schema)
class _GeminiSceneSegment(BaseModel):
    segment_id: int
    scene_type: Literal["blender_3d", "manim_2d"]
    duration_sec: float
    narration_ta: str
    caption_cues: list[str]
    active_checklist_index: int
    blender_config: BlenderVisualConfig | None = None
    manim_config: ManimVisualConfig | None = None


class _GeminiReelPlan(BaseModel):
    title_ta: str
    hook_ta: str
    target_duration_sec: float
    checklist_items: list[ChecklistItem]
    segments: list[_GeminiSceneSegment]


def slugify_topic(topic: str) -> str:
    """Convert an arbitrary topic string into a filesystem-safe ASCII slug."""
    ascii_only = topic.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return slug[:60] or "tamil_engineering_reel"


def generate_script_with_gemini(
    topic: str,
    model_name: str = "gemini-3.5-flash-lite",
) -> ReelScriptPlan:
    """Generate a structured Tamil engineering Reel plan using Google Gemini."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

    from google import genai
    from google.genai import types

    system_instruction = (
        "You are an expert Tamil STEM & mechanical engineering Reel director in the "
        "style of @ullaennairukku ('உள்ளே என்ன இருக்கு?'). "
        "Write crisp, curious, conversational spoken Tamil (தமிழ்) mixed with natural "
        "engineering terms where helpful. Output a 35-45 second 9:16 Reel plan with:\n"
        "1. Exactly 4 progressive checklist_items (short 2-4 word Tamil labels).\n"
        "2. 5 alternating segments mixing 'blender_3d' (3D cutaway views) and "
        "'manim_2d' (2D physics/efficiency/force comparison diagrams).\n"
        "3. For every segment, break the Tamil narration into punchy 2-3 word "
        "caption_cues suitable for large kinetic bottom-third subtitles.\n"
        "4. Populate blender_config for 'blender_3d' segments and manim_config for "
        "'manim_2d' segments."
    )

    prompt = (
        f"Create a complete Tamil 3D engineering explainer Reel plan for the topic:\n"
        f"Topic: {topic}\n\n"
        f"Start with a curiosity hook ('இதற்குள்ளே என்ன இருக்கு தெரியுமா?') and walk "
        f"through the internal working step-by-step matching active_checklist_index 0..3."
    )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=_GeminiReelPlan,
            temperature=0.6,
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response for script generation.")

    raw_plan = _GeminiReelPlan.model_validate_json(response.text)
    max_checklist_idx = max(0, len(raw_plan.checklist_items) - 1)
    segments: list[SceneSegment] = []

    for seg in raw_plan.segments:
        if seg.scene_type == "blender_3d":
            cfg = (seg.blender_config or BlenderVisualConfig()).model_dump()
        else:
            cfg = (seg.manim_config or ManimVisualConfig()).model_dump()

        segments.append(
            SceneSegment(
                segment_id=seg.segment_id,
                scene_type=seg.scene_type,
                duration_sec=max(2.0, min(20.0, seg.duration_sec)),
                narration_ta=seg.narration_ta,
                caption_cues=seg.caption_cues,
                active_checklist_index=max(0, min(max_checklist_idx, seg.active_checklist_index)),
                visual_config=cfg,
            )
        )

    return ReelScriptPlan(
        topic=topic,
        slug=slugify_topic(topic),
        title_ta=raw_plan.title_ta,
        hook_ta=raw_plan.hook_ta,
        target_duration_sec=sum(s.duration_sec for s in segments),
        checklist_items=raw_plan.checklist_items,
        segments=segments,
    )


def generate_offline_plan(topic: str) -> ReelScriptPlan:
    """Deterministic offline Tamil engineering plan when Gemini is skipped or unavailable."""
    slug = slugify_topic(topic)
    checklist_items = [
        ChecklistItem(id=1, label_ta="வெளிப்புற அமைப்பு", label_en="Outer Housing"),
        ChecklistItem(id=2, label_ta="உள்ளே இருக்கும் இயந்திரம்", label_en="Core Mechanism"),
        ChecklistItem(id=3, label_ta="ஆற்றல் மாற்றம்", label_en="Energy Conversion"),
        ChecklistItem(id=4, label_ta="செயல்திறன் ஒப்பீடு", label_en="Efficiency Check"),
    ]

    segments = [
        SceneSegment(
            segment_id=1,
            scene_type="blender_3d",
            duration_sec=6.0,
            narration_ta=(
                f"{topic} பார்க்க சாதாரணமாகத் தெரிந்தாலும், இதற்குள்ளே என்ன நடக்குது தெரியுமா?"
            ),
            caption_cues=[
                "பார்க்க சாதாரணமா",
                "தெரிந்தாலும் உள்ளே",
                "என்ன நடக்குது?",
            ],
            active_checklist_index=0,
            visual_config=BlenderVisualConfig(
                model_filename="sample_model.glb",
                cutaway_axis="X",
                cutaway_depth=0.45,
                orbit_degrees=120.0,
                camera_elevation_deg=18.0,
            ).model_dump(),
        ),
        SceneSegment(
            segment_id=2,
            scene_type="blender_3d",
            duration_sec=7.0,
            narration_ta=(
                "வெளிப்புற கவசத்தை வெட்டிப் பார்த்தால், உள்ளே மிகத் துல்லியமான பாகங்கள் சுழல்கின்றன."
            ),
            caption_cues=[
                "கவசத்தை வெட்டிப்",
                "பார்த்தால் உள்ளே",
                "துல்லிய பாகங்கள்",
            ],
            active_checklist_index=1,
            visual_config=BlenderVisualConfig(
                model_filename="sample_model.glb",
                cutaway_axis="Y",
                cutaway_depth=0.60,
                orbit_degrees=150.0,
                camera_elevation_deg=24.0,
            ).model_dump(),
        ),
        SceneSegment(
            segment_id=3,
            scene_type="manim_2d",
            duration_sec=7.0,
            narration_ta=(
                "உள்ளீடு ஆற்றல் உள்ளே சென்று, அழுத்தம் மற்றும் சுழற்சியால் பயனுள்ள வேலையாக மாறுகிறது."
            ),
            caption_cues=[
                "உள்ளீடு ஆற்றல்",
                "அழுத்தம் சுழற்சியால்",
                "வேலையாக மாறுகிறது",
            ],
            active_checklist_index=2,
            visual_config=ManimVisualConfig(
                diagram_type="force_flow",
                title_ta="ஆற்றல் மாற்றம்",
                steps_ta=["உள்ளீடு", "மைய இயக்கம்", "வெளியீடு"],
            ).model_dump(),
        ),
        SceneSegment(
            segment_id=4,
            scene_type="manim_2d",
            duration_sec=7.0,
            narration_ta=(
                "பழைய வடிவமைப்பை விட புதிய கட்டமைப்பில் ஆற்றல் இழப்பு வெகுவாகக் குறைக்கப்படுகிறது."
            ),
            caption_cues=[
                "பழைய அமைப்பை",
                "விட ஆற்றல்",
                "இழப்பு குறைவு",
            ],
            active_checklist_index=3,
            visual_config=ManimVisualConfig(
                diagram_type="comparison",
                title_ta="செயல்திறன் ஒப்பீடு",
                left_label_ta="பழைய முறை",
                right_label_ta="புதிய முறை",
                left_value=42.0,
                right_value=88.0,
                unit="%",
            ).model_dump(),
        ),
        SceneSegment(
            segment_id=5,
            scene_type="blender_3d",
            duration_sec=6.0,
            narration_ta=(
                "இதனால்தான் இந்த பொறியியல் வடிவமைப்பு தொடர்ந்து சிறப்பாக செயல்படுகிறது!"
            ),
            caption_cues=[
                "இந்த பொறியியல்",
                "வடிவமைப்பு தொடர்ந்து",
                "சிறப்பாக இயங்குது!",
            ],
            active_checklist_index=3,
            visual_config=BlenderVisualConfig(
                model_filename="sample_model.glb",
                cutaway_axis="Z",
                cutaway_depth=0.55,
                orbit_degrees=180.0,
                camera_elevation_deg=22.0,
            ).model_dump(),
        ),
    ]

    return ReelScriptPlan(
        topic=topic,
        slug=slug,
        title_ta=f"உள்ளே என்ன இருக்கு? — {topic}",
        hook_ta="இதற்குள்ளே என்ன இருக்கு தெரியுமா?",
        target_duration_sec=sum(s.duration_sec for s in segments),
        checklist_items=checklist_items,
        segments=segments,
    )


def generate_script_plan(
    topic: str,
    use_mock: bool = False,
    model_name: str = "gemini-3.5-flash-lite",
) -> ReelScriptPlan:
    """Generate a ReelScriptPlan using Gemini when available, or offline fallback."""
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if not use_mock and has_key:
        return generate_script_with_gemini(topic=topic, model_name=model_name)
    return generate_offline_plan(topic=topic)


def save_plan(plan: ReelScriptPlan, out_path: Path) -> Path:
    """Serialize ReelScriptPlan as pretty UTF-8 JSON preserving Tamil characters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def load_plan(path: Path) -> ReelScriptPlan:
    """Load and validate a ReelScriptPlan from JSON."""
    return ReelScriptPlan.model_validate_json(path.read_text(encoding="utf-8"))


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a structured 9:16 Tamil engineering Reel JSON script plan."
    )
    parser.add_argument("--topic", required=True, help="Engineering topic to explain")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: output/<slug>_plan.json)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline Tamil template without calling Gemini API",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.5-flash-lite",
        help="Gemini model name (default: gemini-3.5-flash-lite)",
    )
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    plan = generate_script_plan(topic=args.topic, use_mock=args.mock, model_name=args.model)
    out_path = args.out or Path("output") / f"{plan.slug}_plan.json"
    saved = save_plan(plan, out_path)
    print(f"Saved ReelScriptPlan -> {saved}")
    print(f"Title (TA): {plan.title_ta}")
    print(f"Checklist items: {len(plan.checklist_items)} | Segments: {len(plan.segments)}")
    print(f"Total target duration: {plan.target_duration_sec:.1f}s")


if __name__ == "__main__":
    main()
