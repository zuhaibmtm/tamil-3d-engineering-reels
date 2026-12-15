"""Pillow + faster-whisper + MoviePy compositor for 9:16 Tamil engineering Reels.

Layers:
1. Base 3D cutaway clips (Blender) & transparent 2D physics clips (Manim over grid)
2. Top-left progressive Tamil checklist HUD rendered via Pillow
3. Kinetic 2-3 word bold outlined Tamil captions synced via faster-whisper timestamps
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont, features

try:
    import skia  # type: ignore
    import uharfbuzz as hb  # type: ignore

    HARFBUZZ_SKIA_AVAILABLE = True
except ImportError:
    skia = None  # type: ignore
    hb = None  # type: ignore
    HARFBUZZ_SKIA_AVAILABLE = False

from src.script_generator import ChecklistItem, ReelScriptPlan

logger = logging.getLogger(__name__)

CANVAS_SIZE: tuple[int, int] = (1080, 1920)
_RAQM_WARNED = False
_HB_CACHE: dict[Path, tuple[Any, Any, int]] = {}
_SKIA_TF_CACHE: dict[Path, Any] = {}


@dataclass(slots=True)
class WordTimestamp:
    """Single word timing extracted from ASR."""

    word: str
    start: float
    end: float


@dataclass(slots=True)
class CaptionCueTiming:
    """Timed 2-3 word Tamil caption overlay cue."""

    text: str
    start: float
    end: float


def resolve_tamil_font(font_path: Path | None = None) -> Path:
    """Locate static NotoSansTamil-Bold.ttf or fall back to Windows Tamil system fonts."""
    project_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    if font_path is not None:
        candidates.append(font_path)

    static_bold = project_root / "assets" / "fonts" / "static" / "NotoSansTamil-Bold.ttf"
    primary = project_root / "assets" / "fonts" / "NotoSansTamil-Bold.ttf"
    candidates.extend([static_bold, primary])
    candidates.extend(
        [
            Path(r"C:\Windows\Fonts\NirmalaB.ttf"),
            Path(r"C:\Windows\Fonts\Nirmala.ttf"),
            Path(r"C:\Windows\Fonts\latha.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSansTamil-Bold.ttf"),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            if candidate not in (static_bold, primary) and (font_path is None or candidate != font_path):
                logger.warning(
                    "NotoSansTamil-Bold.ttf not found at %s; using fallback font %s",
                    primary,
                    candidate,
                )
            return candidate

    raise FileNotFoundError(
        f"No Tamil font found. Place NotoSansTamil-Bold.ttf at {primary}."
    )


def load_tamil_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    """Load a FreeType font using RAQM/HarfBuzz shaping when available."""
    global _RAQM_WARNED
    if features.check("raqm"):
        return ImageFont.truetype(
            str(font_path),
            size=size,
            layout_engine=ImageFont.Layout.RAQM,
        )

    if not _RAQM_WARNED:
        logger.warning(
            "Pillow libraqm support is unavailable (PIL.features.check('raqm') == False). "
            "Tamil vowel ligatures/combining marks may render unshaped until libraqm/HarfBuzz "
            "DLLs (fribidi-0.dll, libharfbuzz-0.dll, libraqm.dll) are installed."
        )
        _RAQM_WARNED = True

    return ImageFont.truetype(str(font_path), size=size)


def _get_hb_font(font_path: Path) -> tuple[Any, int]:
    """Load and cache a HarfBuzz font and its units-per-EM."""
    resolved = font_path.resolve()
    cached = _HB_CACHE.get(resolved)
    if cached is not None:
        return cached[1], cached[2]
    blob = hb.Blob.from_file_path(str(resolved))
    face = hb.Face(blob)
    hb_font = hb.Font(face)
    upem = int(face.upem)
    _HB_CACHE[resolved] = (face, hb_font, upem)
    return hb_font, upem


def _get_skia_font(font_path: Path, size: int) -> Any:
    """Load and cache a Skia font for glyph rendering."""
    resolved = font_path.resolve()
    tf = _SKIA_TF_CACHE.get(resolved)
    if tf is None:
        tf = skia.Typeface.MakeFromFile(str(resolved))
        _SKIA_TF_CACHE[resolved] = tf
    sf = skia.Font(tf, float(size))
    sf.setSubpixel(True)
    sf.setEdging(skia.Font.Edging.kAntiAlias)
    return sf


def _shape_text_hb_skia(
    text: str,
    font_path: Path,
    size: int,
) -> tuple[Any, float, float, float]:
    """Shape Unicode text with HarfBuzz and return (TextBlob, width, ascent, descent)."""
    hb_font, upem = _get_hb_font(font_path)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font, buf)

    sf = _get_skia_font(font_path, size)
    metrics = sf.getMetrics()
    ascent = float(-metrics.fAscent)
    descent = float(metrics.fDescent)

    infos = buf.glyph_infos
    positions = buf.glyph_positions
    if not infos:
        return None, 0.0, ascent, descent

    scale = float(size) / float(upem)
    glyphs: list[int] = []
    pts: list[Any] = []
    cursor_x = 0.0
    for info, pos in zip(infos, positions):
        glyphs.append(info.codepoint)
        pts.append(skia.Point(cursor_x + pos.x_offset * scale, -pos.y_offset * scale))
        cursor_x += pos.x_advance * scale

    builder = skia.TextBlobBuilder()
    builder.allocRunPos(sf, glyphs, pts)
    return builder.make(), cursor_x, ascent, descent


def _measure_text_auto(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path,
    size: int,
    stroke_width: int = 0,
) -> tuple[int, int]:
    """Measure text using HarfBuzz+Skia when available, else Pillow."""
    if HARFBUZZ_SKIA_AVAILABLE:
        _, adv_w, ascent, descent = _shape_text_hb_skia(text, font_path, size)
        return int(round(adv_w)) + stroke_width * 2, int(round(ascent + descent)) + stroke_width * 2
    font = load_tamil_font(font_path, size=size)
    return _measure_text(draw, text, font, stroke_width=stroke_width)


def _wrap_text_auto(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path,
    size: int,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        w, _ = _measure_text_auto(draw, candidate, font_path, size, stroke_width=stroke_width)
        if w <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_text_auto(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font_path: Path,
    size: int,
    fill: tuple[int, int, int, int],
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int, int] = (0, 0, 0, 255),
) -> None:
    """Render shaped Tamil text onto RGBA canvas via HarfBuzz+Skia (or Pillow fallback)."""
    if not text:
        return
    if not HARFBUZZ_SKIA_AVAILABLE:
        font = load_tamil_font(font_path, size=size)
        draw.text(
            xy,
            text,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill if stroke_width > 0 else None,
        )
        return

    blob, adv_w, ascent, descent = _shape_text_hb_skia(text, font_path, size)
    if blob is None:
        return

    pad = max(6, stroke_width + 6)
    surf_w = max(4, int(round(adv_w)) + pad * 2)
    surf_h = max(4, int(round(ascent + descent)) + pad * 2)
    info = skia.ImageInfo.Make(
        surf_w,
        surf_h,
        skia.kRGBA_8888_ColorType,
        skia.kUnpremul_AlphaType,
    )
    surface = skia.Surface.MakeRaster(info)
    sk_canvas = surface.getCanvas()
    sk_canvas.clear(skia.Color4f(0, 0, 0, 0))

    baseline_y = float(pad) + ascent
    origin_x = float(pad)

    if stroke_width > 0:
        sr, sg, sb, sa = stroke_fill
        stroke_paint = skia.Paint(
            AntiAlias=True,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(stroke_width * 2),
            StrokeJoin=skia.Paint.kRound_Join,
            StrokeCap=skia.Paint.kRound_Cap,
            Color=skia.ColorSetARGB(sa, sr, sg, sb),
        )
        sk_canvas.drawTextBlob(blob, origin_x, baseline_y, stroke_paint)

    fr, fg, fb, fa = fill
    fill_paint = skia.Paint(
        AntiAlias=True,
        Style=skia.Paint.kFill_Style,
        Color=skia.ColorSetARGB(fa, fr, fg, fb),
    )
    sk_canvas.drawTextBlob(blob, origin_x, baseline_y, fill_paint)

    arr = surface.toarray()
    text_img = Image.fromarray(arr, mode="RGBA")
    dest_x = xy[0] - pad
    dest_y = xy[1] - pad
    # Clip safely if near canvas edge
    if dest_x >= 0 and dest_y >= 0:
        canvas.alpha_composite(text_img, dest=(dest_x, dest_y))
    else:
        tmp = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        tmp.paste(text_img, (dest_x, dest_y))
        canvas.alpha_composite(tmp)


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    stroke_width: int = 0,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        w, _ = _measure_text(draw, candidate, font, stroke_width=stroke_width)
        if w <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def render_dark_engineering_grid(size: tuple[int, int] = CANVAS_SIZE) -> Image.Image:
    """Create a dark blueprint/engineering slate backdrop with subtle grid lines."""
    width, height = size
    img = Image.new("RGBA", size, (11, 15, 23, 255))
    draw = ImageDraw.Draw(img)

    # Minor & major blueprint grid
    minor_step = 45
    major_step = 180
    for x in range(0, width, minor_step):
        color = (26, 42, 62, 130) if x % major_step == 0 else (18, 28, 42, 95)
        draw.line([(x, 0), (x, height)], fill=color, width=1)
    for y in range(0, height, minor_step):
        color = (26, 42, 62, 130) if y % major_step == 0 else (18, 28, 42, 95)
        draw.line([(0, y), (width, y)], fill=color, width=1)

    # Corner technical framing ticks
    accent = (0, 229, 255, 90)
    margin = 28
    tick = 32
    draw.line([(margin, margin), (margin + tick, margin)], fill=accent, width=2)
    draw.line([(margin, margin), (margin, margin + tick)], fill=accent, width=2)
    draw.line([(width - margin - tick, margin), (width - margin, margin)], fill=accent, width=2)
    draw.line([(width - margin, margin), (width - margin, margin + tick)], fill=accent, width=2)
    draw.line([(margin, height - margin), (margin + tick, height - margin)], fill=accent, width=2)
    draw.line([(margin, height - margin - tick), (margin, height - margin)], fill=accent, width=2)
    draw.line([(width - margin - tick, height - margin), (width - margin, height - margin)], fill=accent, width=2)
    draw.line([(width - margin, height - margin - tick), (width - margin, height - margin)], fill=accent, width=2)

    return img


def render_checklist_hud(
    checklist_items: Sequence[ChecklistItem | dict[str, Any]],
    active_index: int,
    title_ta: str,
    font_path: Path,
    size: tuple[int, int] = CANVAS_SIZE,
) -> Image.Image:
    """Render a frosted top-left progressive Tamil checklist HUD on an RGBA canvas."""
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    card_x = 42
    card_y = 110
    card_w = 620
    pad_x = 24
    pad_y = 20

    header_size = 24
    item_size = 25

    normalized_items: list[tuple[str, str]] = []
    for item in checklist_items:
        if isinstance(item, ChecklistItem):
            normalized_items.append((item.label_ta, item.label_en))
        else:
            normalized_items.append((str(item.get("label_ta", "")), str(item.get("label_en", ""))))

    row_h = 54
    header_h = 46
    card_h = pad_y * 2 + header_h + len(normalized_items) * row_h + 6

    # Frosted dark HUD card with cyan border
    draw.rounded_rectangle(
        [card_x, card_y, card_x + card_w, card_y + card_h],
        radius=22,
        fill=(12, 18, 28, 212),
        outline=(0, 229, 255, 160),
        width=2,
    )

    # Header badge text
    header_label = title_ta.strip() or "உள்ளே என்ன இருக்கு?"
    # Keep header concise inside the HUD card
    header_lines = _wrap_text_auto(draw, header_label, font_path, header_size, card_w - pad_x * 2)
    header_display = header_lines[0] if header_lines else header_label
    _draw_text_auto(
        canvas,
        draw,
        (card_x + pad_x, card_y + pad_y),
        header_display,
        font_path=font_path,
        size=header_size,
        fill=(0, 229, 255, 255),
    )

    divider_y = card_y + pad_y + 36
    draw.line(
        [(card_x + pad_x, divider_y), (card_x + card_w - pad_x, divider_y)],
        fill=(0, 229, 255, 70),
        width=1,
    )

    list_top = divider_y + 14
    for idx, (label_ta, _) in enumerate(normalized_items):
        row_y = list_top + idx * row_h
        is_done = idx < active_index
        is_active = idx == active_index

        if is_active:
            draw.rounded_rectangle(
                [card_x + 12, row_y - 4, card_x + card_w - 12, row_y + 42],
                radius=12,
                fill=(255, 140, 0, 52),
                outline=(255, 180, 40, 200),
                width=2,
            )

        icon_cx = card_x + pad_x + 14
        icon_cy = row_y + 19
        r = 12

        if is_done:
            draw.ellipse(
                [icon_cx - r, icon_cy - r, icon_cx + r, icon_cy + r],
                fill=(34, 197, 94, 240),
            )
            # Vector checkmark (avoids font glyph fallback issues)
            draw.line(
                [
                    (icon_cx - 6, icon_cy + 1),
                    (icon_cx - 1, icon_cy + 6),
                    (icon_cx + 7, icon_cy - 5),
                ],
                fill=(255, 255, 255, 255),
                width=3,
            )
            text_color = (210, 224, 235, 235)
        elif is_active:
            draw.ellipse(
                [icon_cx - r, icon_cy - r, icon_cx + r, icon_cy + r],
                fill=(255, 140, 0, 255),
                outline=(255, 230, 150, 255),
                width=2,
            )
            draw.ellipse(
                [icon_cx - 4, icon_cy - 4, icon_cx + 4, icon_cy + 4],
                fill=(255, 255, 255, 255),
            )
            text_color = (255, 255, 255, 255)
        else:
            draw.ellipse(
                [icon_cx - r, icon_cy - r, icon_cx + r, icon_cy + r],
                outline=(110, 128, 152, 180),
                width=2,
            )
            text_color = (145, 163, 184, 205)

        text_x = icon_cx + 24
        max_text_w = (card_x + card_w - pad_x) - text_x
        wrapped = _wrap_text_auto(draw, label_ta, font_path, item_size, max_text_w)
        line = wrapped[0] if wrapped else label_ta
        _draw_text_auto(
            canvas,
            draw,
            (text_x, row_y + 4),
            line,
            font_path=font_path,
            size=item_size,
            fill=text_color,
        )

    return canvas


def render_caption_overlay(
    text_ta: str,
    font_path: Path,
    size: tuple[int, int] = CANVAS_SIZE,
    highlight_color: tuple[int, int, int, int] = (255, 214, 10, 255),
) -> Image.Image:
    """Render bold outlined 2-3 word Tamil kinetic caption in the lower-third safe zone."""
    width, height = size
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    cleaned = " ".join(text_ta.strip().split())
    if not cleaned:
        return canvas

    max_line_w = int(width * 0.84)
    stroke_w = 8
    chosen_size = 78
    lines = [cleaned]

    for pt_size in (78, 70, 62, 54):
        w, _ = _measure_text_auto(draw, cleaned, font_path, pt_size, stroke_width=stroke_w)
        if w <= max_line_w:
            chosen_size = pt_size
            lines = [cleaned]
            break
        wrapped = _wrap_text_auto(draw, cleaned, font_path, pt_size, max_line_w, stroke_width=stroke_w)
        if len(wrapped) <= 2 and all(
            _measure_text_auto(draw, ln, font_path, pt_size, stroke_width=stroke_w)[0] <= max_line_w
            for ln in wrapped
        ):
            chosen_size = pt_size
            lines = wrapped
            break
    else:
        chosen_size = 54
        lines = _wrap_text_auto(draw, cleaned, font_path, chosen_size, max_line_w, stroke_width=stroke_w)

    line_heights: list[int] = []
    line_widths: list[int] = []
    for ln in lines:
        lw, lh = _measure_text_auto(draw, ln, font_path, chosen_size, stroke_width=stroke_w)
        line_widths.append(lw)
        line_heights.append(lh)

    line_gap = 14
    total_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    # Centered around y ≈ 1380 (safely above Instagram/YouTube Shorts bottom overlays)
    center_y = int(height * 0.72)
    cur_y = center_y - total_h // 2

    for idx, ln in enumerate(lines):
        lw = line_widths[idx]
        lh = line_heights[idx]
        x = (width - lw) // 2

        # Soft drop shadow
        _draw_text_auto(
            canvas,
            draw,
            (x + 4, cur_y + 6),
            ln,
            font_path=font_path,
            size=chosen_size,
            fill=(0, 0, 0, 175),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 175),
        )
        # Main bold outlined text
        _draw_text_auto(
            canvas,
            draw,
            (x, cur_y),
            ln,
            font_path=font_path,
            size=chosen_size,
            fill=highlight_color if idx == 0 else (255, 255, 255, 255),
            stroke_width=stroke_w,
            stroke_fill=(8, 10, 14, 255),
        )
        cur_y += lh + line_gap

    return canvas


def extract_word_timestamps(
    audio_path: Path,
    language: str = "ta",
    model_size: str = "small",
    device: str = "auto",
) -> list[WordTimestamp]:
    """Extract word-level timestamps from narration audio using faster-whisper."""
    from faster_whisper import WhisperModel

    compute_type = "int8" if device == "cpu" else "default"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )

    words: list[WordTimestamp] = []
    for seg in segments:
        if not getattr(seg, "words", None):
            continue
        for w in seg.words:
            token = (w.word or "").strip()
            if token:
                words.append(
                    WordTimestamp(
                        word=token,
                        start=float(w.start),
                        end=max(float(w.end), float(w.start) + 0.08),
                    )
                )
    return words


def group_words_into_cues(
    words: Sequence[WordTimestamp],
    min_words: int = 2,
    max_words: int = 3,
    max_chars: int = 26,
) -> list[CaptionCueTiming]:
    """Group Whisper word timestamps into punchy 2-3 word kinetic caption cues."""
    cues: list[CaptionCueTiming] = []
    buf: list[WordTimestamp] = []

    def _flush() -> None:
        if not buf:
            return
        cues.append(
            CaptionCueTiming(
                text=" ".join(w.word for w in buf),
                start=buf[0].start,
                end=max(buf[-1].end, buf[0].start + 0.25),
            )
        )
        buf.clear()

    for w in words:
        buf.append(w)
        joined_len = sum(len(x.word) for x in buf) + max(0, len(buf) - 1)
        if len(buf) >= max_words or (len(buf) >= min_words and joined_len >= max_chars):
            _flush()

    _flush()
    return cues


def build_aligned_caption_timings(
    plan: ReelScriptPlan,
    segment_timings: Sequence[tuple[float, float]],
    whisper_words: Sequence[WordTimestamp] | None = None,
    prefer_script_text: bool = True,
) -> list[CaptionCueTiming]:
    """Align Tamil 2-3 word captions to Whisper word timestamps or segment durations."""
    if whisper_words and not prefer_script_text:
        return group_words_into_cues(whisper_words)

    cues_out: list[CaptionCueTiming] = []
    for seg, (seg_start, seg_end) in zip(plan.segments, segment_timings):
        seg_cues = seg.caption_cues or [seg.narration_ta]
        seg_dur = max(0.5, seg_end - seg_start)

        # Find Whisper speech window inside this segment if available
        active_start = seg_start
        active_end = seg_end
        if whisper_words:
            seg_words = [
                w
                for w in whisper_words
                if w.end > seg_start - 0.15 and w.start < seg_end + 0.15
            ]
            if seg_words:
                active_start = max(seg_start, seg_words[0].start)
                active_end = min(seg_end, seg_words[-1].end)
                if active_end - active_start < 0.4:
                    active_start, active_end = seg_start, seg_end

        active_dur = max(0.4, active_end - active_start)
        weights = [max(1, len(c.strip())) for c in seg_cues]
        total_weight = float(sum(weights))

        cursor = active_start
        for idx, (cue_text, weight) in enumerate(zip(seg_cues, weights)):
            slice_dur = active_dur * (weight / total_weight)
            end_t = active_end if idx == len(seg_cues) - 1 else min(active_end, cursor + slice_dur)
            cues_out.append(
                CaptionCueTiming(
                    text=cue_text,
                    start=cursor,
                    end=max(cursor + 0.25, end_t),
                )
            )
            cursor = end_t

        # Guard if segment duration had zero speech
        if seg_dur <= 0:
            continue

    return cues_out


def render_hud_preview_frame(
    plan: ReelScriptPlan,
    out_png: Path,
    font_path: Path | None = None,
    segment_index: int = 1,
) -> Path:
    """Render a 1080x1920 Pillow PNG preview showing grid + HUD + Tamil caption."""
    resolved_font = resolve_tamil_font(font_path)
    safe_idx = max(0, min(len(plan.segments) - 1, segment_index))
    seg = plan.segments[safe_idx]

    base = render_dark_engineering_grid(CANVAS_SIZE)
    hud = render_checklist_hud(
        checklist_items=plan.checklist_items,
        active_index=seg.active_checklist_index,
        title_ta=plan.title_ta,
        font_path=resolved_font,
        size=CANVAS_SIZE,
    )
    sample_caption = seg.caption_cues[0] if seg.caption_cues else plan.hook_ta
    caption = render_caption_overlay(
        text_ta=sample_caption,
        font_path=resolved_font,
        size=CANVAS_SIZE,
    )

    composed = Image.alpha_composite(base, hud)
    composed = Image.alpha_composite(composed, caption)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_png, format="PNG")
    return out_png


# --- MoviePy v2.x / v1.x compatibility helpers ---
def _import_moviepy() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from moviepy import (  # type: ignore
            AudioFileClip,
            CompositeVideoClip,
            ImageClip,
            VideoFileClip,
            concatenate_videoclips,
        )
    except ImportError:
        from moviepy.editor import (  # type: ignore
            AudioFileClip,
            CompositeVideoClip,
            ImageClip,
            VideoFileClip,
            concatenate_videoclips,
        )
    return AudioFileClip, CompositeVideoClip, ImageClip, VideoFileClip, concatenate_videoclips


def _with_start(clip: Any, t: float) -> Any:
    return clip.with_start(t) if hasattr(clip, "with_start") else clip.set_start(t)


def _with_duration(clip: Any, d: float) -> Any:
    return clip.with_duration(d) if hasattr(clip, "with_duration") else clip.set_duration(d)


def _with_position(clip: Any, pos: Any) -> Any:
    return clip.with_position(pos) if hasattr(clip, "with_position") else clip.set_position(pos)


def _with_audio(clip: Any, audio: Any) -> Any:
    return clip.with_audio(audio) if hasattr(clip, "with_audio") else clip.set_audio(audio)


def _subclip(clip: Any, start: float, end: float) -> Any:
    return clip.subclipped(start, end) if hasattr(clip, "subclipped") else clip.subclip(start, end)


def _resized(clip: Any, newsize: tuple[int, int]) -> Any:
    return clip.resized(newsize) if hasattr(clip, "resized") else clip.resize(newsize)


def _fit_clip_to_canvas(
    clip: Any,
    target_duration: float,
    target_size: tuple[int, int] = CANVAS_SIZE,
) -> Any:
    if tuple(clip.size) != target_size:
        clip = _resized(clip, target_size)

    if clip.duration > target_duration + 0.04:
        clip = _subclip(clip, 0, target_duration)
    elif clip.duration < target_duration - 0.04:
        # Hold last frame cleanly when clip is slightly shorter than audio narration
        freeze = _with_duration(clip.to_ImageClip(t=max(0.0, clip.duration - 0.05)), target_duration - clip.duration)
        _, _, _, _, concatenate_videoclips = _import_moviepy()
        clip = concatenate_videoclips([clip, freeze], method="compose")

    return _with_duration(clip, target_duration)


def _build_placeholder_segment_clip(
    seg_label: str,
    scene_type: str,
    duration: float,
    font_path: Path,
) -> Any:
    import numpy as np

    _, _, ImageClip, _, _ = _import_moviepy()
    img = render_dark_engineering_grid(CANVAS_SIZE)
    draw = ImageDraw.Draw(img)
    badge_font = load_tamil_font(font_path, size=36)
    sub_font = load_tamil_font(font_path, size=26)

    draw.rounded_rectangle(
        [140, 760, 940, 1140],
        radius=28,
        fill=(18, 28, 44, 220),
        outline=(0, 229, 255, 180),
        width=3,
    )
    draw.text((220, 840), f"[{scene_type.upper()}]", font=badge_font, fill=(0, 229, 255, 255))
    lines = _wrap_text_to_width(draw, seg_label, sub_font, 720)
    y = 920
    for ln in lines[:3]:
        draw.text((220, y), ln, font=sub_font, fill=(235, 242, 250, 255))
        y += 44

    return _with_duration(ImageClip(np.array(img.convert("RGB"))), duration)


def compose_reel(
    plan: ReelScriptPlan,
    segment_clips: Sequence[Path | None],
    segment_durations: Sequence[float],
    audio_path: Path | None,
    out_path: Path,
    font_path: Path | None = None,
    whisper_model: str = "small",
    use_whisper: bool = True,
    prefer_script_text: bool = True,
    fps: int = 30,
) -> Path:
    """Composite base clips, progressive top-left HUD, and kinetic Tamil captions."""
    import numpy as np

    AudioFileClip, CompositeVideoClip, ImageClip, VideoFileClip, concatenate_videoclips = (
        _import_moviepy()
    )

    resolved_font = resolve_tamil_font(font_path)
    opened_clips: list[Any] = []
    base_segments: list[Any] = []
    grid_rgb = np.array(render_dark_engineering_grid(CANVAS_SIZE).convert("RGB"))

    try:
        for seg, clip_path, dur in zip(plan.segments, segment_clips, segment_durations):
            if clip_path is None or not clip_path.exists():
                base_segments.append(
                    _build_placeholder_segment_clip(
                        seg_label=seg.narration_ta,
                        scene_type=seg.scene_type,
                        duration=dur,
                        font_path=resolved_font,
                    )
                )
                continue

            has_alpha = clip_path.suffix.lower() == ".mov"
            raw_clip = VideoFileClip(str(clip_path), has_mask=has_alpha)
            opened_clips.append(raw_clip)
            fitted = _fit_clip_to_canvas(raw_clip, target_duration=dur, target_size=CANVAS_SIZE)

            if has_alpha:
                bg_clip = _with_duration(ImageClip(grid_rgb), dur)
                comp_seg = _with_duration(CompositeVideoClip([bg_clip, fitted], size=CANVAS_SIZE), dur)
                base_segments.append(comp_seg)
            else:
                base_segments.append(fitted)

        base_timeline = concatenate_videoclips(base_segments, method="compose")

        # Compute exact timeline spans for each segment
        segment_timings: list[tuple[float, float]] = []
        cursor = 0.0
        for dur in segment_durations:
            segment_timings.append((cursor, cursor + dur))
            cursor += dur

        overlay_layers: list[Any] = [base_timeline]

        # Layer progressive top-left checklist HUD per segment
        for seg, (t_start, t_end) in zip(plan.segments, segment_timings):
            hud_img = render_checklist_hud(
                checklist_items=plan.checklist_items,
                active_index=seg.active_checklist_index,
                title_ta=plan.title_ta,
                font_path=resolved_font,
                size=CANVAS_SIZE,
            )
            hud_clip = ImageClip(np.array(hud_img))
            hud_clip = _with_start(_with_duration(_with_position(hud_clip, (0, 0)), t_end - t_start), t_start)
            overlay_layers.append(hud_clip)

        # Extract word timestamps via faster-whisper if narration audio exists
        whisper_words: list[WordTimestamp] | None = None
        if use_whisper and audio_path is not None and audio_path.exists():
            try:
                whisper_words = extract_word_timestamps(
                    audio_path=audio_path,
                    language="ta",
                    model_size=whisper_model,
                )
            except Exception as exc:
                logger.warning("faster-whisper alignment failed (%s); using duration timing.", exc)
                whisper_words = None

        caption_timings = build_aligned_caption_timings(
            plan=plan,
            segment_timings=segment_timings,
            whisper_words=whisper_words,
            prefer_script_text=prefer_script_text,
        )

        for cue in caption_timings:
            cap_img = render_caption_overlay(
                text_ta=cue.text,
                font_path=resolved_font,
                size=CANVAS_SIZE,
            )
            cap_clip = ImageClip(np.array(cap_img))
            cap_clip = _with_start(
                _with_duration(_with_position(cap_clip, (0, 0)), max(0.2, cue.end - cue.start)),
                cue.start,
            )
            overlay_layers.append(cap_clip)

        final_video = CompositeVideoClip(overlay_layers, size=CANVAS_SIZE)
        audio_clip = None
        if audio_path is not None and audio_path.exists():
            audio_clip = AudioFileClip(str(audio_path))
            opened_clips.append(audio_clip)
            final_dur = min(final_video.duration, audio_clip.duration) if final_video.duration else audio_clip.duration
            final_video = _with_audio(_with_duration(final_video, final_dur), _subclip(audio_clip, 0, final_dur))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_video.write_videofile(
            str(out_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac" if audio_clip is not None else None,
            preset="medium",
            threads=4,
        )
        return out_path
    finally:
        for clip in opened_clips:
            try:
                clip.close()
            except Exception:
                pass
