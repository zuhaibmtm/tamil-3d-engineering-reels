"""Headless Blender (bpy) 9:16 3D cutaway and camera orbit renderer.

Execute via Blender CLI:
    blender --background --python src/blender_cutaway.py -- \
        --model assets/3d_models/engine.glb --out output/clip_01.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

try:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore
except ImportError:
    bpy = None  # type: ignore
    Vector = None  # type: ignore


def parse_blender_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments placed after '--' when invoked from Blender."""
    args_source = argv if argv is not None else sys.argv
    if "--" in args_source:
        script_args = args_source[args_source.index("--") + 1 :]
    else:
        script_args = args_source[1:]

    parser = argparse.ArgumentParser(
        description="Render a 9:16 (1080x1920) animated Boolean cutaway in Blender."
    )
    parser.add_argument("--model", type=Path, default=None, help="Path to .glb/.gltf model")
    parser.add_argument("--out", type=Path, required=True, help="Output video path (.mp4/.mov)")
    parser.add_argument("--duration", type=float, default=6.0, help="Clip duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--width", type=int, default=1080, help="Render width in pixels")
    parser.add_argument("--height", type=int, default=1920, help="Render height in pixels")
    parser.add_argument(
        "--axis",
        choices=["X", "Y", "Z"],
        default="X",
        help="World axis along which the cutaway cube slices",
    )
    parser.add_argument(
        "--cutaway-depth",
        type=float,
        default=0.55,
        help="Fraction (0.05..0.95) of model dimension sliced away by the cutaway",
    )
    parser.add_argument("--orbit-deg", type=float, default=140.0, help="Camera Z orbit in degrees")
    parser.add_argument(
        "--elevation-deg",
        type=float,
        default=20.0,
        help="Camera elevation angle above horizon in degrees",
    )
    parser.add_argument("--samples", type=int, default=32, help="Render samples")
    parser.add_argument(
        "--engine",
        choices=["AUTO", "EEVEE", "CYCLES"],
        default="AUTO",
        help="AUTO uses Cycles CUDA/OptiX GPU when available, else EEVEE",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Enable film transparency for RGBA compositing",
    )
    parser.add_argument(
        "--demo-procedural",
        action="store_true",
        help="Build a procedural multi-shell engineering core when no .glb is available",
    )

    parsed = parser.parse_args(script_args)
    if not parsed.demo_procedural and parsed.model is None:
        parser.error("Either --model <path.glb> or --demo-procedural must be provided.")
    return parsed


def clear_scene() -> None:
    """Reset Blender to a clean empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles_gpu(
    scene: Any,
    samples: int,
    width: int,
    height: int,
    fps: int,
    transparent: bool,
    allow_cpu_fallback: bool = False,
) -> bool:
    """Configure Cycles on CUDA/OptiX GPU (works headlessly on Colab T4 without X11)."""
    cycles_addon = bpy.context.preferences.addons.get("cycles")
    if cycles_addon is None:
        return False

    prefs = cycles_addon.preferences
    selected_backend = None
    gpu_names: list[str] = []

    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            selected_backend = backend
            gpu_names = [d.name for d in gpus]
            break

    if selected_backend is None and not allow_cpu_fallback:
        return False

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.film_transparent = transparent

    if hasattr(scene, "cycles"):
        scene.cycles.device = "GPU" if selected_backend else "CPU"
        scene.cycles.samples = min(samples, 8) if selected_backend else samples
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.adaptive_threshold = 0.05
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = True
        if selected_backend and hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = True
        if selected_backend == "OPTIX" and hasattr(scene.cycles, "denoiser"):
            denoiser_items = {
                item.identifier for item in scene.cycles.bl_rna.properties["denoiser"].enum_items
            }
            if "OPTIX" in denoiser_items:
                scene.cycles.denoiser = "OPTIX"
        for attr, val in (
            ("max_bounces", 2),
            ("diffuse_bounces", 1),
            ("glossy_bounces", 1),
            ("transmission_bounces", 2),
            ("transparent_max_bounces", 2),
            ("volume_bounces", 0),
        ):
            if hasattr(scene.cycles, attr):
                setattr(scene.cycles, attr, val)
        if hasattr(scene.render, "use_persistent_data"):
            scene.render.use_persistent_data = True

    print(
        f"[Blender] Using Cycles {'GPU (' + selected_backend + ': ' + ', '.join(gpu_names) + ')' if selected_backend else 'CPU'}",
        flush=True,
    )
    return True


def configure_eevee(
    scene: Any,
    samples: int,
    width: int,
    height: int,
    fps: int,
    transparent: bool,
) -> None:
    """Configure EEVEE render engine safely across Blender 3.x / 4.x / 5.x."""
    engine_prop = scene.render.bl_rna.properties["engine"]
    available_engines = {item.identifier for item in engine_prop.enum_items}

    if "BLENDER_EEVEE_NEXT" in available_engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in available_engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        raise RuntimeError(f"No EEVEE render engine available: {sorted(available_engines)}")

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.film_transparent = transparent

    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples


def configure_output_ffmpeg(scene: Any, out_path: Path, transparent: bool) -> None:
    """Configure H.264 MP4 output (or RGBA QuickTime/PNG when transparent)."""
    resolved = out_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(resolved)

    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"

    if transparent:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.ffmpeg.format = "QUICKTIME"
        scene.render.ffmpeg.codec = "PNG"
        return

    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"


def _make_material(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> Any:
    """Create a Principled BSDF material for procedural or cross-section meshes."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = base_color
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metallic
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = roughness
        if emission_color is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
        if emission_strength > 0.0 and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _build_procedural_assembly() -> list[Any]:
    """Create a multi-shell concentric turbine/cylinder assembly for testing."""
    meshes: list[Any] = []

    outer_mat = _make_material(
        "OuterCasingMat",
        base_color=(0.16, 0.21, 0.28, 1.0),
        metallic=0.88,
        roughness=0.28,
    )
    mid_mat = _make_material(
        "InnerChamberMat",
        base_color=(0.04, 0.45, 0.62, 1.0),
        metallic=0.75,
        roughness=0.32,
    )
    core_mat = _make_material(
        "GlowingCoreMat",
        base_color=(1.0, 0.42, 0.0, 1.0),
        metallic=0.2,
        roughness=0.25,
        emission_color=(1.0, 0.42, 0.0, 1.0),
        emission_strength=3.5,
    )

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1.2, depth=2.6, location=(0, 0, 0))
    outer = bpy.context.active_object
    outer.name = "OuterHousing"
    outer.data.materials.append(outer_mat)
    meshes.append(outer)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.82, depth=2.3, location=(0, 0, 0))
    mid = bpy.context.active_object
    mid.name = "TurbineStatorRing"
    mid.data.materials.append(mid_mat)
    meshes.append(mid)

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.38, depth=2.8, location=(0, 0, 0))
    core = bpy.context.active_object
    core.name = "ThermalRotorCore"
    core.data.materials.append(core_mat)
    meshes.append(core)

    for idx in range(6):
        z_pos = -0.9 + idx * 0.36
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.62,
            minor_radius=0.07,
            major_segments=40,
            minor_segments=16,
            location=(0, 0, z_pos),
        )
        ring = bpy.context.active_object
        ring.name = f"CompressorBladeRing_{idx + 1}"
        ring.data.materials.append(mid_mat)
        meshes.append(ring)

    return meshes


def load_or_build_model(model_path: Path | None, demo_procedural: bool) -> list[Any]:
    """Import a .glb/.gltf model or build the procedural engineering assembly."""
    if demo_procedural:
        return _build_procedural_assembly()

    assert model_path is not None
    resolved = model_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"3D model not found: {resolved}")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(resolved))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in GLB/GLTF: {resolved}")
    return meshes


def normalize_meshes_to_origin(
    meshes: list[Any],
    target_size: float = 4.0,
) -> tuple[Vector, Vector]:
    """Center and uniformly scale all imported objects around world origin."""
    bpy.context.view_layer.update()

    all_corners: list[Vector] = []
    for obj in meshes:
        for corner in obj.bound_box:
            all_corners.append(obj.matrix_world @ Vector(corner))

    min_v = Vector(
        (
            min(c.x for c in all_corners),
            min(c.y for c in all_corners),
            min(c.z for c in all_corners),
        )
    )
    max_v = Vector(
        (
            max(c.x for c in all_corners),
            max(c.y for c in all_corners),
            max(c.z for c in all_corners),
        )
    )

    center = (min_v + max_v) * 0.5
    dims = max_v - min_v
    largest_dim = max(dims.x, dims.y, dims.z, 1e-4)
    scale_factor = target_size / largest_dim

    root = bpy.data.objects.new("ModelRoot", None)
    bpy.context.scene.collection.objects.link(root)

    top_level = []
    mesh_set = set(meshes)
    for obj in bpy.data.objects:
        if obj is root:
            continue
        if obj.parent is None and (obj in mesh_set or any(c in mesh_set for c in obj.children_recursive)):
            top_level.append(obj)

    for obj in top_level:
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()

    root.location = -center * scale_factor
    root.scale = (scale_factor, scale_factor, scale_factor)
    bpy.context.view_layer.update()

    norm_corners: list[Vector] = []
    for obj in meshes:
        for corner in obj.bound_box:
            norm_corners.append(obj.matrix_world @ Vector(corner))

    norm_min = Vector(
        (
            min(c.x for c in norm_corners),
            min(c.y for c in norm_corners),
            min(c.z for c in norm_corners),
        )
    )
    norm_max = Vector(
        (
            max(c.x for c in norm_corners),
            max(c.y for c in norm_corners),
            max(c.z for c in norm_corners),
        )
    )
    return norm_min, norm_max


def _set_bezier_interpolation(obj: Any) -> None:
    """Apply smooth Bezier easing to all keyframes on an object (Blender 3.x-5.x)."""
    if not obj.animation_data or not obj.animation_data.action:
        return
    action = obj.animation_data.action
    fcurves: list[Any] = []

    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves:
        fcurves.extend(legacy_fcurves)

    # Blender 5.x slotted actions store curves inside layers -> strips -> channelbags
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for bag in getattr(strip, "channelbags", []):
                fcurves.extend(getattr(bag, "fcurves", []))

    for fcurve in fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"


def setup_animated_cutaway(
    meshes: list[Any],
    norm_min: Vector,
    norm_max: Vector,
    target_size: float,
    axis: str,
    cutaway_depth: float,
    frame_start: int,
    frame_end: int,
) -> Any:
    """Create a Boolean cutaway cube and animate it slicing through the model."""
    cutter_size = target_size * 1.6
    bpy.ops.mesh.primitive_cube_add(size=cutter_size, location=(0.0, 0.0, 0.0))
    cutter = bpy.context.active_object
    cutter.name = "CutawayCutter"
    cutter.display_type = "WIRE"
    cutter.hide_render = True

    cut_mat = _make_material(
        "CutawayCrossSectionMat",
        base_color=(1.0, 0.42, 0.0, 1.0),
        metallic=0.1,
        roughness=0.35,
        emission_color=(1.0, 0.42, 0.0, 1.0),
        emission_strength=1.2,
    )
    cutter.data.materials.append(cut_mat)

    axis_idx = {"X": 0, "Y": 1, "Z": 2}[axis.upper()]
    depth_clamped = max(0.05, min(0.95, cutaway_depth))

    half_cutter = cutter_size * 0.5
    model_max = norm_max[axis_idx]
    model_min = norm_min[axis_idx]
    model_span = max(0.2, model_max - model_min)

    # Cutter inner face sits at (cutter_center - half_cutter).
    # Start just outside model_max, slice inward by depth_clamped of model_span.
    start_pos = model_max + half_cutter + 0.15
    target_slice_plane = model_max - (model_span * depth_clamped)
    mid_pos = target_slice_plane + half_cutter
    end_pos = (model_max - (model_span * min(0.95, depth_clamped + 0.08))) + half_cutter

    for obj in meshes:
        if cut_mat.name not in [m.name for m in obj.data.materials if m is not None]:
            obj.data.materials.append(cut_mat)

        mod = obj.modifiers.new(name="CutawayBoolean", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter

        solver_items = {item.identifier for item in mod.bl_rna.properties["solver"].enum_items}
        for candidate in ("FAST", "FLOAT", "EXACT"):
            if candidate in solver_items:
                mod.solver = candidate
                break

    total_frames = max(2, frame_end - frame_start)
    frame_mid = frame_start + int(total_frames * 0.45)
    frame_hold = frame_start + int(total_frames * 0.85)

    def _set_loc(frame: int, val: float) -> None:
        loc = [0.0, 0.0, 0.0]
        loc[axis_idx] = val
        cutter.location = tuple(loc)
        cutter.keyframe_insert(data_path="location", frame=frame)

    _set_loc(frame_start, start_pos)
    _set_loc(frame_mid, mid_pos)
    _set_loc(frame_hold, mid_pos)
    _set_loc(frame_end, end_pos)
    _set_bezier_interpolation(cutter)

    return cutter


def setup_orbit_camera(
    target_size: float,
    orbit_deg: float,
    elevation_deg: float,
    frame_start: int,
    frame_end: int,
) -> Any:
    """Create a 9:16 portrait camera orbiting smoothly around the model center."""
    pivot = bpy.data.objects.new("CameraPivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    pivot.location = (0.0, 0.0, -0.15)

    cam_data = bpy.data.cameras.new(name="ReelCameraData")
    cam_data.lens = 50.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0

    cam = bpy.data.objects.new("ReelCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.parent = pivot

    # For 9:16 portrait (sensor_width=36mm, lens=50mm), calculate horizontal FOV distance
    # so the normalized 4.0-unit model comfortably fills ~65% of the 1080px width.
    sensor_width = cam_data.sensor_width
    hfov_half = math.atan((sensor_width * 0.5) / cam_data.lens)
    horiz_dist = (target_size * 0.5 / 0.65) / math.tan(hfov_half)

    elev_rad = math.radians(elevation_deg)
    cam.location = (
        0.0,
        -horiz_dist * math.cos(elev_rad),
        horiz_dist * math.sin(elev_rad),
    )

    track = cam.constraints.new(type="TRACK_TO")
    track.target = pivot
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    bpy.context.scene.camera = cam

    pivot.rotation_euler = (0.0, 0.0, math.radians(-orbit_deg * 0.2))
    pivot.keyframe_insert(data_path="rotation_euler", frame=frame_start)
    pivot.rotation_euler = (0.0, 0.0, math.radians(orbit_deg * 0.8))
    pivot.keyframe_insert(data_path="rotation_euler", frame=frame_end)
    _set_bezier_interpolation(pivot)

    return cam


def setup_studio_lighting(transparent: bool) -> None:
    """Set up a dark engineering slate world and 3-point area studio lighting."""
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("EngineeringWorld")
    world = scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.043, 0.059, 0.090, 1.0)  # #0B0F17
        bg.inputs[1].default_value = 0.0 if transparent else 1.0

    def _add_area_light(
        name: str,
        location: tuple[float, float, float],
        energy: float,
        color: tuple[float, float, float],
        size: float,
    ) -> None:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.color = color
        light_data.size = size
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = location

        direction = Vector((0.0, 0.0, 0.0)) - Vector(location)
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    _add_area_light("KeyLight_Warm", (5.5, -5.5, 4.8), energy=650.0, color=(1.0, 0.94, 0.86), size=4.0)
    _add_area_light("RimLight_Cyan", (-5.5, 4.5, 3.2), energy=420.0, color=(0.25, 0.85, 1.0), size=3.5)
    _add_area_light("FillLight_Top", (0.0, -1.5, 7.0), energy=260.0, color=(0.85, 0.92, 1.0), size=5.5)


def main() -> None:
    if bpy is None:
        print(
            "Error: src/blender_cutaway.py must be executed inside Blender:\n"
            "  blender --background --python src/blender_cutaway.py -- "
            "--model <path.glb> --out <out.mp4>",
            file=sys.stderr,
        )
        sys.exit(1)

    args = parse_blender_args()
    clear_scene()

    scene = bpy.context.scene
    frame_start = 1
    frame_end = max(2, int(round(args.duration * args.fps)))
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    used_cycles = False
    if args.engine == "CYCLES":
        used_cycles = configure_cycles_gpu(
            scene=scene,
            samples=args.samples,
            width=args.width,
            height=args.height,
            fps=args.fps,
            transparent=args.transparent,
            allow_cpu_fallback=True,
        )
    elif args.engine == "AUTO":
        used_cycles = configure_cycles_gpu(
            scene=scene,
            samples=args.samples,
            width=args.width,
            height=args.height,
            fps=args.fps,
            transparent=args.transparent,
            allow_cpu_fallback=False,
        )

    if not used_cycles:
        configure_eevee(
            scene=scene,
            samples=args.samples,
            width=args.width,
            height=args.height,
            fps=args.fps,
            transparent=args.transparent,
        )
    configure_output_ffmpeg(scene=scene, out_path=args.out, transparent=args.transparent)

    meshes = load_or_build_model(args.model, demo_procedural=args.demo_procedural)
    target_size = 4.0
    norm_min, norm_max = normalize_meshes_to_origin(meshes, target_size=target_size)

    setup_animated_cutaway(
        meshes=meshes,
        norm_min=norm_min,
        norm_max=norm_max,
        target_size=target_size,
        axis=args.axis,
        cutaway_depth=args.cutaway_depth,
        frame_start=frame_start,
        frame_end=frame_end,
    )
    setup_orbit_camera(
        target_size=target_size,
        orbit_deg=args.orbit_deg,
        elevation_deg=args.elevation_deg,
        frame_start=frame_start,
        frame_end=frame_end,
    )
    setup_studio_lighting(transparent=args.transparent)

    bpy.ops.render.render(animation=True)
    print(f"Rendered Blender cutaway animation -> {args.out}")


if __name__ == "__main__":
    main()
