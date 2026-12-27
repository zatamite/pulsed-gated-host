"""Phase 3: Assemble all 69 real EPFL NeuroMechFly v2 micro-CT .stl parts in
Blender 5.0.1 using rigging.yaml + neutral standing tripod pose
(yaw_roll_pitch.yaml), apply PBR shaders matching visuals.yaml, snap claws to
Z=0.0, export demo/assets/neuromechfly_rigged.glb, and render a verification view.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

REPO = Path(r"C:\AI\riverofconfruitfly")
NMF_DIR = REPO / "data" / "flygym_repo" / "src" / "flygym" / "assets" / "model" / "neuromechfly"
MESH_DIR = NMF_DIR / "meshes" / "simplified_max2000faces"
RIG_YAML = NMF_DIR / "rigging.yaml"
POSE_YAML = NMF_DIR / "pose" / "neutral" / "yaw_roll_pitch.yaml"
OUT_GLB = REPO / "demo" / "assets" / "neuromechfly_rigged.glb"
OUT_CHECK = Path(r"C:\Users\zatam\.gemini\antigravity\brain\0cbc836d-b30a-4fe3-9c5c-1ac7f9e14c42\nmf_standing_rig_check.png")


def parse_rigging(path: Path) -> dict[str, dict]:
    data: dict[str, dict] = {}
    cur = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].rstrip()
        if not line:
            continue
        if not line.startswith(" ") and line.endswith(":"):
            cur = line[:-1].strip()
            data[cur] = {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}
        elif cur and ":" in line:
            k, v = line.strip().split(":", 1)
            if k in ("pos", "quat"):
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)]
                data[cur][k] = nums
    return data


def parse_pose(path: Path) -> dict[str, float]:
    angles: dict[str, float] = {}
    in_sec = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].rstrip()
        if not line:
            continue
        if line.strip() == "joint_angles:":
            in_sec = True
            continue
        if in_sec and ":" in line:
            k, v = line.strip().split(":", 1)
            angles[k.strip()] = float(v.strip())
    return angles


def find_parent(name: str) -> str | None:
    if name == "c_thorax":
        return None
    if name in ("c_head", "c_abdomen12", "l_wing", "r_wing", "l_haltere", "r_haltere"):
        return "c_thorax"
    if name == "c_rostrum":
        return "c_head"
    if name == "c_haustellum":
        return "c_rostrum"
    if name in ("l_eye", "r_eye", "l_pedicel", "r_pedicel"):
        return "c_head"
    if name.endswith("_funiculus"):
        return name.replace("_funiculus", "_pedicel")
    if name.endswith("_arista"):
        return name.replace("_arista", "_funiculus")
    if name == "c_abdomen3":
        return "c_abdomen12"
    if name == "c_abdomen4":
        return "c_abdomen3"
    if name == "c_abdomen5":
        return "c_abdomen4"
    if name == "c_abdomen6":
        return "c_abdomen5"
    # Legs: lf/lm/lh/rf/rm/rh
    for pref in ("lf_", "lm_", "lh_", "rf_", "rm_", "rh_"):
        if name.startswith(pref):
            seg = name[len(pref):]
            chain = ["coxa", "trochanterfemur", "tibia", "tarsus1", "tarsus2", "tarsus3", "tarsus4", "tarsus5"]
            idx = chain.index(seg)
            return "c_thorax" if idx == 0 else pref + chain[idx - 1]
    return "c_thorax"


def make_mat(name: str, rgba: tuple[float, float, float, float], rough: float = 0.42, spec: float = 0.45, alpha: float = 1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if alpha < 0.99:
        bsdf.inputs["Alpha"].default_value = alpha
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.35
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else "OPAQUE"
    return mat


def pick_material(part_name: str, mats: dict[str, bpy.types.Material]):
    if part_name.endswith("_eye"):
        return mats["eye"]
    if part_name.endswith("_wing"):
        return mats["wing"]
    if part_name.endswith("_arista"):
        return mats["arista"]
    if part_name.endswith("_haltere"):
        return mats["haltere"]
    if part_name == "c_abdomen6":
        return mats["abdomen_tip"]
    if part_name.startswith("c_abdomen"):
        return mats["abdomen"]
    if part_name in ("c_head", "c_thorax"):
        return mats["chitin_main"]
    if part_name.endswith("coxa"):
        return mats["leg_dark"]
    if part_name.endswith("tarsus1") or part_name.endswith("tarsus2") or part_name.endswith("tarsus3") or part_name.endswith("tarsus4") or part_name.endswith("tarsus5"):
        return mats["leg_tip"]
    return mats["chitin_leg"]


def find_stl(name: str) -> tuple[Path | None, bool]:
    """Find STL path; for right-side parts missing a dedicated file, mirror l_* across Y."""
    direct = MESH_DIR / f"{name}.stl"
    if direct.exists():
        return direct, False
    if name.startswith("r"):
        l_path = MESH_DIR / f"l{name[1:]}.stl"
        if l_path.exists():
            return l_path, True
    return None, False


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = parse_rigging(RIG_YAML)
    pose_deg = parse_pose(POSE_YAML)

    # Create PBR materials inspired by visuals.yaml + macro photography warmth
    mats = {
        "chitin_main": make_mat("ChitinMain", (0.48, 0.27, 0.08, 1.0), rough=0.34, spec=0.60),
        "abdomen": make_mat("Abdomen", (0.58, 0.36, 0.12, 1.0), rough=0.32, spec=0.55),
        "abdomen_tip": make_mat("AbdomenTip", (0.18, 0.09, 0.03, 1.0), rough=0.30, spec=0.60),
        "eye": make_mat("CompoundEye", (0.76, 0.11, 0.06, 1.0), rough=0.16, spec=0.85),
        "wing": make_mat("WingMembrane", (0.86, 0.90, 0.98, 1.0), rough=0.12, spec=0.85, alpha=0.26),
        "arista": make_mat("Arista", (0.18, 0.12, 0.09, 1.0), rough=0.55, spec=0.25),
        "haltere": make_mat("Haltere", (0.72, 0.56, 0.28, 1.0), rough=0.45, spec=0.40),
        "chitin_leg": make_mat("ChitinLeg", (0.48, 0.30, 0.11, 1.0), rough=0.44, spec=0.45),
        "leg_dark": make_mat("LegDark", (0.34, 0.20, 0.07, 1.0), rough=0.46, spec=0.40),
        "leg_tip": make_mat("LegTip", (0.24, 0.15, 0.06, 1.0), rough=0.50, spec=0.35),
    }

    # Build joint pivot Empties for all 69 parts (mirroring l_* STLs for r_* where needed)
    pivots: dict[str, bpy.types.Object] = {}
    stl_map: dict[str, tuple[Path, bool]] = {}
    meshes: list[bpy.types.Object] = []

    for name, info in rig.items():
        stl, is_mirrored = find_stl(name)
        if stl is None:
            print(f"  [SKIP missing STL] {name}")
            continue
        stl_map[name] = (stl, is_mirrored)
        piv = bpy.data.objects.new(name, None)
        piv.empty_display_size = 0.05
        bpy.context.collection.objects.link(piv)
        piv.location = Vector(info["pos"])
        q = info["quat"]
        piv.rotation_mode = "QUATERNION"
        piv.rotation_quaternion = Quaternion((q[0], q[1], q[2], q[3]))
        pivots[name] = piv

    # Parent hierarchy
    for name, piv in pivots.items():
        par_name = find_parent(name)
        if par_name and par_name in pivots:
            piv.parent = pivots[par_name]

    # Apply neutral standing tripod pose (yaw/roll/pitch with bilateral mirror for right legs)
    def mirror_angle(key: str, deg: float) -> float:
        # Mirror yaw & roll signs on right legs; keep pitch identical
        if key.endswith("-yaw") or key.endswith("-roll"):
            return -deg
        return deg

    joint_rots: dict[str, dict[str, float]] = {}
    for k, deg in pose_deg.items():
        # Format: parent-child-axis
        parts = k.split("-")
        if len(parts) != 3:
            continue
        _, child, axis = parts
        joint_rots.setdefault(child, {})[axis] = deg
        # Mirror left leg -> right leg
        if child.startswith("l") and child[1] in ("f", "m", "h") and child[2] == "_":
            rchild = "r" + child[1:]
            joint_rots.setdefault(rchild, {})[axis] = mirror_angle(k, deg)

    for child, axes in joint_rots.items():
        if child not in pivots:
            continue
        piv = pivots[child]
        base_q = piv.rotation_quaternion.copy()
        yaw = math.radians(axes.get("yaw", 0.0))
        roll = math.radians(axes.get("roll", 0.0))
        pitch = math.radians(axes.get("pitch", 0.0))
        # Exact FlyGym RotationAxis mapping (anatomy.py):
        #   yaw = X (1,0,0), roll = Z (0,0,1), pitch = Y (0,1,0)
        pose_m = (
            Matrix.Rotation(yaw, 4, "X")
            @ Matrix.Rotation(roll, 4, "Z")
            @ Matrix.Rotation(pitch, 4, "Y")
        )
        piv.rotation_quaternion = base_q @ pose_m.to_quaternion()

    # Import STL meshes (scale 1000x meters->mm to match rigging.yaml!), mirror Y if r_*
    for name, piv in pivots.items():
        stl, is_mirrored = stl_map[name]
        bpy.ops.wm.stl_import(filepath=str(stl))
        obj = bpy.context.selected_objects[0]
        obj.name = f"mesh_{name}"
        obj.data.name = f"geom_{name}"
        # Scale mesh vertices from meters to mm + flip Y if mirrored right-side STL
        sy = -1000.0 if is_mirrored else 1000.0
        for vert in obj.data.vertices:
            vert.co.x *= 1000.0
            vert.co.y *= sy
            vert.co.z *= 1000.0
        if is_mirrored:
            obj.data.flip_normals()
        obj.data.update()
        # Smooth shade
        for poly in obj.data.polygons:
            poly.use_smooth = True
        obj.data.materials.clear()
        obj.data.materials.append(pick_material(name, mats))
        obj.parent = piv
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.location = (0, 0, 0)
        obj.rotation_euler = (0, 0, 0)
        obj.scale = (1, 1, 1)
        meshes.append(obj)

    bpy.context.view_layer.update()

    # Snap lowest tarsal vertex cleanly to Z = 0.0 by lifting root c_thorax
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x); mn.y = min(mn.y, wc.y); mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x); mx.y = max(mx.y, wc.y); mx.z = max(mx.z, wc.z)
    root = pivots["c_thorax"]
    root.location.z -= mn.z
    bpy.context.view_layer.update()
    center = Vector(((mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, (mx.z - mn.z) * 0.45))
    print(f"Assembled {len(pivots)} joint pivots + {len(meshes)} meshes | raw_z=[{mn.z:.3f},{mx.z:.3f}] -> height={mx.z-mn.z:.3f}mm | size=({mx.x-mn.x:.2f}x{mx.y-mn.y:.2f}x{mx.z-mn.z:.2f})")

    # Export glTF/GLB preserving exact joint hierarchy for procedural Three.js animation
    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_materials="EXPORT",
    )
    print(f"[OK] Exported GLB: {OUT_GLB} ({OUT_GLB.stat().st_size / (1024*1024):.2f} MB)")

    # Quick CPU-only studio verification render (3/4 standing pose check)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 960
    scene.render.resolution_y = 640
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.08, 0.11, 0.17, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Ground disk to visually confirm claw contact at Z=0
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=5.0, fill_type="NGON", location=(0, 0, 0))
    ground = bpy.context.active_object
    gmat = make_mat("Floor", (0.16, 0.20, 0.28, 1.0), rough=0.72, spec=0.25)
    ground.data.materials.append(gmat)

    def add_area(loc, energy, size, target=(0, 0, 1.1), col=(1, 1, 1)):
        bpy.ops.object.light_add(type="AREA", location=loc)
        l = bpy.context.active_object
        l.data.energy = energy
        l.data.size = size
        l.data.color = col
        d = Vector(target) - l.location
        l.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    add_area((4.5, -4.0, 4.8), 180.0, 3.0, col=(1.0, 0.96, 0.90))
    add_area((-4.0, 3.5, 3.2), 110.0, 2.5, col=(0.75, 0.88, 1.0))
    add_area((0.0, 4.5, 2.0), 80.0, 2.0, col=(0.95, 0.80, 0.65))

    bpy.ops.object.camera_add(location=(center.x + 4.4, center.y - 4.4, center.z + 2.1))
    cam = bpy.context.active_object
    d = center - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 50
    scene.camera = cam
    scene.render.filepath = str(OUT_CHECK)
    bpy.ops.render.render(write_still=True)
    print(f"[OK] Saved rig check render: {OUT_CHECK}")


if __name__ == "__main__":
    main()
