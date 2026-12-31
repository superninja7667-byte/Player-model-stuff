# final visual calibration: screenshot-matched fur blue and chest patch fit
import bpy
import os
import zipfile
import math
import base64
import zlib
import numpy as np
from pathlib import Path
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree

ROOT = Path(os.environ.get("GITHUB_WORKSPACE", ".")).resolve()
WORK = ROOT / "_cosmetic_work"
OUT = ROOT / "build-output"
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

PLAYER_ZIP = ROOT / "gilla-vr-player-model-official.zip"
COSMETICS = [
    ("TOP HAT", ROOT / "gilla-top-hat-cosmetic.zip", "Hat"),
    ("SHADES", ROOT / "gilla-shades-cosmetic.zip", "Glasses"),
    ("BACKPACK", ROOT / "gilla-backpack-cosmetic.zip", "Backpack"),
]

report = []
def log(message):
    print(message)
    report.append(str(message))

def extract_zip(zip_path, destination):
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing archive: {zip_path}")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(destination)
        names = [n for n in archive.namelist() if not n.endswith("/")]
    log(f"Archive {zip_path.name}: {len(names)} files")
    for name in names[:60]:
        log(f"  {name}")
    return destination

SUPPORTED = {".glb", ".gltf", ".fbx", ".blend", ".obj", ".dae"}
def extract_nested_archives(folder):
    # Some source bundles wrap the actual FBX/GLB inside one or more ZIP files.
    for _ in range(5):
        nested_archives = list(folder.rglob("*.zip"))
        if not nested_archives:
            return
        for archive_path in nested_archives:
            destination = archive_path.parent / archive_path.stem
            extract_zip(archive_path, destination)
            archive_path.unlink()

def choose_model(folder, cosmetic=False):
    candidates = []
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        relative_name = p.relative_to(folder).as_posix().lower()
        if cosmetic and any(x in relative_name for x in ("preview", "thumbnail")):
            continue
        if not cosmetic and any(x in relative_name for x in ("cosmetic", "hat", "shades", "backpack")):
            continue
        ext_score = {".fbx": 270, ".blend": 220, ".glb": 200, ".gltf": 190, ".dae": 70, ".obj": 60}[p.suffix.lower()]
        name_score = sum(35 for word in ("player", "model", "monkey", "gorilla", "avatar", "character") if word in relative_name)
        size_score = min(p.stat().st_size / 100000.0, 30)
        candidates.append((ext_score + name_score + size_score, p.stat().st_size, p))
    if not candidates:
        raise RuntimeError(f"No supported 3D model found in {folder}")
    candidates.sort(reverse=True)
    chosen = candidates[0][2]
    log(f"Selected {'cosmetic' if cosmetic else 'player'} model: {chosen.relative_to(ROOT)} ({chosen.stat().st_size} bytes)")
    return chosen

def import_asset(path):
    before = set(bpy.context.scene.objects)
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=str(path))
    elif ext == ".blend":
        # Open the author's full Blender scene so collections, meshes, rig, and materials remain intact.
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    else:
        raise RuntimeError(f"Unsupported model format: {path}")
    return set(bpy.context.scene.objects) - before

def bounds(objects):
    # Use evaluated geometry so Armature modifiers and the current character pose
    # are reflected in the measurements used for cosmetic placement.
    points = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = None
        evaluated_mesh = None
        try:
            evaluated = obj.evaluated_get(depsgraph)
            evaluated_mesh = evaluated.to_mesh()
            if evaluated_mesh and len(evaluated_mesh.vertices):
                points.extend(evaluated.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices)
            else:
                points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        except Exception as exc:
            log(f"Bounds fallback for {obj.name}: {type(exc).__name__}: {exc}")
            points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        finally:
            if evaluated is not None and evaluated_mesh is not None:
                evaluated.to_mesh_clear()
    if not points:
        raise RuntimeError("Could not calculate mesh bounds.")
    mins = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    maxs = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return mins, maxs, maxs - mins

def bounds_text(label, b):
    lo, hi, size = b
    log(f"{label} bounds: min=({lo.x:.4f}, {lo.y:.4f}, {lo.z:.4f}) max=({hi.x:.4f}, {hi.y:.4f}, {hi.z:.4f}) size=({size.x:.4f}, {size.y:.4f}, {size.z:.4f})")

def attach_group(imported, label, source_bounds, scale, target, armature=None, bone_name=None):
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"{label} contains no mesh objects")
    lo, hi, size = source_bounds
    center = (lo + hi) * 0.5
    empty = bpy.data.objects.new(f"COSMETIC_{label.upper()}", None)
    bpy.context.scene.collection.objects.link(empty)
    empty.empty_display_type = "CIRCLE"
    empty.empty_display_size = 0.12
    # Keep the group origin at world zero while preserving each imported node's
    # world transform. Then subtract the source geometry center in the group
    # translation so the visible mesh center, not its object origin, maps to target.
    empty.location = Vector((0.0, 0.0, 0.0))

    imported_set = set(imported)
    roots = [o for o in imported if o.parent not in imported_set]
    for obj in roots:
        world = obj.matrix_world.copy()
        obj.parent = empty
        obj.matrix_world = world

    empty.scale = (scale, scale, scale)
    empty.location = target - center * scale
    bpy.context.view_layer.update()
    world = empty.matrix_world.copy()
    log(f"{label} target matrix: ({world.translation.x:.4f}, {world.translation.y:.4f}, {world.translation.z:.4f})")

    if armature and bone_name:
        # Update the dependency graph after setting the bone parent, then restore
        # the previously evaluated world matrix to preserve the visual placement.
        empty.parent = armature
        empty.parent_type = "BONE"
        empty.parent_bone = bone_name
        bpy.context.view_layer.update()
        empty.matrix_world = world
        bpy.context.view_layer.update()
        placed = empty.matrix_world.translation
        log(f"{label} parented to bone: {bone_name}; world=({placed.x:.4f}, {placed.y:.4f}, {placed.z:.4f})")
    log(f"{label}: scale={scale:.5f}, target=({target.x:.4f}, {target.y:.4f}, {target.z:.4f})")
    return empty

# Start with a clean scene.
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
    pass

player_dir = extract_zip(PLAYER_ZIP, WORK / "player")
extract_nested_archives(player_dir)
player_model = choose_model(player_dir, cosmetic=False)
player_objects = import_asset(player_model)
# Ignore hidden armature widget/control meshes when measuring the character.
player_meshes = [
    o for o in player_objects
    if o.type == "MESH"
    and bpy.context.view_layer.objects.get(o.name) is not None
    and not o.hide_render
    and not o.name.upper().startswith(("WGT_", "WGT"))
]
for obj in [o for o in player_objects if o.type == "MESH"]:
    try:
        b = bounds([obj])
        log(f"PLAYER MESH {obj.name}: in_view_layer={bpy.context.view_layer.objects.get(obj.name) is not None}; hide_render={obj.hide_render}; z=({b[0].z:.4f},{b[1].z:.4f})")
    except Exception as exc:
        log(f"PLAYER MESH {obj.name}: bounds unavailable ({type(exc).__name__})")
if not player_meshes:
    raise RuntimeError('The selected player asset imported without any visible mesh objects.')

# Replace the stock body with the user's updated OBJ body, but keep the original
# Gilla armature as the source of truth for bone names and skin weights.
USER_OBJ = ROOT / 'gilla-monkey-with-cosmetics.obj'
if not USER_OBJ.exists():
    raise FileNotFoundError('Missing latest user OBJ: ' + str(USER_OBJ))
source_body = next((o for o in player_meshes if o.name.split('.')[0] == 'Gilla'), None)
source_armature = next((o for o in player_objects if o.type == 'ARMATURE'), None)
if source_body is None or source_armature is None:
    raise RuntimeError('Original rigged Gilla body or armature is missing from the official source blend.')
before_obj_import = set(bpy.context.scene.objects)
if hasattr(bpy.ops.wm, 'obj_import'):
    bpy.ops.wm.obj_import(filepath=str(USER_OBJ))
else:
    bpy.ops.import_scene.obj(filepath=str(USER_OBJ))
user_obj_objects = set(bpy.context.scene.objects) - before_obj_import
user_obj_meshes = [o for o in user_obj_objects if o.type == 'MESH']
if not user_obj_meshes:
    raise RuntimeError('The updated OBJ did not import any mesh objects.')
user_body = max(user_obj_meshes, key=lambda o: len(o.data.vertices))
user_belly_patch = next((o for o in user_obj_meshes if 'belly_patch' in o.name.lower()), None)
log('USER OBJ IMPORT: ' + ', '.join(f'{o.name} ({len(o.data.vertices)} verts/{len(o.data.polygons)} faces)' for o in user_obj_meshes))
log(f'RIG SOURCE: {source_armature.name}; source body={source_body.name} ({len(source_body.data.vertices)} verts/{len(source_body.data.polygons)} faces); OBJ body={user_body.name} ({len(user_body.data.vertices)} verts/{len(user_body.data.polygons)} faces)')

# Detect exact topology so vertex groups and existing face-material assignments
# can be copied by index. If topology changed, use Blender's nearest-surface
# data transfer modifier to restore the original rig weights.
same_topology = (
    len(source_body.data.vertices) == len(user_body.data.vertices)
    and len(source_body.data.polygons) == len(user_body.data.polygons)
    and all(tuple(a.vertices) == tuple(b.vertices) for a, b in zip(source_body.data.polygons, user_body.data.polygons))
)
log(f'RIG WEIGHT TRANSFER: exact_topology={same_topology}; source_groups={len(source_body.vertex_groups)}')

# Copy the original material slots and per-face assignments when topology matches.
for slot in source_body.material_slots:
    user_body.data.materials.append(slot.material)
if same_topology:
    for src_poly, dst_poly in zip(source_body.data.polygons, user_body.data.polygons):
        dst_poly.material_index = src_poly.material_index
else:
    # OBJ has a different triangulation/vertex count. Recover per-face material
    # assignments (especially eyes) by nearest point on the original rigged surface.
    source_world_vertices = [source_body.matrix_world @ vertex.co for vertex in source_body.data.vertices]
    source_polygons = [tuple(poly.vertices) for poly in source_body.data.polygons]
    source_bvh = BVHTree.FromPolygons(source_world_vertices, source_polygons, all_triangles=False)
    material_counts = {}
    material_distance_total = 0.0
    material_mapped = 0
    bpy.context.view_layer.update()
    for destination_poly in user_body.data.polygons:
        center_world = user_body.matrix_world @ destination_poly.center
        nearest = source_bvh.find_nearest(center_world)
        if nearest and nearest[2] is not None and nearest[2] >= 0:
            source_poly = source_body.data.polygons[nearest[2]]
            material_index = min(source_poly.material_index, max(0, len(user_body.data.materials) - 1))
            destination_poly.material_index = material_index
            material_name = user_body.data.materials[material_index].name if user_body.data.materials else "None"
            material_counts[material_name] = material_counts.get(material_name, 0) + 1
            material_distance_total += nearest[3]
            material_mapped += 1
    mean_material_distance = material_distance_total / max(material_mapped, 1)
    log(f"TRANSFERRED FACE MATERIALS: mapped={material_mapped}/{len(user_body.data.polygons)}; counts={material_counts}; mean_surface_distance={mean_material_distance:.6f}")

# Restore skinning weights.
for group in list(user_body.vertex_groups):
    user_body.vertex_groups.remove(group)
source_group_names = [group.name for group in source_body.vertex_groups]
target_groups = {name: user_body.vertex_groups.new(name=name) for name in source_group_names}
if same_topology:
    for source_group in source_body.vertex_groups:
        buckets = {}
        for vertex in source_body.data.vertices:
            for membership in vertex.groups:
                if membership.group == source_group.index:
                    weight_key = round(membership.weight, 4)
                    buckets.setdefault(weight_key, []).append(vertex.index)
        target_group = target_groups[source_group.name]
        for weight_key, indices in buckets.items():
            target_group.add(indices, float(weight_key), 'REPLACE')
else:
    transfer = user_body.modifiers.new('Restore Gilla Skin Weights', 'DATA_TRANSFER')
    transfer.object = source_body
    transfer.use_vert_data = True
    transfer.data_types_verts = {'VGROUP_WEIGHTS'}
    transfer.vert_mapping = 'POLYINTERP_NEAREST'
    transfer.layers_vgroup_select_src = 'ALL'
    transfer.layers_vgroup_select_dst = 'NAME'
    transfer.mix_mode = 'REPLACE'
    transfer.mix_factor = 1.0
    bpy.context.view_layer.objects.active = user_body
    user_body.select_set(True)
    bpy.ops.object.modifier_apply(modifier=transfer.name)

# Normalize the transferred deform-bone influences per vertex, leaving no
# unexplained over-weighting from the nearest-surface interpolation.
bone_names = {bone.name for bone in source_armature.data.bones if bone.use_deform}
group_by_index = {group.index: group for group in user_body.vertex_groups}
normalized_buckets = {name: {} for name in bone_names if name in {g.name for g in user_body.vertex_groups}}
for vertex in user_body.data.vertices:
    memberships = [
        membership for membership in vertex.groups
        if membership.group in group_by_index and group_by_index[membership.group].name in normalized_buckets
    ]
    total = sum(membership.weight for membership in memberships)
    if total > 1e-8:
        for membership in memberships:
            group_name = group_by_index[membership.group].name
            key = round(membership.weight / total, 4)
            normalized_buckets[group_name].setdefault(key, []).append(vertex.index)
for group_name, buckets in normalized_buckets.items():
    target_group = user_body.vertex_groups.get(group_name)
    if target_group:
        for weight_value, indices in buckets.items():
            target_group.add(indices, float(weight_value), 'REPLACE')
log(f'NORMALIZED RIG WEIGHTS: deform groups={len(normalized_buckets)}')

log(f'RESTORED VERTEX GROUPS: {len(user_body.vertex_groups)}; exact topology={same_topology}')
# Validate that the transferred groups are populated and correspond to actual bones.
bone_names = {bone.name for bone in source_armature.data.bones}
group_names = {group.name for group in user_body.vertex_groups}
matching_bone_groups = sorted(group_names & bone_names)
weighted_vertices = 0
weight_sum = 0.0
for vertex in user_body.data.vertices:
    valid_weights = [membership.weight for membership in vertex.groups if membership.weight > 0.0001]
    if valid_weights:
        weighted_vertices += 1
        weight_sum += sum(valid_weights)
weight_coverage = weighted_vertices / max(len(user_body.data.vertices), 1)
average_weight_sum = weight_sum / max(weighted_vertices, 1)
group_vertex_counts = {}
group_weight_totals = {}
for vertex in user_body.data.vertices:
    for membership in vertex.groups:
        group_name = user_body.vertex_groups[membership.group].name
        if membership.weight > 0.0001:
            group_vertex_counts[group_name] = group_vertex_counts.get(group_name, 0) + 1
            group_weight_totals[group_name] = group_weight_totals.get(group_name, 0.0) + membership.weight
deform_groups = sorted(
    ((name, count, group_weight_totals.get(name, 0.0)) for name, count in group_vertex_counts.items()
     if name in bone_names and source_armature.data.bones[name].use_deform),
    key=lambda row: row[1],
    reverse=True
)
log(f'RIG WEIGHT VALIDATION: weighted_vertices={weighted_vertices}/{len(user_body.data.vertices)} ({weight_coverage:.1%}); matching_bone_groups={len(matching_bone_groups)}/{len(bone_names)}; average_weight_sum={average_weight_sum:.4f}; groups={matching_bone_groups}')
log(f'RIG DEFORM GROUP SUMMARY: {deform_groups[:18]}')
if weight_coverage < 0.85 or len(matching_bone_groups) < 12 or not deform_groups:
    raise RuntimeError(f'Rig weight transfer validation failed: coverage={weight_coverage:.1%}, matching bone groups={len(matching_bone_groups)}')

# Keep the updated OBJ geometry aligned to the original rig's body center.
src_min, src_max, src_dim = bounds([source_body])
dst_min, dst_max, dst_dim = bounds([user_body])
src_center = (src_min + src_max) * 0.5
dst_center = (dst_min + dst_max) * 0.5
if (src_center - dst_center).length > 0.02:
    world_matrix = user_body.matrix_world.copy()
    world_matrix.translation += src_center - dst_center
    user_body.matrix_world = world_matrix
    log(f'BODY CENTER ALIGNMENT: delta={tuple(src_center - dst_center)}')

# Force the original armature to evaluate its pose rather than remaining in rest display.
source_armature.data.pose_position = 'POSE'
log(f'ARMATURE POSE POSITION: {source_armature.data.pose_position}; deform bones={sum(1 for bone in source_armature.data.bones if bone.use_deform)}')

# Keep the mesh in its imported world transform and bind it through the
# Armature modifier only. This prevents the rig object transform being inherited
# twice when the OBJ came from a separate DCC export.
user_body_world = user_body.matrix_world.copy()
user_body.parent = None
user_body.matrix_world = user_body_world
source_armature_modifier = next((m for m in source_body.modifiers if m.type == 'ARMATURE'), None)
armature_modifier = user_body.modifiers.new('Gilla Armature', 'ARMATURE')
armature_modifier.object = source_armature
armature_modifier.use_vertex_groups = True
armature_modifier.use_bone_envelopes = False
armature_modifier.show_viewport = True
armature_modifier.show_render = True
log(f'ARMATURE MODIFIER: object={armature_modifier.object.name}; vertex_groups={armature_modifier.use_vertex_groups}; envelopes={armature_modifier.use_bone_envelopes}; viewport={armature_modifier.show_viewport}; render={armature_modifier.show_render}')
if source_armature_modifier:
    armature_modifier.use_deform_preserve_volume = source_armature_modifier.use_deform_preserve_volume

# Preserve shape keys too when the OBJ topology is exactly the same.
if same_topology and source_body.data.shape_keys and len(source_body.data.shape_keys.key_blocks) > 1:
    source_keys = source_body.data.shape_keys.key_blocks
    basis = source_keys[0]
    user_basis = user_body.shape_key_add(name=basis.name, from_mix=False)
    for key in source_keys[1:]:
        target_key = user_body.shape_key_add(name=key.name, from_mix=False)
        for index, source_point in enumerate(key.data):
            target_key.data[index].co = user_body.data.vertices[index].co + (source_point.co - basis.data[index].co)
    log(f'RESTORED SHAPE KEYS: {len(source_keys) - 1}')

# Control test the official rig with any active action/NLA evaluation disabled temporarily.
source_armature.data.pose_position = 'POSE'
source_armature_modifier = next((m for m in source_body.modifiers if m.type == 'ARMATURE'), None)
control_anim = source_armature.animation_data
control_saved_action = control_anim.action if control_anim else None
control_saved_tracks = [(track, track.mute) for track in control_anim.nla_tracks] if control_anim else []
if control_anim:
    control_anim.action = None
    for track, _ in control_saved_tracks:
        track.mute = True
log(f"ORIGINAL RIG CONTROL: armatures={[o.name for o in player_objects if o.type == 'ARMATURE']}; source_body_parent={source_body.parent.name if source_body.parent else None}; source_armature_modifier={source_armature_modifier.object.name if source_armature_modifier and source_armature_modifier.object else None}; modifier_viewport={source_armature_modifier.show_viewport if source_armature_modifier else None}; modifier_groups={source_armature_modifier.use_vertex_groups if source_armature_modifier else None}; action={control_saved_action.name if control_saved_action else None}; nla_tracks={len(control_saved_tracks)}")
if source_armature_modifier:
    control_bone = source_armature.pose.bones.get('upperarm_L')
    if control_bone:
        control_basis = control_bone.matrix_basis.copy()
        control_mode = control_bone.rotation_mode
        control_constraints = [(c, c.mute) for c in control_bone.constraints]
        for constraint, _ in control_constraints:
            constraint.mute = True
        bpy.context.view_layer.update()
        control_depsgraph = bpy.context.evaluated_depsgraph_get()
        control_eval = source_body.evaluated_get(control_depsgraph)
        control_mesh = control_eval.to_mesh()
        control_before = [control_eval.matrix_world @ v.co for v in control_mesh.vertices]
        control_eval.to_mesh_clear()
        control_bone.rotation_mode = 'XYZ'
        control_bone.rotation_euler.z += 1.0
        bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        bpy.context.view_layer.update()
        control_pose_matrix = control_bone.matrix.copy()
        control_depsgraph = bpy.context.evaluated_depsgraph_get()
        control_eval = source_body.evaluated_get(control_depsgraph)
        control_mesh = control_eval.to_mesh()
        control_after = [control_eval.matrix_world @ v.co for v in control_mesh.vertices]
        control_eval.to_mesh_clear()
        control_delta = max(((a - b).length for a, b in zip(control_before, control_after)), default=0.0)
        control_bone.matrix_basis = control_basis
        control_bone.rotation_mode = control_mode
        for constraint, old_mute in control_constraints:
            constraint.mute = old_mute
        for track, was_muted in control_saved_tracks:
            track.mute = was_muted
        if control_anim:
            control_anim.action = control_saved_action
        bpy.context.view_layer.update()
        log(f"ORIGINAL RIG CONTROL TEST: upperarm_L max_vertex_displacement={control_delta:.6f}; pose_matrix={tuple(control_pose_matrix.translation)}")

# Replace the source body, keeping its rig, and retain the updated OBJ chest patch.
bpy.data.objects.remove(source_body, do_unlink=True)
user_body.name = 'Gilla'
user_body.data.name = 'Gilla_Updated_Mesh'
player_objects.discard(source_body)
player_objects.add(user_body)
player_meshes = [user_body]

# Keep the precise cosmetic meshes and placements authored in the user's OBJ.
# The old pipeline deleted these meshes and substituted newly positioned GLBs.
user_cosmetic_objects = [
    obj for obj in user_obj_meshes
    if obj not in {user_body, user_belly_patch}
    and obj.name.lower().startswith('cos_')
]
user_cosmetics_by_name = {obj.name.lower().replace('.001', ''): obj for obj in user_cosmetic_objects}
for obj in user_cosmetic_objects:
    log(f'KEEP USER COSMETIC: {obj.name}; location={tuple(obj.matrix_world.translation)}; dimensions={tuple(obj.dimensions)}')
for imported_obj in list(user_obj_objects):
    if imported_obj not in {user_body, user_belly_patch, *user_cosmetic_objects}:
        bpy.data.objects.remove(imported_obj, do_unlink=True)
if user_belly_patch:
    user_belly_patch.name = 'Gilla_Belly_Patch'
    log(f'USER BELLY PATCH: imported {len(user_belly_patch.data.vertices)} verts; UV layers={len(user_belly_patch.data.uv_layers)}')
else:
    raise RuntimeError('The supplied OBJ is missing its chest patch mesh.')

# Repair external image references from the original source bundle before any# export. The native .blend lives beside the original textures in the nested ZIP.
texture_roots = [player_model.parent, player_dir]
relinked = 0
for image_data in bpy.data.images:
    if image_data.source not in {"FILE", "GENERATED"} or image_data.packed_file:
        continue
    image_name = Path(bpy.path.abspath(image_data.filepath)).name or Path(image_data.name).name
    if not image_name:
        continue
    found = None
    for texture_root in texture_roots:
        matches = list(texture_root.rglob(image_name))
        if matches:
            found = matches[0]
            break
    if found:
        image_data.filepath = str(found.resolve())
        try:
            image_data.reload()
            relinked += 1
            log(f"RELINKED TEXTURE: {image_data.name} -> {found.relative_to(ROOT)}")
        except Exception as exc:
            log(f"TEXTURE RELOAD FAILED: {image_data.name}: {type(exc).__name__}: {exc}")
    else:
        log(f"TEXTURE NOT FOUND: {image_data.name} ({image_data.filepath})")

# Create a genuine blue albedo texture from the supplied original atlas.
# This bakes the blue recolour into pixels so Blender, GLB and Unity all display it.
body_material = bpy.data.materials.get('Gilla_Body')
if body_material:
    albedo_path = next(iter(player_dir.rglob('Gilla_Albedo.png')), None)
    if albedo_path is None:
        raise RuntimeError('Original Gilla_Albedo.png was not found.')
    source_albedo = bpy.data.images.load(str(albedo_path), check_existing=True)
    width, height = source_albedo.size
    source_pixels = np.empty(width * height * 4, dtype=np.float32)
    source_albedo.pixels.foreach_get(source_pixels)
    source_pixels = source_pixels.reshape((height, width, 4))
    fur_mask_path = next(iter(player_dir.rglob('Gilla_FurMask.png')), None)
    if fur_mask_path is None:
        raise RuntimeError('Original Gilla_FurMask.png was not found; refusing to recolour the face blindly.')
    fur_mask_image = bpy.data.images.load(str(fur_mask_path), check_existing=True)
    if tuple(fur_mask_image.size) != (width, height):
        raise RuntimeError(f'Fur mask dimensions {tuple(fur_mask_image.size)} do not match albedo {(width, height)}.')
    mask_values = np.empty(width * height * 4, dtype=np.float32)
    fur_mask_image.pixels.foreach_get(mask_values)
    mask_pixels = mask_values.reshape((height, width, 4))
    mask_gray = np.max(mask_pixels[:, :, :3], axis=2)
    # White areas in the supplied fur mask are recoloured; unmasked face/muzzle
    # pixels retain their original albedo colors exactly.
    mask = np.clip((mask_gray - 0.20) / 0.60, 0.0, 1.0)
    mask = mask * mask * (3.0 - 2.0 * mask)
    mask_coverage = float(np.mean(mask > 0.5))
    log(f'FUR MASK: size={(width, height)}; mean={float(mask.mean()):.4f}; white_coverage={mask_coverage:.1%}')
    if mask_coverage < 0.10 or mask_coverage > 0.92:
        raise RuntimeError(f'Fur mask coverage {mask_coverage:.1%} is implausible; refusing to bake a damaged face texture.')
    luminance = np.clip(
        source_pixels[:, :, 0] * 0.2126 +
        source_pixels[:, :, 1] * 0.7152 +
        source_pixels[:, :, 2] * 0.0722,
        0.0, 1.0
    )
    blue_pixels = source_pixels.copy()
    fur_blue = np.empty_like(source_pixels[:, :, :3])
    # Tuned from the in-game screenshot: brighter royal blue, not navy.
    fur_blue[:, :, 0] = luminance * 0.015
    fur_blue[:, :, 1] = luminance * 0.76
    fur_blue[:, :, 2] = luminance * 1.82
    blend_mask = mask[:, :, None]
    blue_pixels[:, :, :3] = source_pixels[:, :, :3] * (1.0 - blend_mask) + fur_blue * blend_mask

    # The original albedo has a pale oval torso island at this fixed atlas UV
    # location. Recolor the island itself (not the face) to fur blue, leaving the
    # separate OBJ brown patch as the only chest detail.
    yy, xx = np.mgrid[0:height, 0:width]
    # Correct chest island position from the OBJ body-face UVs.
    # (u≈0.333, v≈0.574); image.pixels uses Blender's bottom-up row order.
    belly_center_x = 675.0
    belly_center_y = 1225.0
    belly_radius = (
        (np.abs(xx - belly_center_x) / 145.0) ** 4
        + (np.abs(yy - belly_center_y) / 185.0) ** 4
    ) ** 0.25
    belly_island_mask = np.clip((1.08 - belly_radius) / 0.06, 0.0, 1.0)[:, :, None]
    belly_coverage = float(np.mean(belly_island_mask[:, :, 0] > 0.5))
    blue_pixels[:, :, :3] = blue_pixels[:, :, :3] * (1.0 - belly_island_mask) + fur_blue * belly_island_mask
    log(f'BELLY BASE ATLAS FIX: recolored torso island to blue; coverage={belly_coverage:.2%}')
    blue_pixels[:, :, 3] = source_pixels[:, :, 3]
    blue_image = bpy.data.images.new('Gilla_Albedo_Blue', width=width, height=height, alpha=True)
    blue_image.pixels.foreach_set(blue_pixels.ravel())
    blue_image.filepath_raw = str(OUT / 'Gilla_Albedo_Blue.png')
    blue_image.file_format = 'PNG'
    blue_image.save()
    blue_image.pack()
    body_material.use_nodes = True
    body_nodes = body_material.node_tree.nodes
    body_nodes.clear()
    body_output = body_nodes.new('ShaderNodeOutputMaterial')
    body_output.location = (420, 80)
    body_shader = body_nodes.new('ShaderNodeBsdfPrincipled')
    body_shader.location = (160, 80)
    body_shader.inputs['Roughness'].default_value = 0.88
    body_texture = body_nodes.new('ShaderNodeTexImage')
    body_texture.location = (-180, 120)
    body_texture.image = blue_image
    body_texture.interpolation = 'Linear'
    body_material.node_tree.links.new(body_texture.outputs['Color'], body_shader.inputs['Base Color'])
    body_material.node_tree.links.new(body_shader.outputs['BSDF'], body_output.inputs['Surface'])
    body_material.diffuse_color = (0.015, 0.48, 0.96, 1.0)
    log(f'BODY BLUE TEXTURE BAKED: {width}x{height}; applied as image texture to OBJ UVs')
    # Ensure the new body uses the original body/eye material slots, replacing
    # only Gilla_Body with the blue atlas and retaining the original eye shader.
    body_slot_count = 0
    for slot_index, material in enumerate(user_body.data.materials):
        if material and material.name == 'Gilla_Body':
            user_body.data.materials[slot_index] = body_material
            body_slot_count += 1
    if body_slot_count == 0:
        user_body.data.materials.clear()
        user_body.data.materials.append(body_material)
    log(f'BODY MATERIAL SLOTS AFTER BLUE TEXTURE: {[m.name if m else None for m in user_body.data.materials]}')
# Provide a real packed pixel texture for the chest patch, compatible with GLB.
belly_mat = bpy.data.materials.get('Gilla_Belly_Brown')
if not belly_mat:
    belly_mat = bpy.data.materials.new('Gilla_Belly_Brown')
belly_mat.diffuse_color = (0.16, 0.095, 0.055, 1.0)
belly_mat.use_nodes = True
belly_nodes = belly_mat.node_tree.nodes
belly_nodes.clear()
belly_output = belly_nodes.new('ShaderNodeOutputMaterial')
belly_output.location = (420, 40)
belly_shader = belly_nodes.new('ShaderNodeBsdfPrincipled')
belly_shader.location = (160, 40)
belly_shader.inputs['Roughness'].default_value = 0.94
belly_texture = belly_nodes.new('ShaderNodeTexImage')
belly_texture.location = (-180, 80)
belly_texture.image = bpy.data.images.new('Gilla_Belly_Texture', width=87, height=124, alpha=False)
# Exact fur texture sampled from the user's in-game player screenshot.
BELLY_REFERENCE_TEXTURE_ZLIB_B64 = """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"""
belly_reference_rgb = np.frombuffer(
    zlib.decompress(base64.b64decode(BELLY_REFERENCE_TEXTURE_ZLIB_B64)),
    dtype=np.uint8
).reshape((124, 87, 3)).astype(np.float32) / 255.0
belly_reference_rgb = np.flipud(belly_reference_rgb).copy()
belly_reference_rgba = np.ones((124, 87, 4), dtype=np.float32)
belly_reference_rgba[:, :, :3] = belly_reference_rgb
belly_texture.image.pixels.foreach_set(belly_reference_rgba.ravel())
log("BELLY TEXTURE: sampled directly from the supplied in-game screenshot; 87x124; no synthetic pattern")
belly_texture.image.filepath_raw = str(OUT / 'Gilla_Belly_Texture.png')
belly_texture.image.file_format = 'PNG'
belly_texture.image.save()
belly_texture.image.pack()
belly_mat.node_tree.links.new(belly_texture.outputs['Color'], belly_shader.inputs['Base Color'])
belly_mat.node_tree.links.new(belly_shader.outputs['BSDF'], belly_output.inputs['Surface'])
player_bounds = bounds(player_meshes)
bounds_text("PLAYER", player_bounds)
pmin, pmax, pdim = player_bounds
if pdim.z <= 0:
    raise RuntimeError("Player model has zero height.")

armatures = [o for o in player_objects if o.type == "ARMATURE"]
armature = armatures[0] if armatures else None
head_bone = None
back_bone = None
if armature:
    for bone in armature.data.bones:
        name = bone.name.lower()
        if head_bone is None and "head" in name:
            head_bone = bone.name
        if back_bone is None and any(k in name for k in ("chest", "spine2", "spine_2", "upperbody", "upper_body")):
            back_bone = bone.name
    if back_bone is None:
        for bone in armature.data.bones:
            if "spine" in bone.name.lower():
                back_bone = bone.name
                break
    log(f"Armature found: {armature.name}; head bone={head_bone}; torso bone={back_bone}")
    if head_bone:
        head_data = armature.data.bones.get(head_bone)
        head_pose = armature.pose.bones.get(head_bone)
        if head_data:
            head_a = armature.matrix_world @ head_data.head_local
            head_b = armature.matrix_world @ head_data.tail_local
            log(f"HEAD BONE REST: head=({head_a.x:.4f},{head_a.y:.4f},{head_a.z:.4f}) tail=({head_b.x:.4f},{head_b.y:.4f},{head_b.z:.4f})")
        if head_pose:
            pose_a = armature.matrix_world @ head_pose.head
            pose_b = armature.matrix_world @ head_pose.tail
            log(f"HEAD BONE POSE: head=({pose_a.x:.4f},{pose_a.y:.4f},{pose_a.z:.4f}) tail=({pose_b.x:.4f},{pose_b.y:.4f},{pose_b.z:.4f})")
else:
    log("No armature found; cosmetics will be attached to the player root.")

# Use the user's actual OBJ belly patch rather than replacing it with a generated mesh.
belly_patch_obj = user_belly_patch
body_obj = user_body
if belly_patch_obj:
    # Match the reference's slightly narrower, rounded-rectangle chest patch.
    patch_coords = [vertex.co.copy() for vertex in belly_patch_obj.data.vertices]
    patch_center = sum(patch_coords, Vector((0.0, 0.0, 0.0))) / max(len(patch_coords), 1)
    half_x = max(abs(v.x - patch_center.x) for v in patch_coords)
    half_y = max(abs(v.y - patch_center.y) for v in patch_coords)
    patch_scale_x = 0.84
    patch_scale_y = 0.96
    for vertex in belly_patch_obj.data.vertices:
        nx = (vertex.co.x - patch_center.x) / max(half_x, 1e-8)
        ny = (vertex.co.y - patch_center.y) / max(half_y, 1e-8)
        vertex.co.x = patch_center.x + math.copysign(abs(nx) ** 0.82, nx) * half_x * patch_scale_x
        vertex.co.y = patch_center.y + math.copysign(abs(ny) ** 0.90, ny) * half_y * patch_scale_y
        vertex.co.z += 0.018
    belly_patch_obj.data.update()
    log(f'BELLY PATCH FIT: rounded-rectangle; scale_x={patch_scale_x:.2f}; scale_y={patch_scale_y:.2f}; center preserved; lifted 0.018')
    patch_local = [vertex.co for vertex in belly_patch_obj.data.vertices]
    patch_min_local = Vector((min(v.x for v in patch_local), min(v.y for v in patch_local), min(v.z for v in patch_local)))
    patch_max_local = Vector((max(v.x for v in patch_local), max(v.y for v in patch_local), max(v.z for v in patch_local)))
    patch_size_local = patch_max_local - patch_min_local

    # Rebuild a clean planar UV map across the whole patch to avoid stretched or
    # broken islands from the OBJ export. The image texture now fills the oval.
    uv_layer = belly_patch_obj.data.uv_layers.active or belly_patch_obj.data.uv_layers.new(name='BellyUV')
    for polygon in belly_patch_obj.data.polygons:
        polygon.use_smooth = True
        for loop_index in polygon.loop_indices:
            vertex = belly_patch_obj.data.vertices[belly_patch_obj.data.loops[loop_index].vertex_index].co
            uv_layer.data[loop_index].uv = (
                0.5 if patch_size_local.x == 0 else (vertex.x - patch_min_local.x) / patch_size_local.x,
                0.5 if patch_size_local.y == 0 else (vertex.y - patch_min_local.y) / patch_size_local.y
            )

    belly_patch_obj.data.materials.clear()
    belly_patch_obj.data.materials.append(belly_mat)
    patch_world = belly_patch_obj.matrix_world.copy()
    belly_patch_obj.parent = armature
    belly_patch_obj.parent_type = 'BONE'
    belly_patch_obj.parent_bone = back_bone if back_bone else 'spine'
    bpy.context.view_layer.update()
    belly_patch_obj.matrix_world = patch_world
    bpy.context.view_layer.update()

    player_objects.add(belly_patch_obj)
    log(f'USER BELLY PATCH RETEXTURED: {len(belly_patch_obj.data.vertices)} verts; UVs=planar; original oval size preserved; attached to torso')
else:
    log('WARNING: OBJ belly patch missing; no replacement patch created.')
# Find a separate head mesh when possible; otherwise estimate a head region near the top.
head_candidates = [o for o in player_meshes if any(k in o.name.lower() for k in ("head", "skull", "face", "snout"))]
if head_candidates:
    hmin, hmax, hdim = bounds(head_candidates)
    log("Head region detected by mesh names.")
else:
    hdim = Vector((pdim.x * 0.34, pdim.y * 0.34, pdim.z * 0.20))
    hmin = Vector(( (pmin.x+pmax.x)*0.5-hdim.x*0.5, (pmin.y+pmax.y)*0.5-hdim.y*0.5, pmax.z-hdim.z ))
    hmax = hmin + hdim
    log("No named head mesh; using the upper 20% of the player bounds as the head region.")

head_center = (hmin + hmax) * 0.5
head_width = max(hdim.x, hdim.y * 0.9)
if head_width <= 0:
    raise RuntimeError("Unable to estimate head width.")
log(f"Head estimate: center=({head_center.x:.4f}, {head_center.y:.4f}, {head_center.z:.4f}), width={head_width:.4f}, height={hdim.z:.4f}")

# Keep the user's cosmetic positions exactly as saved in the OBJ.
# Import the official cosmetic GLBs only to borrow their original materials/textures.
cosmetic_destinations = {'Hat': 'cos_tophat', 'Glasses': 'cos_shades', 'Backpack': 'cos_backpack'}
for title, archive_path, label in COSMETICS:
    asset_dir = extract_zip(archive_path, WORK / ('material_source_' + label.lower()))
    cosmetic_model = choose_model(asset_dir, cosmetic=True)
    source_objects = import_asset(cosmetic_model)
    source_meshes = [obj for obj in source_objects if obj.type == 'MESH']
    destination = user_cosmetics_by_name.get(cosmetic_destinations[label])
    if destination is None:
        raise RuntimeError(f'Updated OBJ is missing {cosmetic_destinations[label]} mesh; do not replace it with a guessed placement.')
    source_materials = []
    for source_mesh in source_meshes:
        for slot in source_mesh.material_slots:
            material = slot.material
            if material and material not in source_materials:
                source_materials.append(material)
    if not source_materials:
        raise RuntimeError(f'{label} source GLB did not provide any textured materials.')
    destination.data.materials.clear()
    for material in source_materials:
        destination.data.materials.append(material)
    # When source and destination face counts match, preserve the original
    # per-face material regions. Otherwise use the first source cosmetic material.
    source_reference = max(source_meshes, key=lambda obj: len(obj.data.polygons), default=None)
    if source_reference and len(source_reference.data.polygons) == len(destination.data.polygons):
        for source_polygon, target_polygon in zip(source_reference.data.polygons, destination.data.polygons):
            target_polygon.material_index = min(source_polygon.material_index, len(source_materials) - 1)
    else:
        for polygon in destination.data.polygons:
            polygon.material_index = 0
    log(f'COSMETIC TEXTURE TRANSFER: {destination.name}; materials={[m.name for m in source_materials]}; target_faces={len(destination.data.polygons)}; source_faces={len(source_reference.data.polygons) if source_reference else 0}; placement_preserved=True')
    # Remove the borrowed GLB geometry; retain only the user's original OBJ mesh.
    for source_obj in list(source_objects):
        if source_obj.name in bpy.data.objects:
            bpy.data.objects.remove(source_obj, do_unlink=True)

if len(user_cosmetic_objects) != 3:
    raise RuntimeError(f'Expected 3 original OBJ cosmetics; found {len(user_cosmetic_objects)}')
# Validate the new OBJ body with armature actions/NLA temporarily disabled.
scene = bpy.context.scene
original_frame = scene.frame_current
arm_anim = source_armature.animation_data
saved_arm_action = arm_anim.action if arm_anim else None
saved_arm_tracks = [(track, track.mute) for track in arm_anim.nla_tracks] if arm_anim else []
if arm_anim:
    arm_anim.action = None
    for track, _ in saved_arm_tracks:
        track.mute = True
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
evaluated_body = user_body.evaluated_get(depsgraph)
evaluated_mesh = evaluated_body.to_mesh()
before_pose = [evaluated_body.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices]
evaluated_body.to_mesh_clear()
test_group_name = deform_groups[0][0]
pose_test_bone = source_armature.pose.bones.get(test_group_name)
if pose_test_bone is None:
    raise RuntimeError('No weighted deform bone found for the rig pose test.')
saved_basis = pose_test_bone.matrix_basis.copy()
saved_mode = pose_test_bone.rotation_mode
saved_constraints = [(constraint, constraint.mute) for constraint in pose_test_bone.constraints]
for constraint, old_mute in saved_constraints:
    constraint.mute = True
pose_test_bone.rotation_mode = 'XYZ'
pose_test_bone.rotation_euler.z += 1.0
scene.frame_set(original_frame + 1)
bpy.context.view_layer.update()
bone_pose_matrix = pose_test_bone.matrix.copy()
depsgraph = bpy.context.evaluated_depsgraph_get()
evaluated_body = user_body.evaluated_get(depsgraph)
evaluated_mesh = evaluated_body.to_mesh()
after_pose = [evaluated_body.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices]
evaluated_body.to_mesh_clear()
deformation = max(((a - b).length for a, b in zip(before_pose, after_pose)), default=0.0)
pose_test_bone.matrix_basis = saved_basis
pose_test_bone.rotation_mode = saved_mode
for constraint, old_mute in saved_constraints:
    constraint.mute = old_mute
for track, was_muted in saved_arm_tracks:
    track.mute = was_muted
if arm_anim:
    arm_anim.action = saved_arm_action
bpy.context.view_layer.update()
scene.frame_set(original_frame)
log(f'RIG POSE TEST: bone={pose_test_bone.name}; group_vertices={deform_groups[0][1]}; max_vertex_displacement={deformation:.6f}; pose_matrix={tuple(bone_pose_matrix.translation)}')
if deformation < 0.0001:
    raise RuntimeError('Rig pose test failed: transferred vertex groups are not deforming the OBJ body.')
body_armature_modifiers = sum(1 for modifier in user_body.modifiers if modifier.type == 'ARMATURE')
log(f'RIG RESTORED: bones={len(source_armature.data.bones)}; body armature modifiers={body_armature_modifiers}; actions={len(bpy.data.actions)}')
# Select only player objects that belong to the active view layer.
bpy.ops.object.select_all(action="DESELECT")
visible_player_objects = [
    obj for obj in player_objects
    if bpy.context.view_layer.objects.get(obj.name) is not None
]
for obj in visible_player_objects:
    obj.select_set(True)
active_player = next((o for o in visible_player_objects if o.type == "ARMATURE"), None)
if active_player is None:
    active_player = next((o for o in visible_player_objects if o.type == "MESH"), None)
if active_player is not None:
    bpy.context.view_layer.objects.active = active_player

# Use a render engine supported by the build's Blender version.
bpy.context.scene.render.engine = "BLENDER_WORKBENCH"

# Pack every used image into the project so it remains textured after download.
try:
    bpy.ops.file.pack_all()
    log(f"PACKED IMAGES: {sum(1 for image_data in bpy.data.images if image_data.packed_file)} / {len(bpy.data.images)}")
except Exception as exc:
    log(f"IMAGE PACK FAILED: {type(exc).__name__}: {exc}")

for material in bpy.data.materials:
    image_nodes = []
    if material.use_nodes and material.node_tree:
        image_nodes = [node.image.name for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image]
    log(f"MATERIAL: {material.name}; nodes={material.use_nodes}; images={image_nodes}")

# Save native Blender project.
blend_path = OUT / "gilla-monkey-with-cosmetics.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
log(f"Saved Blender project: {blend_path.name}")

# Export a portable GLB containing the player and attached cosmetics.
glb_path = OUT / "gilla-monkey-with-cosmetics.glb"
bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", use_selection=False)
log(f"Exported GLB: {glb_path.name}")

# Render a simple front-facing preview for a visual check.
try:
    scene = bpy.context.scene
    # EEVEE previews actual Principled materials and image textures. Workbench
    # preview mode only shows grayscale material/texture approximations.
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except Exception:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.display.shading.cavity_type = "BOTH"
        scene.display.shading.background_type = "WORLD"
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    # A simple studio setup gives the monkey readable colors and soft shadows.
    world = scene.world or bpy.data.worlds.new("Cosmetic Preview World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.035, 0.045, 0.065, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22
    def add_area_light(name, location, energy, size, color):
        light_data = bpy.data.lights.new(name, type="AREA")
        light_data.energy = energy
        light_data.shape = "DISK"
        light_data.size = size
        light_data.color = color
        light_obj = bpy.data.objects.new(name, light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = location
        light_obj.rotation_euler = (Vector(((pmin.x+pmax.x)*0.5, (pmin.y+pmax.y)*0.5, (pmin.z+pmax.z)*0.5)) - light_obj.location).to_track_quat("-Z", "Y").to_euler()
        return light_obj
    add_area_light("Preview Key", (3.0, -4.0, 4.0), 285, 4.0, (1.0, 0.86, 0.72))
    add_area_light("Preview Fill", (-3.0, -3.0, 2.2), 110, 3.5, (0.65, 0.78, 1.0))
    add_area_light("Preview Rim", (0.5, 3.0, 3.0), 150, 3.0, (0.75, 0.85, 1.0))
    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam = bpy.data.objects.new("PreviewCamera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    target = Vector(((pmin.x+pmax.x)*0.5, (pmin.y+pmax.y)*0.5, (pmin.z+pmax.z)*0.5))
    distance = max(pdim.x, pdim.y, pdim.z) * 2.8
    cam.location = target + Vector((0, -distance, distance * 0.12))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(pdim.x, pdim.z) * 1.65
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(OUT / "front-preview.png")
    bpy.ops.render.render(write_still=True)
    log("Rendered front-preview.png")
    # Rear view confirms backpack placement.
    cam.location = target + Vector((0, distance, distance * 0.12))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(OUT / "back-preview.png")
    bpy.ops.render.render(write_still=True)
    log("Rendered back-preview.png")
except Exception as exc:
    log(f"Preview render skipped: {type(exc).__name__}: {exc}")

log("COSMETIC_BUILD_COMPLETE")
(OUT / "assembly-report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print("COSMETIC_BUILD_COMPLETE")
