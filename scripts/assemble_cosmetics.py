import bpy
import os
import zipfile
import math
from pathlib import Path
from mathutils import Vector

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
        ext_score = {".blend": 250, ".glb": 200, ".gltf": 190, ".fbx": 100, ".dae": 70, ".obj": 60}[p.suffix.lower()]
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
    raise RuntimeError("The selected player asset imported without any visible mesh objects.")

# Repair external image references from the original source bundle before any
# export. The native .blend lives beside the original textures in the nested ZIP.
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

# glTF-compatible blue body material using the original albedo image.
# The custom GILLA Fur node group is Blender-only and exports as flat/white.
body_material = bpy.data.materials.get('Gilla_Body')
if body_material:
    albedo_path = next(iter(player_dir.rglob('Gilla_Albedo.png')), None)
    if albedo_path is None:
        raise RuntimeError('Original Gilla_Albedo.png was not found.')
    albedo_image = bpy.data.images.load(str(albedo_path), check_existing=True)
    albedo_image.pack()
    body_material.use_nodes = True
    body_nodes = body_material.node_tree.nodes
    body_nodes.clear()
    body_output = body_nodes.new('ShaderNodeOutputMaterial')
    body_output.location = (620, 80)
    body_shader = body_nodes.new('ShaderNodeBsdfPrincipled')
    body_shader.location = (360, 80)
    body_shader.inputs['Roughness'].default_value = 0.88
    body_texture = body_nodes.new('ShaderNodeTexImage')
    body_texture.location = (-420, 160)
    body_texture.image = albedo_image
    body_texture.interpolation = 'Linear'
    body_tint = body_nodes.new('ShaderNodeMixRGB')
    body_tint.location = (-40, 160)
    body_tint.blend_type = 'MULTIPLY'
    body_tint.inputs[0].default_value = 1.0
    body_tint.inputs[2].default_value = (0.015, 0.11, 0.62, 1.0)
    body_material.node_tree.links.new(body_texture.outputs['Color'], body_tint.inputs[1])
    body_material.node_tree.links.new(body_tint.outputs['Color'], body_shader.inputs['Base Color'])
    body_material.node_tree.links.new(body_shader.outputs['BSDF'], body_output.inputs['Surface'])
    body_material.diffuse_color = (0.015, 0.11, 0.62, 1.0)
    log('BODY GLTF TEXTURE: original albedo loaded and blue tint enabled')
# Use a packed image texture for the belly; procedural nodes do not export to glTF.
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
belly_texture.image = bpy.data.images.new('Gilla_Belly_Texture', width=256, height=256, alpha=True)
belly_pixels = []
for py in range(256):
    for px in range(256):
        wave = (math.sin(px * 0.19 + py * 0.07) + math.sin(py * 0.23 - px * 0.11) + math.sin((px + py) * 0.047)) / 6.0
        grain = (((px * 17 + py * 31) % 23) / 23.0 - 0.5) * 0.045
        shade = max(0.0, min(1.0, 0.52 + wave + grain))
        belly_pixels.extend((0.075 + shade * 0.095, 0.038 + shade * 0.052, 0.020 + shade * 0.030, 1.0))
belly_texture.image.pixels.foreach_set(belly_pixels)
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

# Build a smooth oval decal that follows the monkey's actual front torso surface.
# This avoids the jagged boundaries caused by recolouring coarse body polygons.
belly_patch_obj = None
body_obj = next((obj for obj in player_meshes if obj.name == "Gilla"), player_meshes[0])
segments = 64
ring_radii = (0.20, 0.42, 0.64, 0.82, 1.0)
patch_center_x = 0.0
patch_center_z = 0.535
patch_radius_x = 0.11
patch_radius_z = 0.15
inverse_world = body_obj.matrix_world.inverted()
direction_local = (inverse_world.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
def belly_surface_point(x, z):
    ray_origin_world = Vector((x, -1.0, z))
    ray_origin_local = inverse_world @ ray_origin_world
    hit, location, normal, face_index = body_obj.ray_cast(ray_origin_local, direction_local)
    if hit:
        world_point = body_obj.matrix_world @ location
        normal_world = (body_obj.matrix_world.to_3x3().inverted().transposed() @ normal).normalized()
        return world_point + normal_world * 0.002, True
    return Vector((x, -0.19, z)), False

patch_vertices = []
patch_faces = []
center_point, center_hit = belly_surface_point(patch_center_x, patch_center_z)
patch_vertices.append(tuple(center_point))
missed_surface_samples = 0
ring_starts = []
for radius in ring_radii:
    ring_starts.append(len(patch_vertices))
    for index in range(segments):
        angle = (2.0 * math.pi * index) / segments
        x = patch_center_x + math.cos(angle) * patch_radius_x * radius
        z = patch_center_z + math.sin(angle) * patch_radius_z * radius
        point, hit = belly_surface_point(x, z)
        if not hit:
            missed_surface_samples += 1
        patch_vertices.append(tuple(point))

first_ring = ring_starts[0]
for index in range(segments):
    patch_faces.append((0, first_ring + index, first_ring + (index + 1) % segments))
for ring_index in range(1, len(ring_starts)):
    inner_start = ring_starts[ring_index - 1]
    outer_start = ring_starts[ring_index]
    for index in range(segments):
        next_index = (index + 1) % segments
        patch_faces.append((
            inner_start + index,
            outer_start + index,
            outer_start + next_index,
            inner_start + next_index
        ))

patch_mesh = bpy.data.meshes.new("Gilla_Belly_Patch_Mesh")
patch_mesh.from_pydata(patch_vertices, [], patch_faces)
patch_mesh.materials.append(belly_mat)
patch_uv = patch_mesh.uv_layers.new(name='BellyUV')
for poly in patch_mesh.polygons:
    for loop_index in poly.loop_indices:
        vertex = patch_mesh.vertices[patch_mesh.loops[loop_index].vertex_index].co
        patch_uv.data[loop_index].uv = (max(0.0, min(1.0, 0.5 + (vertex.x - patch_center_x) / (2.0 * patch_radius_x))), max(0.0, min(1.0, 0.5 + (vertex.z - patch_center_z) / (2.0 * patch_radius_z))))
patch_mesh.update()
belly_patch_obj = bpy.data.objects.new("Gilla_Belly_Patch", patch_mesh)
bpy.context.scene.collection.objects.link(belly_patch_obj)
for polygon in patch_mesh.polygons:
    polygon.use_smooth = True
log(f"BELLY DECAL: {segments} segments, radii=({patch_radius_x:.3f},{patch_radius_z:.3f}), missed ray samples={missed_surface_samples}")

if armature and back_bone:
    patch_world = belly_patch_obj.matrix_world.copy()
    belly_patch_obj.parent = armature
    belly_patch_obj.parent_type = "BONE"
    belly_patch_obj.parent_bone = back_bone
    bpy.context.view_layer.update()
    belly_patch_obj.matrix_world = patch_world
    bpy.context.view_layer.update()
    log(f"BELLY DECAL parented to torso bone: {back_bone}")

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

# The imported Unity-style character is treated as upright (Z-up) and facing -Y.
# Cosmetic assets are kept in their authored rotation; this gives stable, repeatable placements.
front_sign = -1.0
for title, archive_path, label in COSMETICS:
    asset_dir = extract_zip(archive_path, WORK / label.lower())
    cosmetic_model = choose_model(asset_dir, cosmetic=True)
    imported = import_asset(cosmetic_model)
    cosmetic_meshes = [o for o in imported if o.type == "MESH"]
    source = bounds(cosmetic_meshes)
    bounds_text(label + " SOURCE", source)
    smin, smax, sd = source

    if label == "Hat":
        target_width = head_width * 1.38
        horizontal_size = max(sd.x, sd.y)
        scale = target_width / max(horizontal_size, 1e-6)
        target = Vector((head_center.x, head_center.y, hmax.z + sd.z * scale * 0.5))
        bone = head_bone
    elif label == "Glasses":
        target_width = head_width * 1.08
        horizontal_size = max(sd.x, sd.y)
        scale = target_width / max(horizontal_size, 1e-6)
        # Place the lenses just in front of the face, at the upper-middle of the head.
        front_y = hmin.y if front_sign < 0 else hmax.y
        target = Vector((head_center.x, front_y + front_sign * head_width * 0.035, head_center.z + hdim.z * 0.08))
        bone = head_bone
    else:
        target_width = head_width * 0.95
        horizontal_size = max(sd.x, sd.y)
        scale = target_width / max(horizontal_size, 1e-6)
        # Backpack sits behind the torso, opposite the face direction.
        back_y = pmax.y if front_sign < 0 else pmin.y
        target = Vector((head_center.x, back_y - front_sign * head_width * 0.12, pmin.z + pdim.z * 0.53))
        bone = back_bone

    attach_group(imported, label, source, scale, target, armature, bone)
    final_cosmetic_bounds = bounds(cosmetic_meshes)
    bounds_text(label + " FINAL", final_cosmetic_bounds)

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
    add_area_light("Preview Key", (3.0, -4.0, 4.0), 230, 4.0, (1.0, 0.86, 0.72))
    add_area_light("Preview Fill", (-3.0, -3.0, 2.2), 75, 3.5, (0.65, 0.78, 1.0))
    add_area_light("Preview Rim", (0.5, 3.0, 3.0), 110, 3.0, (0.75, 0.85, 1.0))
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
