"""Run only inside Blender: blender -b --factory-startup --python this.py -- --job job.json"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import shutil
from dataclasses import dataclass
from typing import Sequence

import bpy
import numpy as np
from mathutils import Vector

# Area lights, world frame (m). The room enclosure keeps both inside its walls.
KEY_LIGHT_LOCATION = (4.0, -2.5, 5.0)
FILL_LIGHT_LOCATION = (-2.0, 1.5, 3.0)
# Gap between the room walls and the farthest camera position or light, in m.
ROOM_CLEARANCE = 0.5
# Base colours of the room walls, keyed by (axis, side). The first three equal the colours of the
# open free-flight scene (side wall, rear wall, floor), so the base view hardly changes.
ROOM_COLOURS = {
    (0, "lower"): (0.27, 0.24, 0.43, 1.0),
    (1, "upper"): (0.24, 0.31, 0.38, 1.0),
    (2, "lower"): (0.28, 0.24, 0.20, 1.0),
    (0, "upper"): (0.22, 0.36, 0.27, 1.0),
    (1, "lower"): (0.40, 0.30, 0.22, 1.0),
    (2, "upper"): (0.33, 0.33, 0.35, 1.0),
}
# Arrays in the job's state file that are only for Blender, not for the dataset sidecar.
BLENDER_ONLY_STATES = ("camera_rotation_blender_wxyz",)
CAMERA_STATES = ("camera_position", "camera_quaternion_xyzw", "camera_linear_velocity", "camera_angular_velocity")

SEMANTIC_INDEX = {
    "background": 0,
    "Ball": 1,
    "BallMarker": 1,
    "floor": 2,
    "left_wall": 3,
    "right_wall": 4,
    "wall": 3,
}

SEMANTIC_COLOR = {
    0: (0.0, 0.0, 0.0, 1.0),
    1: (1.0, 0.0, 0.0, 1.0),
    2: (0.0, 1.0, 0.0, 1.0),
    3: (0.0, 0.0, 1.0, 1.0),
    4: (1.0, 1.0, 0.0, 1.0),
}


def arguments() -> argparse.Namespace:
    args = (
        sys.argv[sys.argv.index("--") + 1:] 
        if "--" in sys.argv 
        else []
    )
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--job",
        type=Path,
        help="A single render-job JSON file.",
    )
    group.add_argument(
        "--batch",
        type=Path,
        help="A batch JSON file containing multiple job paths.",
    )
    return parser.parse_args(args)


def semantic_index_for_object(obj) -> int:
    name = obj.name

    if name == "Ball" or name.startswith("BallMarker_"):
        return SEMANTIC_INDEX["Ball"]
    if name == "floor":
        return SEMANTIC_INDEX["floor"]
    if name == "left_wall":
        return SEMANTIC_INDEX["left_wall"]
    if name == "right_wall":
        return SEMANTIC_INDEX["right_wall"]
    if name == "wall":
        return SEMANTIC_INDEX["wall"]

    # Frames and grid lines belonging to a named wall receive
    # that wall's label.
    if name.startswith("left_wall"):
        return SEMANTIC_INDEX["left_wall"]
    if name.startswith("right_wall"):
        return SEMANTIC_INDEX["right_wall"]
    if name.startswith("wall_"):
        return SEMANTIC_INDEX["wall"]

    return SEMANTIC_INDEX["background"]


def assign_semantic_indices(ball, ball_markers, environment_objects) -> None:
    for obj in [
        ball,
        *ball_markers,
        *environment_objects,
    ]:
        obj.pass_index = semantic_index_for_object(obj)


def compositor_node(nodes, node_type: str, name: str, location: tuple[float, float]):
    node = nodes.new(node_type)
    node.name = name
    node.label = name
    node.location = location
    return node


def create_index_mask(nodes, links, index_socket, class_index: int, y_position: float):
    """
    Return a value socket that equals 1 when the object index is
    class_index and 0 otherwise.
    """
    subtract = compositor_node(
        nodes,
        "CompositorNodeMath",
        f"Substract_{class_index}",
        (-500, y_position),
    )
    subtract.operation = "SUBSTRACT"
    subtract.inputs[1].default_value = float(class_index)
    links.new(index_socket, subtract.inputs[0])

    absolute = compositor_node(
        nodes,
        "CompositorNodeMath",
        f"Absolute_{class_index}",
        (-320, y_position),
    )
    absolute.operation = "ABSOLUTE"
    links.new(subtract.outputs[0], absolute.inputs[0])

    less_than = compositor_node(
        nodes,
        "CompositorNodeMath",
        f"Equal_{class_index}",
        (-140, y_position),
    )
    less_than.operation = "LESS_THAN"
    less_than.inputs[1].default_value = 0.5
    links.new(absolute.outputs[0], less_than.inputs[0])

    return less_than.outputs[0]


def material(name: str, color: tuple[float, float, float, float], roughness: float = 0.6):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Alpha"].default_value = color[3]
    bsdf.inputs["Roughness"].default_value = roughness
    mat.blend_method = 'BLEND'
    # mat.shadow_method = 'HASHED'
    return mat

def clamp_color(color: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return tuple(
        max(0.0, min(1.0, float(component))) for component in color
    )

def lighten_color(color: tuple[float, float, float, float], amount: float) -> tuple[float, float, float, float]:
    red, green, blue, alpha = color
    return clamp_color(
        (red + amount, green + amount, blue + amount, alpha)
    )

def darken_color(color: tuple[float, float, float, float], amount: float) -> tuple[float, float, float, float]:
    red, green, blue, alpha = color
    return clamp_color(
        (red - amount, green - amount, blue - amount, alpha)
    )


def checkerboard_material(
    name: str, base_color: tuple[float, float, float, float],
    contrast: float, cell_counts: tuple[float, float, float],
    roughness: float = 0.75,
):
    material_data = bpy.data.materials.new(name)
    material_data.use_nodes = True

    nodes = material_data.node_tree.nodes
    links = material_data.node_tree.links

    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (520, 0)

    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (260, 0)
    shader.inputs["Alpha"].default_value = base_color[3]
    shader.inputs["Roughness"].default_value = roughness 

    texture_coordinates = nodes.new("ShaderNodeTexCoord")
    texture_coordinates.location = (-620, 0)

    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-420, 0)
    mapping.inputs["Scale"].default_value = (
        float(cell_counts[0]),
        float(cell_counts[1]),
        float(cell_counts[2]),
    )

    checker = nodes.new("ShaderNodeTexChecker")
    checker.location = (-160, 0)
    checker.inputs["Color1"].default_value = lighten_color(base_color, contrast / 2.0)
    checker.inputs["Color2"].default_value = darken_color(base_color, contrast / 2.0)
    # Mapping already sets the physical frequency
    checker.inputs["Scale"].default_value = 1.0

    links.new(texture_coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(
        mapping.outputs["Vector"], checker.inputs["Vector"]
    )
    links.new(
        checker.outputs["Color"], shader.inputs["Base Color"]
    )
    links.new(
        shader.outputs["BSDF"], output.inputs["Surface"]
    )
    return material_data

def textured_wall_material(
    name: str, base_color: tuple[float, float, float, float], texture: dict, dimensions,
    roughness: float = 0.75,
):
    """A wall's texture (rendering/room_appearance.py): "checker", or a pattern ("noise": smooth
    blotches, "grain": fine grain, "fibre": wood- or fabric-like bands) mapped between a lighter
    and a darker shade of the base colour. texture["size"] is the feature size in m."""
    cell_counts = tuple(max(1.0, float(value) / float(texture["size"])) for value in dimensions)
    contrast = float(texture["contrast"])
    if texture["kind"] == "checker":
        return checkerboard_material(name, base_color, contrast, cell_counts, roughness)
    material_data = bpy.data.materials.new(name)
    material_data.use_nodes = True
    nodes, links = material_data.node_tree.nodes, material_data.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = roughness
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = cell_counts  # one unit of the pattern = size m
    if texture["kind"] == "fibre":
        pattern = nodes.new("ShaderNodeTexWave")
        pattern.wave_type = "BANDS"
        pattern.inputs["Scale"].default_value = 1.0
        pattern.inputs["Distortion"].default_value = 4.0
        pattern.inputs["Detail"].default_value = 2.0
    else:
        pattern = nodes.new("ShaderNodeTexNoise")
        pattern.inputs["Scale"].default_value = 1.0
        pattern.inputs["Detail"].default_value = 2.0 if texture["kind"] == "noise" else 6.0
        pattern.inputs["Roughness"].default_value = 0.5
    ramp = nodes.new("ShaderNodeValToRGB")
    # Noise values cluster around 0.5: a narrow ramp there uses the full shade range.
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.4, 0.6
    ramp.color_ramp.elements[0].color = darken_color(base_color, contrast / 2.0)
    ramp.color_ramp.elements[1].color = lighten_color(base_color, contrast / 2.0)
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], pattern.inputs["Vector"])
    links.new(pattern.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    return material_data


def grid_line_material():
    return material(
        "BoundaryGrid",
        color=(0.66, 0.82, 0.92, 1.0),
        roughness=0.00
    )

def transparent_surface_material(
    name: str,
    color: tuple[float, float, float, float],
    alpha: float,
    roughness: float = 0.65,
):
    material_data = bpy.data.materials.new(name)
    material_data.use_nodes = True

    nodes = material_data.node_tree.nodes
    links = material_data.node_tree.links

    nodes.clear()

    output = nodes.new(
        "ShaderNodeOutputMaterial"
    )

    transparent_shader = nodes.new(
        "ShaderNodeBsdfTransparent"
    )

    transparent_shader.inputs[
        "Color"
    ].default_value = (
        color[0],
        color[1],
        color[2],
        1.0,
    )

    principled_shader = nodes.new(
        "ShaderNodeBsdfPrincipled"
    )

    principled_shader.inputs[
        "Base Color"
    ].default_value = color

    principled_shader.inputs[
        "Roughness"
    ].default_value = roughness

    mix_shader = nodes.new(
        "ShaderNodeMixShader"
    )

    # Alpha = 0 means fully transparent.
    # Alpha = 1 means fully opaque.
    mix_shader.inputs[
        "Fac"
    ].default_value = float(alpha)

    links.new(
        transparent_shader.outputs["BSDF"],
        mix_shader.inputs[1],
    )
    links.new(
        principled_shader.outputs["BSDF"],
        mix_shader.inputs[2],
    )
    links.new(
        mix_shader.outputs["Shader"],
        output.inputs["Surface"],
    )

    # Blender 4.2+.
    if hasattr(
        material_data,
        "surface_render_method",
    ):
        try:
            material_data.surface_render_method = (
                "DITHERED"
            )
        except TypeError:
            pass

    # Older Blender fallback.
    if hasattr(
        material_data,
        "blend_method",
    ):
        try:
            material_data.blend_method = "HASHED"
        except TypeError:
            pass

    return material_data


def marker_material(
    index: int,
    color: tuple[float, float, float, float],
):
    return material(
        name=f"BallMarkerMaterial_{index}",
        color=color,
        roughness=0.32,
    )

def add_beam(
        name: str,
        location: tuple[float, float, float],
        dimensions: tuple[float, float, float],
        beam_material, # bpy.material
        pass_index: int = 0,
):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)

    beam = bpy.context.object
    beam.name = name
    beam.dimensions = dimensions

    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    beam.data.materials.append(beam_material)
    beam.pass_index = pass_index

    return beam


def add_wall_frame_and_grid(
    surface_id: str,
    plane_x: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    frame_thickness: float,
    grid_spacing: float,
    grid_thickness: float,
    show_frame: bool,
    show_grid: bool,
    frame_material,
) -> list:
    objects = []

    y_center = 0.5 * (y_min + y_max)
    z_center = 0.5 * (z_min + z_max)
    y_length = y_max - y_min
    z_height = z_max - z_min
    depth = max(frame_thickness, grid_thickness) 

    if show_frame:
        # Bottom and top horizontal rails
        for name, z_position in (
            ("bottom", z_min), ("top", z_max)
        ):
            objects.append(
                add_beam(
                    name=f"{surface_id}_frame_{name}",
                    location=(plane_x, y_center, z_position),
                    dimensions=(depth, y_length, frame_thickness),
                    beam_material=frame_material,
                )
            )

        # End posts in the visual y-direction
        for name, y_position in (
            ("front", y_min), ("back", y_max)
        ):
            objects.append(
                add_beam(
                    name=f"{surface_id}_frame_{name}",
                    location=(plane_x, y_position, z_center),
                    dimensions=(depth, frame_thickness, z_height),
                    beam_material=frame_material,
                )
            )

    if show_grid:
        # Lines parallel to z at regular y positions
        y_positions = np.arange(y_min + grid_spacing, y_max, grid_spacing)

        for index, y_position in enumerate(y_positions):
            objects.append(
                add_beam(
                    name=f"{surface_id}_grid_vertical_{index:03d}",
                    location=(plane_x, float(y_position), z_center),
                    dimensions=(depth, grid_thickness, z_height),
                    beam_material=frame_material,
                )
            )

        # Lines parallel to y at regular z positions
        z_positions = np.arange(z_min + grid_spacing, z_max, grid_spacing)
        
        for index, z_position in enumerate(z_positions):
            objects.append(
                add_beam(
                    name=f"{surface_id}_grid_horizontal_{index:03d}",
                    location=(plane_x, y_center, float(z_position)),
                    dimensions=(depth, y_length, grid_thickness),
                    beam_material=frame_material,
                )
            )

    return objects


def patterned_object_material():
    """Noise pattern in body coordinates (moves with the body) mapped by a two-colour ramp.
    Colours, contrast, scale, offset and sharpness are set per job by apply_object_appearance."""
    mat = bpy.data.materials.new("ObjectSurface")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = 0.5
    ramp = nodes.new("ShaderNodeValToRGB")
    links.new(coordinates.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def apply_object_appearance(context: "RendererContext", job: dict) -> None:
    """Per-trajectory colour and pattern of the object, drawn outside Blender
    (rendering/object_appearance.py)."""
    appearance = job.get("object_appearance")
    if appearance is None:
        return
    nodes = context.ball.data.materials[0].node_tree.nodes
    mapping = next(node for node in nodes if node.type == "MAPPING")
    noise = next(node for node in nodes if node.type == "TEX_NOISE")
    ramp = next(node for node in nodes if node.type == "VALTORGB").color_ramp
    bsdf = nodes.get("Principled BSDF")
    mapping.inputs["Location"].default_value = [float(value) for value in appearance["pattern_offset"]]
    noise.inputs["Scale"].default_value = float(appearance["pattern_scale"])
    colour = tuple(float(value) for value in appearance["colour"])
    shade = 1.0 - float(appearance["contrast"])
    dark = (colour[0] * shade, colour[1] * shade, colour[2] * shade, 1.0)
    # Noise values concentrate around 0.5: a hard threshold there splits the surface in two tones.
    if appearance["sharp"]:
        ramp.interpolation = "CONSTANT"
        ramp.elements[0].position, ramp.elements[1].position = 0.0, 0.5
    else:
        ramp.interpolation = "LINEAR"
        ramp.elements[0].position, ramp.elements[1].position = 0.35, 0.65
    ramp.elements[0].color = dark
    ramp.elements[1].color = colour
    bsdf.inputs["Roughness"].default_value = float(appearance["roughness"])


def striped_ball_material(scale: float):
    mat = bpy.data.materials.new("BallTextured")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    texcoord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = scale
    wave.inputs["Distortion"].default_value = 1.2
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.025, 0.055, 0.16, 1.0)
    ramp.color_ramp.elements[1].position = 0.58
    ramp.color_ramp.elements[1].color = (0.88, 0.48, 0.06, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    links.new(texcoord.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    links.new(wave.outputs["Color"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return mat


def cube(name: str, location, scale, mat, pass_index: int):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = scale

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True,
    )
    obj.data.materials.append(mat)
    obj.pass_index = pass_index
    return obj


def configure_rgb_and_segmentation_outputs(
    scene,
    output_root: Path,
    *, 
    write_rgb: bool,
    write_segmentation: bool,
) -> None:
    """
    Configure Blender's compositor to write RGB and semantic
    segmentation from the same render.
    The semantic output is generated from the Object Index pass,
    so no material replacement or second render is required.
    """
    view_layer = scene.view_layers[0]
    view_layer.use_pass_object_index = write_segmentation

    old_tree = scene.compositing_node_group

    tree = bpy.data.node_groups.new(
        name=f"BallRendererCompositor_{scene.name}",
        type="CompositorNodeTree",
    )
    scene.compositing_node_group = tree

    if (
        old_tree is not None
        and old_tree.users == 0
    ):
        bpy.data.node_groups.remove(old_tree)

    nodes = tree.nodes
    links = tree.links

    nodes.clear()

    tree.interface.new_socket(
        name="Image",
        in_out="OUTPUT",
        socket_type="NodeSocketColor",
    )

    render_layers = compositor_node(
        nodes,
        "CompositorNodeRLayers",
        "Render Layers",
        (-900, 200),
    )
    render_layers.layer = view_layer.name

    group_output = compositor_node(
        nodes,
        "NodeGroupOutput",
        "Group Output",
        (900, 350),
    )
    group_output.is_active_output = True

    links.new(
        render_layers.outputs["Image"],
        group_output.inputs["Image"],
    )

    if write_rgb:
        rgb_directory = output_root / "rgb"
        rgb_directory.mkdir(parents=True, exist_ok=True)

        rgb_output = compositor_node(
            nodes,
            "CompositorNodeOutputFile",
            "RGB Output",
            (650, 100),
        )

        rgb_output.format.media_type = "IMAGE"
        rgb_output.directory = str(rgb_directory)
        rgb_output.file_name = "frame_####"
        rgb_output.format.file_format = "PNG"
        rgb_output.format.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
        rgb_output.format.color_depth = "8"
        rgb_output.use_file_extension = True

        links.new(
            render_layers.outputs["Image"],
            rgb_output.inputs[0],
        )


    if write_segmentation:
        segmentation_directory = output_root / "segmentation"

        index_socket = render_layers.outputs.get("IndexOB")
        if index_socket is None:
            print(
                "T[WARN] The active Blender render engine does not expose "
                "the Object Index compositor pass. Segmentation output is disabled."
            )
            write_segmentation = False
            return
        segmentation_directory.mkdir(parents=True, exist_ok=True)

        segmentation_output = compositor_node(
            nodes,
            "CompositorNodeOutputFile",
            "Segmentation Output",
            (900, -250),
        )
        segmentation_output.format.media_type = "IMAGE"
        segmentation_output.directory = str(segmentation_directory)
        segmentation_output.file_name= "frame_####"
        segmentation_output.format.file_format = "PNG"
        segmentation_output.format.color_mode = "RGB"
        segmentation_output.format.color_depth = "8"
        
        # Start the segmentation image at black
        segmentation_image = None

        semantic_classes = [
            (class_index, color) for class_index, color
            in sorted(SEMANTIC_COLOR.items())
            if class_index != 0
        ]

        for sequence_index, (class_index, color) in enumerate(semantic_classes):
            y_position = -100.0 - 220.0 * sequence_index

            mask_socket = create_index_mask(
                nodes, links, 
                index_socket=index_socket, 
                class_index=class_index, 
                y_position=y_position,
            )

            color_node = compositor_node(
                nodes,
                "CompositorNodeRGB",
                f"Semantic Color {class_index}",
                (0, y_position),
            )
            color_node.outputs["RGBA"].default_value = (
                float(color[0]), float(color[1]), float(color[2]), float(color[3])
            )

            masked_color = compositor_node(
                nodes,
                "CompositorNodeMixRGB",
                f"Mask Semantic Color {class_index}",
                (220, y_position),
            )
            masked_color.blend_type = "MULTIPLY"
            masked_color.inputs[0].default_value = 1.0

            links.new(
                color_node.ouputs["RGBA"],
                masked_color.inputs[1],
            )
            links.new(
                mask_socket,
                masked_color.inputs[2],
            )

            if segmentation_image is None:
                segmentation_image = masked_color.outputs[0]
            else:
                add_node = compositor_node(
                    nodes,
                    "CompositorNodeMixRBG",
                    f"Add Semantic Color {class_index}",
                    (480, y_position),
                )
                add_node.blend_type = "ADD"
                add_node.inputs[0].default_value = 1.0

                links.new(
                    segmentation_image,
                    add_node.inputs[1],
                )
                links.new(
                    masked_color.outputs[0],
                    add_node.inputs[2],
                )

                segmentation_image = add_node.outputs[0]

        if segmentation_image is None:
            raise RuntimeError(
                "No non-background semantic classes were configured."
            )

        links.new(
            segmentation_image,
            segmentation_output.inputs[0]
        )


@dataclass
class RendererContext:
    scene: object
    environment_objects: list
    ball: object
    ball_markers: object
    environment_signature: str
    ball_signature: str


def environment_signature(job: dict) -> str:
    """
    Identify everything requiring rebuilding of camera, lighting,
    materials, and environment geometry.
    """
    payload = {
        "environment": job["environment"],
        "render": {
            "engine": job["render"]["engine"],
            "width": job["render"]["width"],
            "height": job["render"]["height"],
            "fps": job["render"]["fps"],
            "samples": job["render"]["samples"],
            "transparent_background": (
                job["render"]["transparent_background"]
            ),
            "fixed_visual_y_extent": (
                job["render"]["fixed_visual_y_extent"]
            ),
            "wall_thickness": (
                job["render"]["wall_thickness"]
            ),
            "camera": job["render"]["camera"],
            "camera_motion": job["render"]["camera_motion"],
            "lighting": job["render"]["lighting"],
            "environment": job["render"]["environment"],
        },
    }

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

def ball_signature(job: dict) -> str:
    payload = {
        "body": job["body"],
        "ball": job["render"]["ball"],
    }

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)


def clean_output_directory(output_root: Path, job: dict) -> None:
    """
    Prevent stale frames from an earlier interrupted render from
    being mistaken for current output.
    """
    outputs = job["render"]["outputs"]

    if outputs["rgb"]:
        shutil.rmtree(output_root / "rgb", ignore_errors=True)

    if outputs["segmentation"]:
        shutil.rmtree(output_root / "segmentation", ignore_errors=True)

    success_marker = output_root / "_SUCCESS"
    if success_marker.exists():
        success_marker.unlink()


def apply_room_appearance(context: RendererContext, job: dict) -> None:
    """Per-trajectory wall colours, checkers, open walls and light energies, drawn outside
    Blender (rendering/room_appearance.py). The room is built once; this only updates it."""
    appearance = job.get("room_appearance")
    if appearance is None:
        return
    walls = {obj.name: obj for obj in context.environment_objects}
    for name, wall in appearance["walls"].items():
        obj = walls[name]
        obj.hide_render = bool(wall["open"])
        if "texture" in wall:
            previous = obj.data.materials[0]
            obj.data.materials[0] = textured_wall_material(
                f"{name}_texture", tuple(float(value) for value in wall["colour"]),
                wall["texture"], obj.dimensions,
            )
            if previous.users == 0:
                bpy.data.materials.remove(previous)
            continue
        nodes = obj.data.materials[0].node_tree.nodes
        mapping = next(node for node in nodes if node.type == "MAPPING")
        checker = next(node for node in nodes if node.type == "TEX_CHECKER")
        size = float(wall["checker_size"])
        mapping.inputs["Scale"].default_value = [max(1.0, float(d) / size) for d in obj.dimensions]
        colour = tuple(float(value) for value in wall["colour"])
        contrast = float(wall["checker_contrast"])
        checker.inputs["Color1"].default_value = lighten_color(colour, contrast / 2.0)
        checker.inputs["Color2"].default_value = darken_color(colour, contrast / 2.0)
    lighting = job["render"]["lighting"]
    key_energy = float(lighting["key_energy"]) * float(appearance["key_energy_scale"])
    fill_energy = float(lighting["fill_energy"]) * float(appearance["fill_energy_scale"])
    bpy.data.objects["Key"].data.energy = key_energy
    bpy.data.objects["Fill"].data.energy = fill_energy
    background = context.scene.world.node_tree.nodes["Background"]
    background.inputs["Strength"].default_value = float(appearance["world_strength"])


def apply_lights(job: dict) -> None:
    """Per-trajectory lights (rendering/lights.py) replace the fixed key and fill lights."""
    lights = job.get("lights")
    if lights is None:
        return
    for obj in [obj for obj in bpy.data.objects if obj.name.startswith("TrajectoryLight_")]:
        light_data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.lights.remove(light_data)
    for name in ("Key", "Fill"):
        bpy.data.objects[name].hide_render = True
    for light in lights:
        add_area_light(light["name"], tuple(light["location"]), float(light["energy"]),
                       float(light["size"]), tuple(light["target"]))


def render_one_job(context: RendererContext | None, job: dict) -> RendererContext:
    context = ensure_compatibility_context(context, job)
    apply_room_appearance(context, job)
    apply_object_appearance(context, job)
    apply_lights(job)
    output_root = Path(job["output_directory"])
    output_root.mkdir(parents=True, exist_ok=True)

    clean_output_directory(output_root, job)

    with np.load(job["state_npz"]) as loaded:
        states = {
            key: np.asarray(loaded[key])
            for key in loaded.files
        }

    outputs = job["render"]["outputs"]

    if outputs["depth"]:
        print(
            "[WARN] Depth requested but not implemented; "
            "RGB and segmentation will be rendered."
        )
    if outputs["rgb"] or outputs["segmentation"]:
        frame_count = render_rgb(
            scene=context.scene,
            output_root=output_root,
            ball=context.ball,
            ball_markers=context.ball_markers,
            environment_objects=context.environment_objects,
            states=states,
            write_rgb=bool(outputs["rgb"]),
            write_segmentation=bool(outputs["segmentation"])
        )
    else:
        frame_count = int(len(states["time"]))

    if outputs.get("object_labels"):
        write_object_labels(job, states, output_root)
    write_sidecar(job, states, output_root)
    make_preview(job, output_root)

    success_marker = output_root / "_SUCCESS"
    success_marker.write_text(
        json.dumps(
            {
                "trajectory_id": job["trajectory_id"],
                "frame_count": frame_count,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"[OK] Rendered {job['trajectory_id']} "
        f"to {output_root}."
    )

    return context



def initialise_renderer(job:dict) -> RendererContext:
    clear_scene()
    setup_scene(job)

    environment_objects = build_environment(job)
    ball, ball_markers = setup_ball(job)

    return RendererContext(
        scene=bpy.context.scene,
        environment_objects=environment_objects,
        ball=ball,
        ball_markers=ball_markers,
        environment_signature=environment_signature(job),
        ball_signature=ball_signature(job)
    )


def ensure_compatibility_context(context: RendererContext | None, job: dict) -> RendererContext:
    required_environment = environment_signature(job)
    if (
        context is None
        or context.environment_signature != required_environment
    ):
        return initialise_renderer(job)

    required_ball = ball_signature(job)
    if context.ball_signature != required_ball:
        rebuild_ball(context, job)

    return context



def room_bounds(job: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper corners [3] in m of the room enclosing scene, camera reach and lights.

    Each free-flight reference plane becomes the room wall on its side; the other three walls
    are placed ROOM_CLEARANCE beyond the farthest camera position (base camera plus
    camera_motion.maximum_offset) and the lights. With per-trajectory lights the job carries the
    bounds (without the fixed lights).
    """
    if "room_bounds" in job:  # drawn lights: rendering/lights.room_bounds placed them inside
        return tuple(np.asarray(bound, dtype=float) for bound in job["room_bounds"])
    render = job["render"]
    reach = float(render["camera_motion"]["maximum_offset"]) + ROOM_CLEARANCE
    camera = np.asarray(render["camera"]["location"], dtype=float)
    lights = np.asarray((KEY_LIGHT_LOCATION, FILL_LIGHT_LOCATION), dtype=float)
    lower = np.minimum(camera - reach, lights.min(axis=0) - ROOM_CLEARANCE)
    upper = np.maximum(camera + reach, lights.max(axis=0) + ROOM_CLEARANCE)
    for surface in job["environment"]["surfaces"]:
        normal = np.asarray(surface["normal"], dtype=float)
        axis = int(np.argmax(np.abs(normal)))
        if normal[axis] > 0.0:
            lower[axis] = float(surface["point"][axis])
        else:
            upper[axis] = float(surface["point"][axis])
    if np.any(camera - reach < lower) or np.any(camera + reach > upper):
        raise ValueError("The camera reach crosses a reference plane; no room can enclose it.")
    return lower, upper


def build_room(job: dict) -> list:
    """Six textured walls (inner faces at the room bounds), each with its own base colour."""
    render = job["render"]
    environment_render = render["environment"]
    thickness = float(render["wall_thickness"])
    checker_size = float(environment_render["checker_size"])
    contrast = float(environment_render["checker_contrast"])
    lower, upper = room_bounds(job)
    span = upper - lower + 2.0 * thickness
    centre = 0.5 * (lower + upper)
    walls = []
    for axis in range(3):
        for side, bound, direction in (("lower", lower, -1.0), ("upper", upper, 1.0)):
            location = centre.copy()
            location[axis] = bound[axis] + direction * thickness / 2.0
            dimensions = span.copy()
            dimensions[axis] = thickness
            name = f"room_{'xyz'[axis]}_{side}"
            material_data = checkerboard_material(
                f"{name}_checker", ROOM_COLOURS[(axis, side)], contrast=contrast,
                cell_counts=tuple(max(1.0, value / checker_size) for value in dimensions),
                roughness=0.75,
            )
            walls.append(cube(name, tuple(location), tuple(dimensions), material_data, pass_index=0))
    return walls


def build_environment(job: dict):
    if job["render"]["environment"]["enclosure"]:
        return build_room(job)
    render = job["render"]
    environment_render = render["environment"]
    visual_y_extent = float(render["fixed_visual_y_extent"])
    wall_thickness = float(render["wall_thickness"])
    frame_thickness = float(environment_render["frame_thickness"])
    grid_spacing = float(environment_render["grid_spacing"])
    grid_thickness = float(environment_render["grid_thickness"])
    show_frame = float(environment_render["show_near_wall_frame"])
    show_grid = float(environment_render["show_near_wall_grid"])
    floor_margin = float(environment_render["floor_margin"])

    environment_kind = str(job["environment"].get("kind", ""))
    is_free_flight = environment_kind == "free-flight"
    channel_width = float(job["environment"].get("channel_width") or 2.0)
    visual_x_center = 0.0 if is_free_flight else channel_width / 2.0
    visual_x_length = 2.0 * visual_y_extent if is_free_flight else channel_width
    surfaces = {s["surface_id"]: s for s in job["environment"]["surfaces"]}
    camera_location = np.asarray(
            render["camera"]["location"], dtype=float
        )
    near_wall_id = camera_facing_wall(
        surfaces=surfaces,
        camera_location=camera_location
    )
    representation = environment_render["representation"]
    checker_size = float(environment_render["checker_size"])
    checker_contrast = float(environment_render["checker_contrast"])
    y_length = 2.0 * visual_y_extent
    wall_height = 2.0
    wall_cell_counts = (1.0, max(1.0, y_length / checker_size), max(1.0, wall_height / checker_size)) 
    floor_cell_counts = (max(1.0, visual_x_length / checker_size), max(1.0, y_length / checker_size), 1.0)
    rear_cell_counts = (
        max(1.0, visual_x_length / checker_size),
        1.0,
        max(1.0, 2.0 * wall_height / checker_size),
    )

    opaque_wall_material = checkerboard_material("WallCheckerBoard", (0.27, 0.24, 0.43, 1.0), contrast=checker_contrast, cell_counts=wall_cell_counts, roughness=0.72)
    rear_wall_material = checkerboard_material(
        "RearWallCheckerBoard",
        (0.24, 0.31, 0.38, 1.0),
        contrast=checker_contrast,
        cell_counts=rear_cell_counts,
        roughness=0.72,
    )
    floor_material = checkerboard_material(name="FloorCheckerBoard",
                                           base_color=(0.28, 0.24, 0.20, 1.0), contrast=checker_contrast, cell_counts=floor_cell_counts, roughness=0.82)
    alpha = render["environment"]["near_wall_alpha"]
    transparent_wall_material = transparent_surface_material(
        name="NearWallTransparent",
        color=(0.42, 0.58, 0.68, 1.0),
        alpha=float(alpha),
        roughness=0.0,
    )
    boundary_material = grid_line_material()
    
    visual_objects = []
    
    for pass_index, (surface_id, surface) in enumerate(surfaces.items(), start=2):
        point = np.asarray(surface["point"], dtype=float)
        normal = np.asarray(surface["normal"], dtype=float)
        dominant_axis = int(np.argmax(np.abs(normal)))
        is_near_wall = (surface_id == near_wall_id)

        if dominant_axis == 0:  # vertical x wall
            plane_x = float(point[0])
            location = (plane_x - normal[0] * wall_thickness / 2.0, 0.0, wall_height / 2.0)
            scale = (wall_thickness, y_length, wall_height)
            selected_material = (
                transparent_wall_material if (
                    is_near_wall and representation in ("cutaway", "boundaries_only")
                ) else opaque_wall_material
            )
            visual_objects.append(
                cube(
                    name=surface_id,
                    location=location,
                    scale=scale,
                    mat=selected_material,
                    pass_index=pass_index
                )
            )
            if is_near_wall:
                visual_objects.extend(
                    add_wall_frame_and_grid(
                        surface_id=surface_id,
                        plane_x=plane_x,
                        y_min=-visual_y_extent,
                        y_max=visual_y_extent,
                        z_min=0.0,
                        z_max=wall_height,
                        frame_thickness=frame_thickness,
                        grid_spacing=grid_spacing,
                        grid_thickness=grid_thickness,
                        show_frame=show_frame,
                        show_grid=show_grid,
                        frame_material=boundary_material,
                    )
                )
        elif dominant_axis == 1: # rear y reference plane
            plane_y = float(point[1])
            location = (
                visual_x_center,
                plane_y - normal[1] * wall_thickness / 2.0,
                0.0,
            )
            scale = (visual_x_length, wall_thickness, 2.0 * wall_height)
            visual_objects.append(
                cube(
                    name=surface_id,
                    location=location,
                    scale=scale,
                    mat=rear_wall_material,
                    pass_index=pass_index
                )
            )
        elif dominant_axis == 2:  # floor
            floor_z = float(point[2])
            location = (visual_x_center, 0.0,
                        floor_z - normal[2] * wall_thickness / 2.0)
            scale = (visual_x_length + 2.0 * floor_margin,
                     y_length, wall_thickness)

            visual_objects.append(
                cube(
                    name=surface_id,
                    location=location,
                    scale=scale,
                    mat=floor_material,
                    pass_index=pass_index
                )
            )


    return visual_objects


def look_at(camera, target) -> None:
    direction = Vector(target) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_camera(config: dict):
    data = bpy.data.cameras.new("Camera")
    data.lens = float(config["focal_length_mm"])
    data.sensor_width = float(config["sensor_width_mm"])
    camera = bpy.data.objects.new("Camera", data)
    bpy.context.collection.objects.link(camera)
    camera.location = tuple(config["location"])
    look_at(camera, config["target"])
    bpy.context.scene.camera = camera
    return camera


def camera_facing_wall(
    surfaces: list[dict],
    camera_location: np.ndarray,
) -> str:
    vertical_walls = []
    for surface_key in surfaces.keys():
        surface = surfaces[surface_key]
        normal = np.asarray(
            surface["normal"],
            dtype=float,
        )

        if abs(normal[0]) < 0.9:
            continue

        point = np.asarray(
            surface["point"],
            dtype=float,
        )

        distance = abs(
            np.dot(
                camera_location - point,
                normal,
            )
        )

        vertical_walls.append(
            (
                distance,
                surface["surface_id"],
            )
        )

    if not vertical_walls:
        raise ValueError(
            "No x-normal vertical walls found."
        )

    return min(vertical_walls)[1]


def add_area_light(name: str, location, energy: float, size: float, target):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    light = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(light)
    light.location = location
    direction = Vector(target) - light.location
    light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return light


def setup_scene(job: dict):
    cfg = job["render"]
    scene = bpy.context.scene
    requested_engine = cfg["engine"]
    try:
        scene.render.engine = requested_engine
    except TypeError:
        # Blender 4.x uses BLENDER_EEVEE_NEXT; some Blender 5.x builds expose BLENDER_EEVEE.
        fallback = "BLENDER_EEVEE" if requested_engine == "BLENDER_EEVEE_NEXT" else "BLENDER_EEVEE_NEXT"
        scene.render.engine = fallback
    scene.render.resolution_x = int(cfg["width"])
    scene.render.resolution_y = int(cfg["height"])
    scene.render.resolution_percentage = 100
    scene.render.fps = int(cfg["fps"])
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if cfg["transparent_background"] else "RGB"
    scene.render.film_transparent = bool(cfg["transparent_background"])
    scene.render.use_file_extension = True
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.look = "AgX - Medium High Contrast"
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = int(cfg["samples"])
    else:
        configured = False
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = int(cfg["samples"])
                configured = True

        if not configured:
            print(
                "[WARN] Could not configure EEVEE render "
                "samples through this Blender Python API.")

    world = bpy.data.worlds.new("World") if bpy.data.worlds.get("World") is None else bpy.data.worlds["World"]
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.035, 0.045, 0.065, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = float(cfg["lighting"]["world_strength"])

    add_camera(cfg["camera"])
    lighting = cfg["lighting"]
    target = lighting.get("light_target") or cfg["camera"]["target"]
    key_location = lighting.get("key_location") or KEY_LIGHT_LOCATION
    fill_location = lighting.get("fill_location") or FILL_LIGHT_LOCATION
    add_area_light("Key", key_location, float(lighting["key_energy"]), float(lighting["key_size"]), target)
    add_area_light("Fill", fill_location, float(lighting["fill_energy"]), float(lighting["fill_size"]), target)


def remove_object_and_mesh(obj) -> None:
    mesh = obj.data if obj.type == "MESH" else None

    bpy.data.objects.remove(obj, do_unlink=True)
    if (
        mesh is not None
        and mesh.users == 0
    ):
        bpy.data.meshes.remove(mesh)


def setup_ball(job: dict):
    """Build the body and its marker spheres from job["body"] (body frame, m)."""
    body = job["body"]
    config = job["render"]["ball"]

    if body["sphere_radius"] is not None:
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=64, ring_count=32, radius=float(body["sphere_radius"]), location=(0.0, 0.0, 0.0))
        ball = bpy.context.object
        bpy.ops.object.shade_smooth()
    else:
        # Polyhedra keep flat shading so their edges and corners stay visible.
        mesh = bpy.data.meshes.new("Ball")
        mesh.from_pydata(
            [tuple(vertex) for vertex in body["vertices"]], [], [tuple(face) for face in body["faces"]]
        )
        mesh.update()
        ball = bpy.data.objects.new("Ball", mesh)
        bpy.context.scene.collection.objects.link(ball)

    ball.name = "Ball"
    ball.rotation_mode = "QUATERNION"
    if config.get("appearance") is not None:
        ball.data.materials.append(patterned_object_material())
    else:
        ball.data.materials.append(
            material(
                "BallBase",
                tuple(config["base_color"]),
                float(config["roughness"])
            )
        )
    ball.pass_index = 1

    markers = []

    for index, marker_spec in enumerate(body["markers"]):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=24,
            ring_count=12,
            radius=float(body["marker_radius"]),
            location=(0.0, 0.0, 0.0),
        )
        marker = bpy.context.object
        marker.name = f"BallMarker_{index}"
        marker.parent = ball
        marker.location = tuple(marker_spec["centre"])
        marker.pass_index = 1
        marker.data.materials.append(marker_material(index, tuple(marker_spec["color"])))
        bpy.ops.object.shade_smooth()
        markers.append(marker)
    return ball, markers


def rebuild_ball(context: RendererContext, job: dict) -> None:
    for marker in list(context.ball_markers):
        remove_object_and_mesh(marker)

    remove_object_and_mesh(context.ball)

    ball, ball_markers = setup_ball(job)

    context.ball = ball
    context.ball_markers = ball_markers
    context.ball_signature = ball_signature(job)


def animate_ball(scene, ball, states) -> int: 
    frame_count = len(states["time"])

    if frame_count < 1:
        raise ValueError("Cannot animate a trajectory with no states.")

    ball.animation_data_clear()
    ball.rotation_mode = "QUATERNION"

    for index in range(frame_count):
        frame = index + 1
        px, py, pz = tuple(
            float(x)
            for x in states["position"][index]
        )

        qx, qy, qz, qw = (
            float(x)
            for x in states["quaternion_xyzw"][index]
        )
        ball.location = (px, py, pz)
        ball.rotation_quaternion = (qw, qx, qy, qz)

        ball.keyframe_insert(
            data_path="location",
            frame=frame,
            group="Trajectory",
        )
        ball.keyframe_insert(
            data_path="rotation_quaternion",
            frame=frame,
            group="Trajectory",
        )

    
    # Simulation samples must not be smoothed between frames.
    # Linear interpolation preserves the supplied resampled states.
    # Avoid Bezier interpolation as it focusses on visually smooth, but not physically correct.

    animation_data = ball.animation_data
    if (
        animation_data is None
        or animation_data.action is None
    ):
        raise RuntimeError("Blender did not create animation data for the ball.")
    action = animation_data.action

    for array_index in range(3):
        fcurve = action.fcurve_ensure_for_datablock(
            datablock=ball,
            data_path="location",
            index=array_index,
            group_name="Trajectory",
        )

        for keyframe_point in fcurve.keyframe_points:
            keyframe_point.interpolation = "LINEAR"

    for array_index in range(4):
            fcurve = action.fcurve_ensure_for_datablock(
                datablock=ball,
                data_path="rotation_quaternion",
                index=array_index,
                group_name="Trajectory",
            )
    
            for keyframe_point in fcurve.keyframe_points:
                keyframe_point.interpolation = "LINEAR"
    
    scene.frame_start = 1
    scene.frame_end = frame_count
    scene.frame_step = 1

    # Force the first state to be evaluated before rendering starts.
    scene.frame_set(1)
    bpy.context.view_layer.update()

    return frame_count


def animate_camera(camera, states) -> None:
    """Keyframe the camera pose of every frame (Blender axes, quaternion wxyz, from the job).

    Frames are rendered exactly at the keyframes; linear interpolation only avoids overshoot.
    """
    camera.animation_data_clear()
    camera.rotation_mode = "QUATERNION"
    for index, (location, quaternion) in enumerate(
        zip(states["camera_position"], states["camera_rotation_blender_wxyz"], strict=True)
    ):
        camera.location = tuple(float(value) for value in location)
        camera.rotation_quaternion = tuple(float(value) for value in quaternion)
        camera.keyframe_insert(data_path="location", frame=index + 1, group="Camera")
        camera.keyframe_insert(data_path="rotation_quaternion", frame=index + 1, group="Camera")
    action = camera.animation_data.action
    for data_path, size in (("location", 3), ("rotation_quaternion", 4)):
        for array_index in range(size):
            fcurve = action.fcurve_ensure_for_datablock(
                datablock=camera, data_path=data_path, index=array_index, group_name="Camera",
            )
            for keyframe_point in fcurve.keyframe_points:
                keyframe_point.interpolation = "LINEAR"


def render_rgb(
    scene, 
    output_root: Path, 
    ball, 
    ball_markers, 
    environment_objects, 
    states,
    *,
    write_rgb: bool,
    write_segmentation: bool,
) -> int:
    """
    Animate one trajectory and render RGB and segmentation together.
    RGB and segmentation are emitted by compositor File Output nodes
    during the same Blender render operation.

    Returns
    -------
    int
        Number of rendered frames.
    """
    rgb_dir = output_root / "rgb"
    segmentation_dir = output_root / "segmentation"

    if write_rgb:
        rgb_dir.mkdir(parents=True, exist_ok=True)
    if write_segmentation:
        segmentation_dir.mkdir(parents=True, exist_ok=True)

    assign_semantic_indices(
        ball=ball,
        ball_markers=ball_markers,
        environment_objects=environment_objects,
    )

    frame_count = animate_ball(scene, ball, states)
    animate_camera(scene.camera, states)
    scene.frame_set(1)

    configure_rgb_and_segmentation_outputs(
        scene=scene,
        output_root=output_root,
        write_rgb=write_rgb,
        write_segmentation=write_segmentation,
    )

    # File Output nodes write the actual dataset images.
    # This main filepath is only a harmless fallback.
    scene.render.filepath = str(rgb_dir / "frame_")


    bpy.ops.render.render(animation=True, write_still=False, use_viewport=False)

    return frame_count



def write_object_labels(job: dict, states: dict[str, np.ndarray], output_root: Path) -> None:
    """labels.npz: the object's per-frame labels from geometry (rendering/object_masks.py, loaded
    by path: Blender's Python cannot import the package)."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "object_masks.py"
    spec = importlib.util.spec_from_file_location("object_masks", path)
    masks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(masks)
    cfg = job["render"]
    focal_px = float(cfg["camera"]["focal_length_mm"]) / float(cfg["camera"]["sensor_width_mm"]) \
        * max(int(cfg["width"]), int(cfg["height"]))
    labels = masks.trajectory_labels(
        job["body"], states, focal_px, (int(cfg["height"]), int(cfg["width"])))
    np.savez_compressed(output_root / "labels.npz", labels=labels)


def write_sidecar(job: dict, states: dict[str, np.ndarray], output_root: Path):
    required_fields = {
        "time",
        "position",
        "quaternion_xyzw",
        "linear_velocity",
        "angular_velocity",
        *CAMERA_STATES,
    }
    missing_fields = required_fields.difference(states)

    if missing_fields:
        raise ValueError(
            "Cannot write trajectory sidecar because the "
            "following state fields are missing: "
            f"{sorted(missing_fields)}."
        )

    frame_count = int(len(states["time"]))

    np.savez_compressed(
        output_root / "states.npz", 
        **{
            key: np.asarray(value) 
            for key, value in states.items()
            if key not in BLENDER_ONLY_STATES
        },
    )
    metadata = {
        "schema_version": job["schema_version"],
        "trajectory_id": job["trajectory_id"],
        "camera_mode": job["camera_mode"],
        "camera_axes": "opencv: x right, y down, z forward",
        "environment": job["environment"],
        "render": job["render"],
        "room_appearance": job.get("room_appearance"),
        "lights": job.get("lights"),
        "frame_count": frame_count,
        "quaternion_input_order": "xyzw",
        "blender_quaternion_order": "wxyz",
        "segmentation_colors_rgb": {
            "background": [0, 0, 0], "ball": [255, 0, 0], "floor": [0, 255, 0],
            "left_wall": [0, 0, 255], "right_wall": [255, 255, 0], "wall": [0, 0, 255]
        },
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")



def make_preview(job: dict, output_root: Path):
    if not job["render"]["outputs"]["preview_mp4"] or not job["render"]["outputs"]["rgb"]:
        return
    ffmpeg = "ffmpeg"
    command = [ffmpeg, 
               "-y", 
               "-framerate", str(job["render"]["fps"]),
               "-start_number", "1",
               "-i", str(output_root / "rgb" / "frame_%04d.png"),
               "-c:v", "libx264", 
               "-pix_fmt", "yuv420p", 
               "-crf", "18",
               str(output_root / "preview.mp4")]
    try:
        subprocess.run(command, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"[WARN] Could not create preview MP4: {error}")


def load_job(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_batch(path: Path) -> list:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    job_paths = payload.get("jobs")

    if not isinstance(job_paths, list):
        raise ValueError(f"Batch file {path} has no 'jobs' list.")

    return [
        Path(job_path).resolve()
        for job_path in job_paths
    ]

def main() -> None:
    args = arguments()

    if args.job is not None:
        job_paths = [args.job.resolve()]
    else:
        job_paths = load_batch(args.batch.resolve())

    if not job_paths:
        print("[OK] No jobs in batch.")
        return

    context: RendererContext | None = None

    for job_path in job_paths:
        job = load_job(job_path)

        try:
            context = render_one_job(context, job)
        except Exception:
            print(
                f"[ERROR] Failed while rendering "
                f"{job_path}",
                file=sys.stderr,
            )
            raise

    print(
        f"[OK] Completed batch containing "
        f"{len(job_paths)} trajectories."
    )


if __name__ == "__main__":
    main()
