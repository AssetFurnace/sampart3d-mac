"""
Fast, zero-Blender 16-view RGB + linear Z-depth renderer using ModernGL.

Produces the exact directory layout, camera convention (c2w_opengl), unit-cube
normalization, and float32 camera-space Z-depth expected by SAMPart3D's
SAMPart3DDataset16Views — in <1 second on Apple Silicon (CGL) or Linux (EGL).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import moderngl
import numpy as np
from PIL import Image
import trimesh


ELEV_LIST = [25, 40, 25, 40, 25, 40, 25, 40, -25, -40, -25, -40, -25, -40, -25, -40]
AZIM_LIST = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] * 2

# glTF (+Y up) -> Blender (+Z up): (x, y, z) -> (x, -z, y)
GLTF_TO_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

VERT_SHADER = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_mv;
uniform mat3 u_normal_mat;

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_color;

out vec3 v_pos_cam;
out vec3 v_normal_cam;
out vec2 v_uv;
out vec3 v_color;

void main() {
    vec4 pos_cam = u_mv * vec4(in_pos, 1.0);
    v_pos_cam = pos_cam.xyz;
    v_normal_cam = normalize(u_normal_mat * in_normal);
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FRAG_SHADER = """
#version 330
uniform int u_use_tex;
uniform sampler2D u_tex;

in vec3 v_pos_cam;
in vec3 v_normal_cam;
in vec2 v_uv;
in vec3 v_color;

layout(location = 0) out vec4 out_rgba;
layout(location = 1) out float out_depth;

void main() {
    vec3 base_col = v_color;
    if (u_use_tex == 1) {
        vec4 texel = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y));
        base_col = texel.rgb;
    }

    // Soft studio lighting in camera space (key + fill + ambient)
    vec3 N = normalize(v_normal_cam);
    if (!gl_FrontFacing) N = -N;
    vec3 L_key = normalize(vec3(0.35, 0.6, 0.75));
    vec3 L_fill = normalize(vec3(-0.6, -0.2, 0.5));
    float diff_key = max(dot(N, L_key), 0.0);
    float diff_fill = max(dot(N, L_fill), 0.0);
    float light = 0.50 + 0.42 * diff_key + 0.16 * diff_fill;

    vec3 rgb = clamp(base_col * light, 0.0, 1.0);
    out_rgba = vec4(rgb, 1.0);
    // Linear positive camera-space depth (-z_c), matching Blender Z-pass
    out_depth = -v_pos_cam.z;
}
"""


def _look_at_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build OpenGL 4x4 camera-to-world matrix (camera looks along -Z, +Y up)."""
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    z_cam = -forward
    x_cam = np.cross(forward, up)
    x_norm = np.linalg.norm(x_cam)
    if x_norm < 1e-6:
        x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_cam = x_cam / x_norm
    y_cam = np.cross(z_cam, x_cam)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_cam
    c2w[:3, 1] = y_cam
    c2w[:3, 2] = z_cam
    c2w[:3, 3] = eye
    return c2w


def _perspective_matrix(fov_x: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Standard OpenGL perspective projection matrix from horizontal FOV."""
    fx = 1.0 / math.tan(0.5 * fov_x)
    fy = fx * aspect
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = fx
    proj[1, 1] = fy
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    return proj


def _extract_submeshes(mesh_path: str) -> List[trimesh.Trimesh]:
    """Load mesh or scene and return list of Trimesh instances with transforms applied."""
    loaded = trimesh.load(mesh_path)
    if isinstance(loaded, trimesh.Scene):
        submeshes = []
        for node_name in loaded.graph.nodes_geometry:
            tf, geom_name = loaded.graph[node_name]
            geom = loaded.geometry[geom_name]
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                m = geom.copy()
                m.apply_transform(tf)
                submeshes.append(m)
        if not submeshes:
            m = loaded.dump(concatenate=True)
            submeshes = [m]
        return submeshes
    return [loaded]


def _extract_texture_image(mesh: trimesh.Trimesh) -> Optional[Image.Image]:
    """Return PIL RGB texture image if mesh has UV texture, else None."""
    vis = getattr(mesh, "visual", None)
    if vis is None or not hasattr(vis, "uv") or vis.uv is None:
        return None
    mat = getattr(vis, "material", None)
    if mat is None:
        return None
    tex = getattr(mat, "baseColorTexture", None)
    if tex is None:
        tex = getattr(mat, "image", None)
    if tex is None:
        return None
    if isinstance(tex, Image.Image):
        return tex.convert("RGB")
    if isinstance(tex, np.ndarray):
        return Image.fromarray(tex).convert("RGB")
    return None


def _build_submesh_arrays(
    mesh: trimesh.Trimesh,
    scale: float,
    offset: np.ndarray,
) -> Tuple[np.ndarray, Optional[Image.Image]]:
    """
    Build interleaved per-corner vertex buffer (F*3, 11):
      pos(3), normal(3), uv(2), color(3)
    in Blender Z-up normalized coordinates.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    verts = verts @ GLTF_TO_BLENDER
    verts = verts * scale + offset

    faces = np.asarray(mesh.faces, dtype=np.int64)
    tri_pos = verts[faces].reshape(-1, 3).astype(np.float32)

    # Smooth vertex normals transformed into Z-up space
    vnorm = np.asarray(mesh.vertex_normals, dtype=np.float64) @ GLTF_TO_BLENDER
    nlen = np.linalg.norm(vnorm, axis=-1, keepdims=True)
    vnorm = vnorm / np.maximum(nlen, 1e-8)
    tri_norm = vnorm[faces].reshape(-1, 3).astype(np.float32)

    tex_img = _extract_texture_image(mesh)
    if tex_img is not None:
        uvs = np.asarray(mesh.visual.uv, dtype=np.float32)
        tri_uv = uvs[faces].reshape(-1, 2)
    else:
        tri_uv = np.zeros((len(tri_pos), 2), dtype=np.float32)

    # Vertex/face color fallback
    tri_col = np.full((len(tri_pos), 3), 0.78, dtype=np.float32)
    vis = getattr(mesh, "visual", None)
    if tex_img is None and vis is not None:
        if getattr(vis, "kind", None) == "vertex" and getattr(vis, "vertex_colors", None) is not None:
            vc = np.asarray(vis.vertex_colors, dtype=np.float32)[:, :3]
            if vc.max() > 1.0:
                vc = vc / 255.0
            tri_col = vc[faces].reshape(-1, 3)
        elif getattr(vis, "kind", None) == "face" and getattr(vis, "face_colors", None) is not None:
            fc = np.asarray(vis.face_colors, dtype=np.float32)[:, :3]
            if fc.max() > 1.0:
                fc = fc / 255.0
            tri_col = np.repeat(fc, 3, axis=0)
        elif hasattr(vis, "material") and hasattr(vis.material, "baseColorFactor"):
            bcf = vis.material.baseColorFactor
            if bcf is not None:
                c = np.asarray(bcf[:3], dtype=np.float32)
                if c.max() > 1.0:
                    c = c / 255.0
                tri_col[:] = c

    interleaved = np.concatenate([tri_pos, tri_norm, tri_uv, tri_col], axis=1).astype(np.float32)
    return interleaved, tex_img


def render_16views(
    mesh_path: str,
    output_dir: str,
    resolution: int = 512,
    normalization_range: float = 1.0,
) -> Path:
    """
    Render 16 perspective RGBA (.webp) + float32 camera-space Z-depth (.npy)
    views and write meta.json into output_dir.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    submeshes = _extract_submeshes(mesh_path)

    # Compute combined Z-up bounding box matching blender_render_16views.py
    all_v = np.concatenate(
        [np.asarray(m.vertices, dtype=np.float64) @ GLTF_TO_BLENDER for m in submeshes],
        axis=0,
    )
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    extent = vmax - vmin
    scale = float(normalization_range / max(float(extent.max()), 1e-8))
    scaled_vmin = vmin * scale
    scaled_vmax = vmax * scale
    bbox_size = scaled_vmax - scaled_vmin
    mesh_offset = -(scaled_vmin + scaled_vmax) / 2.0

    default_camera_lens = 50.0
    default_camera_sensor_width = 36.0
    camera_angle_x = 2.0 * math.atan(default_camera_sensor_width / 2.0 / default_camera_lens)
    distance = (default_camera_lens / default_camera_sensor_width) * float(np.linalg.norm(bbox_size))

    # Create standalone ModernGL context (macOS CGL or Linux EGL)
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception:
        ctx = moderngl.create_standalone_context(backend="egl", require=330)

    ctx.enable(moderngl.DEPTH_TEST)

    prog = ctx.program(vertex_shader=VERT_SHADER, fragment_shader=FRAG_SHADER)

    # Upload submeshes + textures
    drawables = []
    for m in submeshes:
        vdata, tex_img = _build_submesh_arrays(m, scale, mesh_offset)
        vbo = ctx.buffer(vdata.tobytes())
        vao = ctx.vertex_array(
            prog,
            [(vbo, "3f 3f 2f 3f", "in_pos", "in_normal", "in_uv", "in_color")],
        )
        tex = None
        if tex_img is not None:
            tex = ctx.texture(tex_img.size, 3, tex_img.tobytes())
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        drawables.append((vao, vbo, tex))

    # Offscreen FBO: RGBA8 color + R32F linear depth + depth renderbuffer
    color_att = ctx.texture((resolution, resolution), 4, dtype="f1")
    depth_att = ctx.texture((resolution, resolution), 1, dtype="f4")
    depth_rb = ctx.depth_renderbuffer((resolution, resolution))
    fbo = ctx.framebuffer(color_attachments=[color_att, depth_att], depth_attachment=depth_rb)

    proj = _perspective_matrix(camera_angle_x, aspect=1.0, near=0.05, far=100.0)
    center = np.zeros(3, dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    transforms = []
    for i in range(16):
        el = math.radians(ELEV_LIST[i])
        az = math.radians(AZIM_LIST[i])
        eye = np.array(
            [
                distance * math.cos(el) * math.cos(az),
                distance * math.cos(el) * math.sin(az),
                distance * math.sin(el),
            ],
            dtype=np.float64,
        )
        c2w = _look_at_c2w(eye, center, world_up)
        w2c = np.linalg.inv(c2w)
        mvp = proj @ w2c
        normal_mat = w2c[:3, :3]

        transforms.append(c2w.tolist())

        fbo.use()
        ctx.viewport = (0, 0, resolution, resolution)
        # Clear color to transparent white, depth attachment to 65536.0 (>65500 invalid sentinel)
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        depth_att.write(np.full((resolution, resolution), 65536.0, dtype=np.float32).tobytes())

        # ModernGL expects column-major float32 matrices (transpose of row-major numpy)
        prog["u_mvp"].write(mvp.T.astype(np.float32).tobytes())
        prog["u_mv"].write(w2c.T.astype(np.float32).tobytes())
        prog["u_normal_mat"].write(normal_mat.T.astype(np.float32).tobytes())

        for vao, _vbo, tex in drawables:
            if tex is not None:
                tex.use(location=0)
                prog["u_tex"].value = 0
                prog["u_use_tex"].value = 1
            else:
                prog["u_use_tex"].value = 0
            vao.render(moderngl.TRIANGLES)

        # Read back RGBA & linear depth (flip Y because OpenGL origin is bottom-left)
        rgba = np.frombuffer(color_att.read(), dtype=np.uint8).reshape(resolution, resolution, 4)
        rgba = np.flipud(rgba)
        Image.fromarray(rgba, mode="RGBA").save(out_dir / f"render_{i:04d}.webp", quality=100)

        depth = np.frombuffer(depth_att.read(), dtype=np.float32).reshape(resolution, resolution)
        depth = np.flipud(depth).copy()
        np.save(out_dir / f"depth_{i:04d}.npy", depth)

    # Clean up GL resources
    for vao, vbo, tex in drawables:
        vao.release()
        vbo.release()
        if tex is not None:
            tex.release()
    fbo.release()
    color_att.release()
    depth_att.release()
    depth_rb.release()
    prog.release()
    ctx.release()

    meta = {
        "camera_angle_x": camera_angle_x,
        "camera_lens": default_camera_lens,
        "sensor_width": default_camera_sensor_width,
        "env_texture": "null",
        "bbox_size": bbox_size.tolist(),
        "scaling_factor": scale,
        "mesh_offset": mesh_offset.tolist(),
        "transforms": transforms,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=4))
    return meta_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render 16 views (RGBA + float32 depth) via ModernGL")
    parser.add_argument("mesh_path", help="Input .glb / .obj / .ply mesh")
    parser.add_argument("output_dir", help="Output directory for renders + meta.json")
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()
    meta_file = render_16views(args.mesh_path, args.output_dir, resolution=args.resolution)
    print(f"Rendered 16 views -> {meta_file}")
