"""Minimal GLB (binary glTF) loader and OpenGL renderer for the raccoon head
AR avatar (raccoon_head.glb), including ARKit/MediaPipe-style morph target
(blendshape) support so the mesh can react to eyeBlink*, mouthSmile*, jawOpen,
etc. driven by MediaPipe's FaceLandmarker output.
"""
import io
import json
import struct

import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GLU import gluBuild2DMipmaps
from PIL import Image

_GLB_MAGIC = 0x46546C67

_COMPONENT_DTYPES = {
    5120: '<i1',
    5121: '<u1',
    5122: '<i2',
    5123: '<u2',
    5125: '<u4',
    5126: '<f4',
}
_TYPE_NUM_COMPONENTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def build_projection_matrix(fov_deg, aspect, near, far):
    """A standard symmetric perspective projection matrix (row-major, so that
    clip = P @ camera_point for a column vector), equivalent to gluPerspective."""
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (far + near) / (near - far), (2.0 * far * near) / (near - far)],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float64)


class GLBSubMesh:
    """One drawable primitive of the raccoon head, with its base geometry,
    optional morph target deltas, and the texture image it should be drawn with."""

    def __init__(self, name, positions, normals, texcoords, indices,
                 morph_target_names, morph_position_deltas, morph_normal_deltas, image):
        self.name = name
        self.base_positions = positions
        self.base_normals = normals
        self.texcoords = texcoords
        self.indices = indices
        self.morph_target_names = morph_target_names
        self.morph_position_deltas = morph_position_deltas
        self.morph_normal_deltas = morph_normal_deltas
        self.image = image

        self.positions = positions
        self.normals = normals

    def apply_blendshapes(self, weights_by_name):
        """Recompute this mesh's animated vertex positions/normals as a weighted
        sum of its morph targets, keyed by ARKit/MediaPipe blendshape name."""
        if not self.morph_target_names:
            return

        weights = np.fromiter(
            (weights_by_name.get(name, 0.0) for name in self.morph_target_names),
            dtype=np.float32, count=len(self.morph_target_names))

        if not np.any(weights):
            self.positions = self.base_positions
            self.normals = self.base_normals
            return

        self.positions = self.base_positions + np.einsum(
            't,tvc->vc', weights, self.morph_position_deltas)
        normals = self.base_normals + np.einsum(
            't,tvc->vc', weights, self.morph_normal_deltas)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        self.normals = normals / norms


def _load_glb_meshes(path):
    with open(path, 'rb') as f:
        data = f.read()

    magic, _version, _length = struct.unpack_from('<III', data, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(f"{path} is not a valid GLB file")

    offset = 12
    json_len, _json_type = struct.unpack_from('<II', data, offset)
    offset += 8
    gltf = json.loads(data[offset:offset + json_len])
    offset += json_len

    bin_data = b''
    if offset < len(data):
        bin_len, _bin_type = struct.unpack_from('<II', data, offset)
        offset += 8
        bin_data = data[offset:offset + bin_len]

    accessors = gltf['accessors']
    buffer_views = gltf['bufferViews']

    def read_accessor(index):
        accessor = accessors[index]
        buffer_view = buffer_views[accessor['bufferView']]
        start = buffer_view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
        count = accessor['count']
        num_components = _TYPE_NUM_COMPONENTS[accessor['type']]
        dtype = _COMPONENT_DTYPES[accessor['componentType']]
        flat = np.frombuffer(bin_data, dtype=dtype, count=count * num_components, offset=start)
        return flat.reshape((count, num_components))

    image_cache = {}

    def decode_image(image_index):
        if image_index not in image_cache:
            image_def = gltf['images'][image_index]
            buffer_view = buffer_views[image_def['bufferView']]
            start = buffer_view.get('byteOffset', 0)
            chunk = bin_data[start:start + buffer_view['byteLength']]
            image_cache[image_index] = Image.open(io.BytesIO(chunk)).convert('RGB')
        return image_cache[image_index]

    materials = gltf.get('materials', [])
    textures = gltf.get('textures', [])

    def material_base_color_image(material_index):
        if material_index is None:
            return None
        base_color_texture = materials[material_index].get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if base_color_texture is None:
            return None
        texture = textures[base_color_texture['index']]
        return decode_image(texture['source'])

    meshes = []
    for mesh_def in gltf['meshes']:
        primitive = mesh_def['primitives'][0]
        attributes = primitive['attributes']

        positions = read_accessor(attributes['POSITION']).astype(np.float32)
        normals = (read_accessor(attributes['NORMAL']).astype(np.float32)
                   if 'NORMAL' in attributes else np.zeros_like(positions))
        texcoords = (read_accessor(attributes['TEXCOORD_0']).astype(np.float32)
                     if 'TEXCOORD_0' in attributes else None)
        indices = read_accessor(primitive['indices']).reshape(-1).astype(np.uint32)

        morph_target_names = []
        morph_position_deltas = None
        morph_normal_deltas = None
        targets = primitive.get('targets')
        if targets:
            morph_target_names = mesh_def.get('extras', {}).get(
                'targetNames', [f'target_{i}' for i in range(len(targets))])
            position_deltas = [
                read_accessor(t['POSITION']).astype(np.float32) if 'POSITION' in t
                else np.zeros_like(positions)
                for t in targets]
            normal_deltas = [
                read_accessor(t['NORMAL']).astype(np.float32) if 'NORMAL' in t
                else np.zeros_like(normals)
                for t in targets]
            morph_position_deltas = np.stack(position_deltas, axis=0)
            morph_normal_deltas = np.stack(normal_deltas, axis=0)

        image = material_base_color_image(primitive.get('material'))

        meshes.append(GLBSubMesh(
            mesh_def.get('name', ''), positions, normals, texcoords, indices,
            morph_target_names, morph_position_deltas, morph_normal_deltas, image))

    return meshes


class RaccoonModel:
    """The raccoon_head.glb asset: its static sub-meshes (ears, hair, tufts)
    plus the head mesh, whose shape reacts to blendshape weights each frame."""

    def __init__(self, path):
        self.meshes = _load_glb_meshes(path)
        self.head_width_reference = self._compute_head_width_reference()

    def _compute_head_width_reference(self):
        """Left/right local-space points spanning the head mesh's own width,
        used to size the model against the real face's measured width each
        frame instead of trusting an assumed real-world unit scale."""
        head_mesh = next((m for m in self.meshes if m.morph_target_names), self.meshes[0])
        bbox_min = head_mesh.base_positions.min(axis=0)
        bbox_max = head_mesh.base_positions.max(axis=0)
        mid_y = (bbox_min[1] + bbox_max[1]) / 2.0
        mid_z = (bbox_min[2] + bbox_max[2]) / 2.0
        left = (bbox_min[0], mid_y, mid_z)
        right = (bbox_max[0], mid_y, mid_z)
        return left, right

    def apply_blendshapes(self, weights_by_name):
        for mesh in self.meshes:
            mesh.apply_blendshapes(weights_by_name)


class RaccoonRenderer:
    """Owns the pygame/OpenGL window used to draw the webcam frame as a
    background, then the raccoon head on top of it, posed with MediaPipe's
    per-frame facial transformation matrix."""

    # MediaPipe's face-geometry pipeline (which produces the facial
    # transformation matrix) assumes a virtual pinhole camera with this
    # vertical field of view, looking down -Z with the tracked face already
    # placed in this camera's space - so we mirror it here to keep the 3D
    # avatar aligned with the video frame beneath it.
    VERTICAL_FOV_DEG = 63.0
    NEAR = 1.0
    FAR = 10000.0

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.model_scale = 1.0
        self.projection_matrix = build_projection_matrix(
            self.VERTICAL_FOV_DEG, width / float(height), self.NEAR, self.FAR)

        pygame.init()
        pygame.display.set_caption('Raccoon Head AR')
        pygame.display.set_mode((width, height), pygame.DOUBLEBUF | pygame.OPENGL)

        glClearColor(0.0, 0.0, 0.0, 1.0)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_NORMALIZE)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.55, 0.55, 0.55, 1.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.9, 0.9, 0.9, 1.0))
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        self._textures = {}

    def _texture_for(self, mesh):
        # Keyed by the decoded image object (several sub-meshes share one texture)
        # so identical textures are only ever uploaded to the GPU once.
        key = id(mesh.image)
        if key not in self._textures:
            if mesh.image is None:
                self._textures[key] = None
            else:
                # No vertical flip here: empirically, this asset's V texture
                # coordinates already match OpenGL's upload order directly -
                # flipping instead samples the wrong disjoint UV island.
                image = mesh.image
                tex_id = glGenTextures(1)
                glBindTexture(GL_TEXTURE_2D, tex_id)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGB, image.width, image.height,
                                   GL_RGB, GL_UNSIGNED_BYTE, image.tobytes())
                self._textures[key] = tex_id
        return self._textures[key]

    def draw_background(self, rgb_frame):
        """Blit the webcam frame as a flat background, ignoring depth/lighting."""
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        h, w = rgb_frame.shape[:2]
        flipped = np.ascontiguousarray(np.flipud(rgb_frame))
        glWindowPos2i(0, 0)
        glDrawPixels(w, h, GL_RGB, GL_UNSIGNED_BYTE, flipped)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glClear(GL_DEPTH_BUFFER_BIT)

    def project_to_ndc(self, model_matrix_row_major, local_xyz):
        """Project a local-space point through the given model matrix and this
        renderer's projection matrix. Returns None if it lands behind the camera."""
        local_h = np.array([local_xyz[0], local_xyz[1], local_xyz[2], 1.0])
        camera_point = np.asarray(model_matrix_row_major, dtype=np.float64) @ local_h
        clip = self.projection_matrix @ camera_point
        if clip[3] <= 1e-9:
            return None
        return clip[:3] / clip[3]

    def _ndc_to_pixels(self, ndc):
        px = (ndc[0] * 0.5 + 0.5) * self.width
        py = (1.0 - (ndc[1] * 0.5 + 0.5)) * self.height
        return px, py

    def estimate_scale(self, model_matrix_row_major, reference_points, target_pixel_width):
        """Given two local-space points spanning the raccoon head's own width,
        work out the scale factor that would make them project to
        `target_pixel_width` pixels apart under the current (unscaled) model
        matrix - i.e. size the head to match a real, measured face width
        instead of trusting the model matrix's implicit real-world scale.
        Returns None if either point isn't currently in front of the camera."""
        left_ndc = self.project_to_ndc(model_matrix_row_major, reference_points[0])
        right_ndc = self.project_to_ndc(model_matrix_row_major, reference_points[1])
        if left_ndc is None or right_ndc is None:
            return None
        left_px = self._ndc_to_pixels(left_ndc)
        right_px = self._ndc_to_pixels(right_ndc)
        projected_width = np.hypot(right_px[0] - left_px[0], right_px[1] - left_px[1])
        if projected_width < 1e-6:
            return None
        return target_pixel_width / projected_width

    def render(self, meshes, model_matrix_row_major, extra_scale=1.0):
        """Draw the raccoon head meshes posed by `model_matrix_row_major`, the
        4x4 head-pose matrix MediaPipe reports (canonical-face-model -> camera
        space), scaled by `extra_scale` (typically from estimate_scale) times
        this renderer's manual calibration multiplier, about its own origin."""
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glMultMatrixf(self.projection_matrix.astype(np.float32).flatten(order='F'))

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glLightfv(GL_LIGHT0, GL_POSITION, (0.3, 1.0, 1.0, 0.0))

        matrix = np.array(model_matrix_row_major, dtype=np.float64, copy=True)
        matrix[:3, :3] *= (extra_scale * self.model_scale)
        gl_matrix = matrix.astype(np.float32).flatten(order='F')
        glMultMatrixf(gl_matrix)

        for mesh in meshes:
            texture_id = self._texture_for(mesh)
            if texture_id is not None:
                glEnable(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, texture_id)
            else:
                glDisable(GL_TEXTURE_2D)

            glEnableClientState(GL_VERTEX_ARRAY)
            glEnableClientState(GL_NORMAL_ARRAY)
            glVertexPointer(3, GL_FLOAT, 0, mesh.positions)
            glNormalPointer(GL_FLOAT, 0, mesh.normals)
            if mesh.texcoords is not None:
                glEnableClientState(GL_TEXTURE_COORD_ARRAY)
                glTexCoordPointer(2, GL_FLOAT, 0, mesh.texcoords)

            glDrawElements(GL_TRIANGLES, len(mesh.indices), GL_UNSIGNED_INT, mesh.indices)

            glDisableClientState(GL_VERTEX_ARRAY)
            glDisableClientState(GL_NORMAL_ARRAY)
            if mesh.texcoords is not None:
                glDisableClientState(GL_TEXTURE_COORD_ARRAY)

    def flip(self):
        pygame.display.flip()

    def quit(self):
        pygame.quit()
