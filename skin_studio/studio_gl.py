"""
studio_gl - the 3D preview of the Twi'lek Skin Studio: the head wearing the head maps (diffuse + model-space normal map) and the lekku wearing the matched lekku color and the mod's lekku normal map (tangent space).

OpenGL through Qt (QOpenGLWidget, GLSL 1.20 so it also runs on old / virtual drivers). The shading follows the game loosely, in the way MuscleGen's body view does: albedo in linear light,
one key light + ambient + a soft wrap tinted warm for skin, tone-mapped. What matters here is RELATIVE: head and shell go through the same pipeline, so a color or shading step between them
shows up here the way it does in game (it is a preview, not an exact copy of the game's renderer).

Mouse: left-drag turns, right/middle-drag (or Shift+left-drag) pans, wheel zooms, double-click re-centres.
"""
from __future__ import annotations
import math
import numpy as np
from PySide6.QtCore import QPointF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMatrix4x4, QPainter, QPen, QSurfaceFormat, QVector3D, QVector4D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

GL_TRIANGLES, GL_FLOAT, GL_DEPTH_TEST, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_MULTISAMPLE = 0x0004, 0x1406, 0x0B71, 0x4000, 0x0100, 0x809D
GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_LEQUAL, GL_LESS, GL_POLYGON_OFFSET_FILL = 0x0BE2, 0x0302, 0x0303, 0x0203, 0x0201, 0x8037
PARTS = ("head", "shell", "marks")                                         # drawn in this order; 'marks' = the lekku markings layer (alpha blended, studio_markings)
STRIDE = 12 * 4                                                             # pos3 normal3 uv2 tangent4 (tangent + handedness: the lekku normal map is tangent space)

VERTEX_SHADER = """
#version 120
attribute vec3 a_pos;
attribute vec3 a_n;
attribute vec2 a_uv;
attribute vec4 a_tan;
uniform mat4 u_mvp;
uniform mat4 u_modelview;
varying vec2 v_uv;
varying vec3 v_normal;
varying vec4 v_tan;
varying vec3 v_view_pos;
void main() {
    v_normal = a_n;
    v_tan = a_tan;
    v_uv = a_uv;
    v_view_pos = (u_modelview * vec4(a_pos, 1.0)).xyz;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 120
uniform sampler2D u_normal_map;
uniform sampler2D u_diffuse;
uniform sampler2D u_subsurface;
uniform int u_use_normal_map;  // 1: model space (the head), 2: tangent space (the lekku)
uniform int u_use_subsurface;
uniform vec3 u_tone;           // face tint / skin tone multiplier (linear)
uniform mat4 u_modelview;
uniform vec3 u_light;          // towards the key light (view space)
uniform vec3 u_up;             // world up (view space)
uniform vec4 u_rig;            // key, ambient, camera fill, exposure
uniform float u_soft;
uniform float u_gloss;
uniform float u_spec;
uniform int u_flat;            // 1: unlit, colors as painted
uniform int u_show_normals;    // 1: show the shading normal as a color
uniform int u_alpha;           // 1: the diffuse alpha is the coverage (the markings layer)
varying vec2 v_uv;
varying vec3 v_normal;
varying vec4 v_tan;
varying vec3 v_view_pos;

vec3 to_linear(vec3 c) { return pow(c, vec3(2.2)); }
vec3 tonemap(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

void main() {
    vec3 n;
    if (u_use_normal_map == 1) {
        vec3 t = texture2D(u_normal_map, v_uv).rgb * 2.0 - 1.0;          // Skyrim model-space maps keep (x, y, z) in (R, B, G)
        n = normalize(vec3(t.r, t.b, t.g));
    } else if (u_use_normal_map == 2) {
        vec3 t = texture2D(u_normal_map, v_uv).rgb * 2.0 - 1.0;          // tangent space, DirectX like Skyrim: x along +u, y along +v (image rows down)
        vec3 nn = normalize(v_normal);
        vec3 tt = normalize(v_tan.xyz - nn * dot(nn, v_tan.xyz));
        vec3 bb = cross(nn, tt) * v_tan.w;
        n = normalize(tt * t.x + bb * t.y + nn * t.z);
    } else {
        n = normalize(v_normal);
    }
    vec3 nv = normalize(mat3(u_modelview) * n);
    if (u_show_normals == 1) { gl_FragColor = vec4(nv * 0.5 + 0.5, 1.0); return; }
    vec3 v = normalize(-v_view_pos);
    vec4 tex = texture2D(u_diffuse, v_uv);
    float alpha = u_alpha == 1 ? tex.a : 1.0;
    vec3 albedo = to_linear(tex.rgb) * u_tone;
    if (u_flat == 1) { gl_FragColor = vec4(pow(clamp(albedo, 0.0, 1.0), vec3(1.0 / 2.2)), alpha); return; }
    float ndl = dot(nv, u_light);
    float key = max(ndl, 0.0);
    vec3 key_color = vec3(1.0, 0.95, 0.88) * u_rig.x;
    float sky = dot(nv, u_up) * 0.5 + 0.5;
    vec3 light = mix(vec3(0.55, 0.42, 0.36), vec3(0.80, 0.84, 0.95), sky) * u_rig.y;
    light += vec3(1.0, 0.93, 0.86) * max(dot(nv, v), 0.0) * u_rig.z;
    light += key_color * key;
    float wrap = clamp((ndl + u_soft) / (1.0 + u_soft), 0.0, 1.0);
    float band = max(smoothstep(0.0, 1.0, wrap) - smoothstep(0.0, 1.0, key), 0.0);
    vec3 tint = u_use_subsurface == 1 ? to_linear(texture2D(u_subsurface, v_uv).rgb) * 12.0 : vec3(0.9, 0.35, 0.25);
    light += key_color * band * tint;
    vec3 color = albedo * light;
    vec3 h = normalize(u_light + v);
    color += key_color * (pow(max(dot(nv, h), 0.0), u_gloss) * (u_gloss + 8.0) / 25.0 * u_spec * key);
    gl_FragColor = vec4(pow(tonemap(color * u_rig.w), vec3(1.0 / 2.2)), alpha);
}
"""

SLOTS = ("head.diffuse", "head.msn", "head.sk", "shell.diffuse", "shell.msn", "marks.diffuse")   # marks.diffuse is RGBA


def to_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    if rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 4 and rgb.flags.c_contiguous:          # already RGBA: one copy, not two (4096 x 16384 markings)
        return QImage(rgb.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
    rgba = np.empty((h, w, 4), np.uint8); rgba[..., :3] = rgb[..., :3]; rgba[..., 3] = rgb[..., 3] if rgb.shape[2] == 4 else 255
    return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def corners(mesh: dict) -> np.ndarray:
    """interleaved pos / normal / uv / tangent for every triangle corner (non-indexed); no tangents (the head) = zeros"""
    idx = np.asarray(mesh["T"]).reshape(-1); tan = mesh.get("TAN")
    tan = np.zeros((len(mesh["P"]), 4), np.float32) if tan is None else tan
    return np.ascontiguousarray(np.hstack([mesh["P"][idx], mesh["N"][idx], mesh["UV"][idx], tan[idx]]), np.float32)


class _Ring(QWidget):
    """transparent overlay that draws the brush circle (a child widget: no QPainter work inside the GL paint)"""

    def __init__(self, parent):
        super().__init__(parent); self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents); self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground); self.c = None; self.r = 0.0; self.path = None; self.hide()

    def set(self, c, r): self.c, self.r = c, r; self.setGeometry(self.parentWidget().rect()); self.show(); self.raise_(); self.update()

    def set_path(self, pts):
        """the line / arc tool's preview (screen points) or None"""
        self.path = pts; self.setGeometry(self.parentWidget().rect()); self.show(); self.raise_(); self.update()

    def paintEvent(self, e):
        if self.path:
            p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for pen in (QPen(QColor(0, 0, 0, 200), 3.5), QPen(QColor(255, 220, 90, 240), 1.5, Qt.PenStyle.DashLine)):
                p.setPen(pen); p.drawPolyline(self.path)
            p.end()
        if self.c is None: return
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 200), 3.0)); p.drawEllipse(self.c, self.r, self.r); p.setPen(QPen(QColor(255, 255, 255, 235), 1.5)); p.drawEllipse(self.c, self.r, self.r)
        if self.r < 5.0:                                                     # a tiny brush (11-24): a cross-hair around the circle so the cursor stays visible
            x, y, g = self.c.x(), self.c.y(), self.r + 3.0
            for pen in (QPen(QColor(0, 0, 0, 200), 3.0), QPen(QColor(255, 255, 255, 235), 1.5)):
                p.setPen(pen)
                for a, b in (((x - g - 6, y), (x - g, y)), ((x + g, y), (x + g + 6, y)), ((x, y - g - 6), (x, y - g)), ((x, y + g), (x, y + g + 6))): p.drawLine(QPointF(*a), QPointF(*b))
        p.end()


class SkinView(QOpenGLWidget):
    unavailable = Signal(str)
    stroke = Signal(float, float, float)              # a brush hit on the head (model coordinates) while paint mode is on
    stroke_end = Signal()
    hit = Signal(object)                              # paint mode: (part, triangle, (u, v) barycentric, point) of every hit on paint_part

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat(); fmt.setDepthBufferSize(24); fmt.setSamples(4); self.setFormat(fmt)
        self.setMinimumSize(320, 320); self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.meshes: dict[str, np.ndarray] = {}                         # "head" / "shell" -> corner data
        self.visible = {"head": True, "shell": True, "marks": True}
        self.light = (35.0, 30.0)                                       # rotation, height (degrees)
        self.rig = [2.4, 0.5, 0.25, 1.0]                                # key, ambient, camera fill, exposure
        self.tone = (1.0, 1.0, 1.0)
        self.soft, self.gloss, self.spec = 0.35, 24.0, 0.06
        self.flat = False; self.show_normals = False
        self.background = QColor("#202329")
        self.yaw, self.pitch, self.distance = 0.0, 8.0, 60.0
        self.roll = 0.0                                   # degrees the picture is turned about the line of sight (markings: a lekku can lie across, 11-24)
        self.shape_tool = None                            # paint mode: 'line' / 'arc' = left drag draws a straight line / an arc (preview first, 11-24)
        self._shape = None
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)    # keys (Space, [ ], Esc, Ctrl+Z) reach the window's shortcuts, not a number box that had the focus
        self.target = np.array([0.0, 0.0, 0.0], np.float32); self.radius = 30.0
        self._home = (0.0, 8.0, self.target.copy(), 60.0)
        self._drag = None; self.reset_on_double_click = True; self.paint_mode = False; self._head_geo = None; self._geo = {}; self.paint_part = "head"; self.brush_units = 2.0; self.setMouseTracking(True); self._ring = _Ring(self); self._pre = {}
        self._program = None; self._buffers = {}; self._textures = {}
        self._pending_mesh = False; self._pending_tex: dict[str, object] = {}; self._sources: dict[str, object] = {}
        self._raw: dict[str, object] = {}; self.tex_filter = None                # tex_filter(slot, rgb) -> rgb: a look laid over the textures shown (a RaceMenu preset, studio_preset)
        self._pending_sub: list = []; self.max_texture = 16384                    # part-uploads (update_region); the GPU's largest texture side (initializeGL)
        self._failed = ""; self._initialized = False

    # ------------------------------------------------------------------ public API
    def set_meshes(self, head: dict | None, shell: dict | None, frame: bool = True):
        self.meshes = {}
        marks = self.meshes.get("marks"); self.meshes = {}; self._geo = {k: v for k, v in self._geo.items() if k == "marks"}
        if head is not None: self.meshes["head"] = corners(head); self._head_geo = (np.asarray(head["P"], float), np.asarray(head["T"]).astype(np.int64)); self._geo["head"] = self._head_geo
        else: self._head_geo = None
        if shell is not None: self.meshes["shell"] = corners(shell); self._geo["shell"] = (np.asarray(shell["P"], float), np.asarray(shell["T"]).astype(np.int64))
        if marks is not None: self.meshes["marks"] = marks
        self._pending_mesh = True
        fr = head if head is not None else shell                                   # the head frames the view (only the lekku shown: the lekku)
        if frame and fr is not None:
            P = fr["P"]; lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2
            self.radius = float(np.linalg.norm(hi - lo)) / 2 * 0.9
            self._home = (0.0, 8.0, np.array([c[0], c[1], c[2] - 2.0], np.float32), self.radius * 3.6)
            self.reset_view()
        self.update()

    def set_part(self, part: str, mesh: dict | None):
        """set or remove one part's mesh alone (the markings layer: 'marks') without touching the others"""
        if mesh is None: self.meshes.pop(part, None); self._geo.pop(part, None)
        else: self.meshes[part] = corners(mesh); self._geo[part] = (np.asarray(mesh["P"], float), np.asarray(mesh["T"]).astype(np.int64))
        self._pending_mesh = True; self.update()

    def set_texture(self, slot: str, rgb: np.ndarray | None):
        self._raw[slot] = rgb
        if rgb is not None and self.tex_filter is not None:
            try: rgb = self.tex_filter(slot, rgb)
            except Exception as exc: self.unavailable.emit("the preset could not be applied: %s" % exc)
        self._pending_tex[slot] = rgb
        if rgb is None: self._sources.pop(slot, None)
        else: self._sources[slot] = rgb
        self.update()

    def update_region(self, slot: str, rgba: np.ndarray, box=None, mips: bool = True):
        """rgba: the slot's whole RGBA image, already holding a change inside box (x0, y0, x1, y1): only that part goes to the GPU (a 4096 x 16384 markings
        texture as a whole takes ~1 s; a part 0.2 ms). box None = nothing new. mips: rebuild the smaller mip levels (~0.1 s at 4096 x 16384) - off while a
        brush stroke runs (close up the view shows level 0), on when it ends. Falls back to set_texture when the texture is not on the GPU in that size or a
        texture filter changes this slot."""
        tex = self._textures.get(slot)
        if self.tex_filter is not None and self.tex_filter(slot, rgba) is not rgba: self.set_texture(slot, rgba); return
        if tex is None or slot in self._pending_tex or (tex.width(), tex.height()) != (rgba.shape[1], rgba.shape[0]) or rgba.ndim != 3 or rgba.shape[2] != 4:
            self.set_texture(slot, rgba); return
        self._raw[slot] = rgba; self._sources[slot] = rgba
        self._pending_sub.append((slot, box, mips)); self.update()

    def set_filter(self, fn):
        """set (or None: remove) the texture filter and show every texture through it again"""
        self.tex_filter = fn
        for slot, rgb in list(self._raw.items()): self.set_texture(slot, rgb)

    def set_visible(self, part: str, on: bool): self.visible[part] = on; self.update()
    def set_light(self, rotation: float, height: float): self.light = (rotation, height); self.update()
    def set_rig(self, key=None, ambient=None, fill=None, exposure=None):
        for i, v in enumerate((key, ambient, fill, exposure)):
            if v is not None: self.rig[i] = float(v)
        self.update()
    def set_tone(self, rgb): self.tone = tuple(float(x) for x in rgb); self.update()
    def set_flat(self, on: bool): self.flat = on; self.update()
    def set_show_normals(self, on: bool): self.show_normals = on; self.update()

    def reset_view(self):
        self.yaw, self.pitch, tgt, self.distance = self._home[0], self._home[1], self._home[2], self._home[3]; self.roll = 0.0
        self.target = np.array(tgt, np.float32); self.update()

    def view(self, yaw: float, pitch: float = 8.0, zoom: float = 1.0, offset=(0.0, 0.0, 0.0)):
        """camera preset: angles, zoom (1 = the whole head in frame) and a shift of the look-at point from the head centre (model units). The roll stays"""
        self.yaw, self.pitch = yaw, pitch; self.distance = self._home[3] * zoom
        self.target = np.array(self._home[2], np.float32) + np.asarray(offset, np.float32); self.update()

    def _eye(self):
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        return self.target + np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)]) * self.distance

    def _per_px(self, point):
        """model units per screen pixel at a point (its distance from the camera)"""
        return 2.0 * max(1e-3, float(np.linalg.norm(np.asarray(point) - self._eye()))) * math.tan(math.radians(15.0)) / max(1, self.height())

    def turn(self, degrees: float):
        """turn the picture about the line of sight (positive = anticlockwise); dragging and moving follow the turned picture"""
        self.roll = (self.roll + degrees + 180.0) % 360.0 - 180.0; self.update()

    def _unroll(self, dx, dy):
        """a mouse movement on the turned picture -> the same movement on the unturned one (screen pixels, y down)"""
        if not self.roll: return dx, dy
        t = math.radians(self.roll); ex, ey = dx, -dy
        return math.cos(t) * ex + math.sin(t) * ey, -(-math.sin(t) * ex + math.cos(t) * ey)

    def light_direction(self) -> np.ndarray:
        rotation, height = self.light
        yaw, el = math.radians(self.yaw - rotation), math.radians(height)
        return np.array([math.cos(el) * math.sin(yaw), math.cos(el) * math.cos(yaw), math.sin(el)])

    def snapshot(self, w=900, h=900) -> QImage:
        """render offscreen-ish: the widget is resized, painted and read back (needs to be shown)"""
        self.resize(w, h); self.repaint(); return self.grabFramebuffer()

    # ------------------------------------------------------------------ GL
    def initializeGL(self):
        self._initialized = True
        ctx = self.context()
        if ctx is None or not ctx.isValid(): self._fail("could not create an OpenGL context"); return
        self._build_program(); ctx.aboutToBeDestroyed.connect(self.release_gl)
        try:                                                                         # the largest texture the GPU takes (the markings preview goes up to 4096 x 16384)
            import ctypes
            v = ctypes.c_int(0); ctypes.WinDLL("opengl32").glGetIntegerv(0x0D33, ctypes.byref(v))
            if v.value >= 2048: self.max_texture = int(v.value)
        except Exception: pass

    def _build_program(self) -> bool:
        if self._program is not None: return True
        if self._failed: return False
        p = QOpenGLShaderProgram(self)
        ok = (p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VERTEX_SHADER) and p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FRAGMENT_SHADER) and p.link())
        if not ok: self._fail("the 3D shaders could not be built: " + p.log().strip()[:300]); return False
        self._program = p; return True

    def _fail(self, text):
        self._failed = text; self.unavailable.emit(text)

    def release_gl(self):
        try:
            if self.context() is not None:
                self.makeCurrent()
                for b in self._buffers.values(): b[0].destroy()
                for t in self._textures.values(): t.destroy()
                self.doneCurrent()
        except RuntimeError: return
        finally:
            self._buffers, self._textures, self._program = {}, {}, None
            self._pending_mesh = bool(self.meshes); self._pending_tex = {**self._sources, **self._pending_tex}; self._pending_sub = []

    def _upload(self):
        if self._pending_mesh:
            self._pending_mesh = False
            for b in self._buffers.values(): b[0].destroy()
            self._buffers = {}
            for name, data in self.meshes.items():
                buf = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer); buf.create(); buf.bind(); buf.allocate(data.tobytes(), data.nbytes); buf.release()
                self._buffers[name] = (buf, len(data))
        for slot, rgb in list(self._pending_tex.items()):
            old = self._textures.pop(slot, None)
            if old is not None: old.destroy()
            if rgb is None: continue
            tex = QOpenGLTexture(to_qimage(rgb))
            if not tex.isCreated(): continue
            tex.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear); tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
            tex.setMaximumAnisotropy(8.0); tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge); self._textures[slot] = tex
        self._pending_tex.clear()
        regen = set()
        for slot, box, mips in self._pending_sub:                                    # update_region: only the changed part
            tex, src = self._textures.get(slot), self._sources.get(slot)
            if tex is None or src is None: continue
            if box is not None:
                x0, y0, x1, y1 = (int(v) for v in box); x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(src.shape[1], x1), min(src.shape[0], y1)
                if x1 > x0 and y1 > y0:
                    tex.bind(); tex.setData(x0, y0, 0, x1 - x0, y1 - y0, 1, QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8, np.ascontiguousarray(src[y0:y1, x0:x1]).tobytes())
            if mips: regen.add(slot)
        for slot in regen:
            tex = self._textures.get(slot)
            if tex is not None: tex.bind(); tex.generateMipMaps()
        self._pending_sub = []

    def _matrices(self, w=None, h=None):
        w, h = max(1, w or self.width()), max(1, h or self.height())
        proj = QMatrix4x4(); proj.perspective(30.0, w / h, max(0.5, self.radius * 0.05), self.radius * 40.0)
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        eye = self._eye(); up = (-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch))   # turns over the top (no pole: 11-24)
        view = QMatrix4x4(); view.lookAt(QVector3D(*eye), QVector3D(*self.target), QVector3D(*up))
        if self.roll: r = QMatrix4x4(); r.rotate(self.roll, 0.0, 0.0, 1.0); view = r * view       # about the line of sight (eye space)
        return proj, view

    def paintGL(self):
        if not self._initialized or not self._build_program(): return
        dpr = self.devicePixelRatioF(); self._draw(self.context().functions(), int(self.width() * dpr), int(self.height() * dpr))

    def render_image(self, width: int, height: int, flat=None, normals=None) -> QImage:
        """the current view rendered offscreen at any size (a framebuffer object), for picking points with room to zoom; needs the widget to have been shown once"""
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        if not self._initialized or not self._build_program(): return QImage()
        self.makeCurrent(); saved = (self.flat, self.show_normals)
        if flat is not None: self.flat = flat                                    # measuring needs the real colours whatever the view is showing (unlit / normals)
        if normals is not None: self.show_normals = normals
        try:
            fmt = QOpenGLFramebufferObjectFormat(); fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil); fmt.setSamples(4)
            fbo = QOpenGLFramebufferObject(width, height, fmt)
            if not fbo.isValid(): fmt.setSamples(0); fbo = QOpenGLFramebufferObject(width, height, fmt)
            fbo.bind(); self._draw(self.context().functions(), width, height); fbo.release(); img = fbo.toImage(); del fbo
        finally:
            self.flat, self.show_normals = saved; self.doneCurrent()
        return img

    def _draw(self, f, w, h):
        bound = []
        try:
            f.glViewport(0, 0, w, h)
            self._upload(); bg = self.background
            f.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0); f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            if not self._buffers: return
            f.glEnable(GL_DEPTH_TEST); f.glEnable(GL_MULTISAMPLE)
            proj, view = self._matrices(w, h)
            light = view.mapVector(QVector3D(*self.light_direction())).normalized(); up = view.mapVector(QVector3D(0.0, 0.0, 1.0)).normalized()
            p = self._program; p.bind()
            p.setUniformValue("u_mvp", proj * view); p.setUniformValue("u_modelview", view); p.setUniformValue("u_light", light); p.setUniformValue("u_up", up)
            p.setUniformValue("u_rig", QVector4D(*self.rig)); p.setUniformValue("u_tone", QVector3D(*(c ** 2.2 for c in self.tone)))
            p.setUniformValue1f("u_soft", float(self.soft)); p.setUniformValue1f("u_gloss", float(self.gloss)); p.setUniformValue1f("u_spec", float(self.spec))
            p.setUniformValue1i("u_flat", int(self.flat)); p.setUniformValue1i("u_show_normals", int(self.show_normals))
            for part in PARTS:
                if part not in self._buffers or not self.visible.get(part): continue
                marks = part == "marks"
                p.setUniformValue1i("u_alpha", int(marks)); p.setUniformValue("u_tone", QVector3D(*((1.0, 1.0, 1.0) if marks else (c ** 2.2 for c in self.tone))))
                if marks:                                                           # over the lekku: blended, no depth writes, pulled a little towards the camera
                    f.glEnable(GL_BLEND); f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); f.glDepthFunc(GL_LEQUAL); f.glDepthMask(False)
                    f.glEnable(GL_POLYGON_OFFSET_FILL); f.glPolygonOffset(-1.0, -2.0)
                buf, count = self._buffers[part]
                for unit, (slot, uniform) in enumerate((("msn", "u_normal_map"), ("diffuse", "u_diffuse"), ("sk", "u_subsurface"))):
                    tex = self._textures.get(part + "." + slot)
                    if tex is not None: tex.bind(unit); bound.append(unit)
                    p.setUniformValue1i(uniform, unit)
                p.setUniformValue1i("u_use_normal_map", (1 if part == "head" else 2) if (part + ".msn") in self._textures else 0)
                p.setUniformValue1i("u_use_subsurface", int(part == "head" and "head.sk" in self._textures))
                if (part + ".diffuse") not in self._textures: continue
                buf.bind()
                for name, off, size in (("a_pos", 0, 3), ("a_n", 12, 3), ("a_uv", 24, 2), ("a_tan", 32, 4)):
                    loc = p.attributeLocation(name)
                    if loc >= 0: p.enableAttributeArray(loc); p.setAttributeBuffer(loc, GL_FLOAT, off, size, STRIDE)
                f.glDrawArrays(GL_TRIANGLES, 0, count); buf.release()
                if marks: f.glDisable(GL_BLEND); f.glDepthMask(True); f.glDepthFunc(GL_LESS); f.glDisable(GL_POLYGON_OFFSET_FILL)
        except Exception as exc:
            import traceback; traceback.print_exc(); self.unavailable.emit("3D preview error (the view keeps going): %s" % exc)
        finally:
            self._reset_gl_state(f, bound)

    def _reset_gl_state(self, f, bound):
        p = self._program
        try:
            if p is not None:
                for name in ("a_pos", "a_n", "a_uv", "a_tan"):
                    loc = p.attributeLocation(name)
                    if loc >= 0: p.disableAttributeArray(loc)
                p.release()
            for unit in bound: f.glActiveTexture(0x84C0 + unit); f.glBindTexture(0x0DE1, 0)
            f.glActiveTexture(0x84C0); f.glDisable(GL_DEPTH_TEST); f.glDisable(GL_BLEND); f.glDepthMask(True); f.glDepthFunc(GL_LESS); f.glDisable(GL_POLYGON_OFFSET_FILL)
        except Exception: pass

    # ------------------------------------------------------------------ mouse
    def pick_head(self, pos):
        """3D point on the head under a widget position (model coordinates) or None"""
        r = self.pick(pos, "head"); return None if r is None else r[2]

    def pick(self, pos, part):
        """(triangle, (u, v) barycentric, 3D point) of the nearest hit on a part's mesh under a widget position, or None"""
        geo = self._geo.get(part)
        if geo is None: return None
        import studio_ear as EAR
        w, h = max(1, self.width()), max(1, self.height()); proj, view = self._matrices(w, h)
        inv = (proj * view).inverted(); inv = inv[0] if isinstance(inv, tuple) else inv
        nx, ny = 2.0 * pos.x() / w - 1.0, 1.0 - 2.0 * pos.y() / h
        p0 = inv.map(QVector4D(nx, ny, -1.0, 1.0)); p1 = inv.map(QVector4D(nx, ny, 1.0, 1.0))
        a = np.array([p0.x(), p0.y(), p0.z()]) / p0.w(); b = np.array([p1.x(), p1.y(), p1.z()]) / p1.w(); d = (b - a) / np.linalg.norm(b - a)
        pre = self._pre.get(part)
        if pre is None or pre[0] is not geo:                                 # per mesh, once: corners, edges, centres and reach of every triangle
            P, T = geo; A = P[T[:, 0]]; E1, E2 = P[T[:, 1]] - A, P[T[:, 2]] - A; Cn = A + (E1 + E2) / 3.0
            R2 = np.max([((A - Cn) ** 2).sum(1), ((A + E1 - Cn) ** 2).sum(1), ((A + E2 - Cn) ** 2).sum(1)], axis=0) * 1.0001 + 1e-12
            pre = (geo, A, E1, E2, Cn, R2); self._pre[part] = pre
        _, A, E1, E2, Cn, R2 = pre
        s = Cn - a; tc = s @ d; near = np.nonzero((s * s).sum(1) - tc * tc <= R2)[0]  # the brush follows the mouse: test only triangles the ray passes close to
        if not len(near): return None
        r = EAR.ray_edges(a, d, A[near], E1[near], E2[near])
        return None if r is None else (int(near[r[1]]), r[2], a + d * r[0])

    def _paint_at(self, pos):
        r = self.pick(pos, self.paint_part)
        if r is None: return None
        hit = r[2]; self.stroke.emit(float(hit[0]), float(hit[1]), float(hit[2])); self.hit.emit((self.paint_part, r[0], r[1], hit, (pos.x(), pos.y()), self._per_px(hit))); return r

    def _paint_path(self, p0, p1):
        """paint along the cursor's path from p0 to p1 in steps of about half the brush circle: a fast stroke keeps its shape (Qt sends one move per frame
        at best, and none while the preview redraws) instead of jumping from where it was to where it is (user 11-13)"""
        step = max(2.0, 0.5 * self._ring.r) if self._ring.isVisible() and self._ring.r > 0 else 4.0
        dx, dy = p1.x() - p0.x(), p1.y() - p0.y(); n = max(1, min(96, int(math.ceil(math.hypot(dx, dy) / step)))); r = None
        for k in range(1, n + 1): r = self._paint_at(QPointF(p0.x() + dx * k / n, p0.y() + dy * k / n))
        self._update_ring(p1, r if r is not None else False)

    # ------------------------------------------------------------------ line / arc tools
    def cancel_shape(self):
        if self._shape is not None: self._shape = None; self._ring.set_path(None)

    @staticmethod
    def _arc(p0, p2, p1, step=2.0):
        """screen points of the arc from p0 through p2 to p1 (a straight line when they are in a row)"""
        (ax, ay), (bx, by), (cx, cy) = p0, p2, p1
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-6: return SkinView._line(p0, p1, step)
        ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
        r = math.hypot(ax - ux, ay - uy)
        if r > 1e5: return SkinView._line(p0, p1, step)
        t0, t1, tb = math.atan2(ay - uy, ax - ux), math.atan2(cy - uy, cx - ux), math.atan2(by - uy, bx - ux)
        ccw = lambda a, b: (b - a) % (2 * math.pi)
        sweep = ccw(t0, t1) if ccw(t0, tb) <= ccw(t0, t1) else -((t0 - t1) % (2 * math.pi))
        n = max(2, int(math.ceil(abs(sweep) * r / step)))
        return [(ux + r * math.cos(t0 + sweep * k / n), uy + r * math.sin(t0 + sweep * k / n)) for k in range(n + 1)]

    @staticmethod
    def _line(p0, p1, step=2.0):
        n = max(1, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / step)))
        return [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n) for k in range(n + 1)]

    def _shape_points(self, s, cur=None):
        p0, p1 = s["p0"], s["p1"]
        if self.shape_tool == "arc" and s["stage"] == "bend": return self._arc(p0, cur or s.get("p2") or p1, p1)
        return self._line(p0, p1)

    def _show_shape(self, cur=None):
        s = self._shape
        if s is None: self._ring.set_path(None); return
        self._ring.set_path([QPointF(x, y) for x, y in self._shape_points(s, cur)])

    def _commit_shape(self, pts):
        """paint along the screen path (the same hits as a brush stroke), then end the stroke"""
        self._shape = None; self._ring.set_path(None)
        for x, y in pts: self._paint_at(QPointF(x, y))
        self.stroke_end.emit()

    def mousePressEvent(self, e):
        btn = e.button(); L = btn == Qt.MouseButton.LeftButton
        if self.paint_mode and self.shape_tool and L:                        # line: drag from start to end; arc: drag the chord, then move to bend it and click
            pos = (e.position().x(), e.position().y())
            if self.shape_tool == "arc" and self._shape is not None and self._shape["stage"] == "bend":
                s = self._shape; self._commit_shape(self._arc(s["p0"], pos, s["p1"])); return
            self._shape = dict(stage="drag", p0=pos, p1=pos); self._drag = ("shape", e.position()); self._show_shape(); return
        if self.paint_mode and not L: self.cancel_shape()
        if self.paint_mode:                                                  # left paints, right turns, middle moves
            if L: self._drag = ("paint", e.position()); self._paint_at(e.position()); return
            roll = btn == Qt.MouseButton.RightButton and e.modifiers() & Qt.KeyboardModifier.ControlModifier   # Ctrl + right drag: turn the picture
            self._drag = ("roll" if roll else "rotate" if btn == Qt.MouseButton.RightButton else "pan", e.position()); self.setCursor(Qt.CursorShape.ClosedHandCursor); return
        pan = btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (L and e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._drag = ("pan" if pan else "rotate", e.position()); self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _update_ring(self, pos, r=None):
        """the brush circle at the cursor: its size is the brush radius (model units) seen from the camera at the hit point. r: the pick there, if done
        already (False: it missed)"""
        if r is False: r = None
        elif r is None: r = self.pick(pos, self.paint_part) if (self.paint_mode and pos is not None) else None
        if r is None: self._ring.hide(); return
        hit = r[2]
        depth = max(1.0, float(np.linalg.norm(hit - self._eye())))
        self._ring.set(pos, self.brush_units * self.height() / (2.0 * depth * math.tan(math.radians(15.0))))

    def leaveEvent(self, e):
        if self._shape is None: self._ring.hide()

    def enterEvent(self, e):
        if self.paint_mode and self.isActiveWindow(): self.setFocus(Qt.FocusReason.MouseFocusReason)     # painting: the keys go to the tools

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and self._shape is not None: self.cancel_shape(); return
        super().keyPressEvent(e)

    def mouseMoveEvent(self, e):
        if not self._drag:
            if self._shape is not None and self._shape["stage"] == "bend": self._show_shape((e.position().x(), e.position().y()))
            self._update_ring(e.position()); return
        mode, last = self._drag; pos = e.position(); dx, dy = pos.x() - last.x(), pos.y() - last.y(); self._drag = (mode, QPointF(pos))
        if mode == "shape":
            if self._shape is not None: self._shape["p1"] = (pos.x(), pos.y()); self._show_shape()
            self._update_ring(pos); return
        if mode == "paint": self._paint_path(last, pos); return
        if mode == "roll": self.turn(-dx * 0.45); return
        if mode == "rotate":
            dx, dy = self._unroll(dx, dy)
            flip = -1.0 if math.cos(math.radians(self.pitch)) < 0 else 1.0             # upside down (over the top): left / right stay left / right
            self.yaw = (self.yaw + flip * dx * 0.45) % 360.0; self.pitch = (self.pitch + dy * 0.35 + 180.0) % 360.0 - 180.0
        else:
            per_px = 2 * self.distance * math.tan(math.radians(15.0)) / max(1, self.height())
            _, view = self._matrices(); right = np.array([view.row(0).x(), view.row(0).y(), view.row(0).z()]); up = np.array([view.row(1).x(), view.row(1).y(), view.row(1).z()])
            self.target = (self.target - right * dx * per_px + up * dy * per_px).astype(np.float32)   # the turned picture included (the view's own axes)
        self.update()

    def mouseReleaseEvent(self, e):
        was = self._drag[0] if self._drag else None; self._drag = None; self.unsetCursor()
        if was == "paint": self.stroke_end.emit()
        if was == "shape" and self._shape is not None:
            s = self._shape
            if math.hypot(s["p1"][0] - s["p0"][0], s["p1"][1] - s["p0"][1]) < 3.0: self.cancel_shape(); return      # a click: nothing drawn
            if self.shape_tool == "arc": s["stage"] = "bend"; s["p2"] = None; self._show_shape(); return
            self._commit_shape(self._line(s["p0"], s["p1"]))

    def mouseDoubleClickEvent(self, e):
        if self.reset_on_double_click: self.reset_view()
    def wheelEvent(self, e):
        self.distance = max(self.radius * 0.4, min(self.radius * 12.0, self.distance * (0.88 ** (e.angleDelta().y() / 120.0)))); self.update()
