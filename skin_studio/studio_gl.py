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
    vec3 albedo = to_linear(texture2D(u_diffuse, v_uv).rgb) * u_tone;
    if (u_flat == 1) { gl_FragColor = vec4(pow(clamp(albedo, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0); return; }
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
    gl_FragColor = vec4(pow(tonemap(color * u_rig.w), vec3(1.0 / 2.2)), 1.0);
}
"""

SLOTS = ("head.diffuse", "head.msn", "head.sk", "shell.diffuse", "shell.msn")


def to_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    rgba = np.empty((h, w, 4), np.uint8); rgba[..., :3] = rgb[..., :3]; rgba[..., 3] = 255
    return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def corners(mesh: dict) -> np.ndarray:
    """interleaved pos / normal / uv / tangent for every triangle corner (non-indexed); no tangents (the head) = zeros"""
    idx = np.asarray(mesh["T"]).reshape(-1); tan = mesh.get("TAN")
    tan = np.zeros((len(mesh["P"]), 4), np.float32) if tan is None else tan
    return np.ascontiguousarray(np.hstack([mesh["P"][idx], mesh["N"][idx], mesh["UV"][idx], tan[idx]]), np.float32)


class _Ring(QWidget):
    """transparent overlay that draws the brush circle (a child widget: no QPainter work inside the GL paint)"""

    def __init__(self, parent):
        super().__init__(parent); self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents); self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground); self.c = None; self.r = 0.0; self.hide()

    def set(self, c, r): self.c, self.r = c, r; self.setGeometry(self.parentWidget().rect()); self.show(); self.raise_(); self.update()

    def paintEvent(self, e):
        if self.c is None: return
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 200), 3.0)); p.drawEllipse(self.c, self.r, self.r); p.setPen(QPen(QColor(255, 255, 255, 235), 1.5)); p.drawEllipse(self.c, self.r, self.r); p.end()


class SkinView(QOpenGLWidget):
    unavailable = Signal(str)
    stroke = Signal(float, float, float)              # a brush hit on the head (model coordinates) while paint mode is on
    stroke_end = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat(); fmt.setDepthBufferSize(24); fmt.setSamples(4); self.setFormat(fmt)
        self.setMinimumSize(320, 320); self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.meshes: dict[str, np.ndarray] = {}                         # "head" / "shell" -> corner data
        self.visible = {"head": True, "shell": True}
        self.light = (35.0, 30.0)                                       # rotation, height (degrees)
        self.rig = [2.4, 0.5, 0.25, 1.0]                                # key, ambient, camera fill, exposure
        self.tone = (1.0, 1.0, 1.0)
        self.soft, self.gloss, self.spec = 0.35, 24.0, 0.06
        self.flat = False; self.show_normals = False
        self.background = QColor("#202329")
        self.yaw, self.pitch, self.distance = 0.0, 8.0, 60.0
        self.target = np.array([0.0, 0.0, 0.0], np.float32); self.radius = 30.0
        self._home = (0.0, 8.0, self.target.copy(), 60.0)
        self._drag = None; self.paint_mode = False; self._head_geo = None; self.brush_units = 2.0; self.setMouseTracking(True); self._ring = _Ring(self)
        self._program = None; self._buffers = {}; self._textures = {}
        self._pending_mesh = False; self._pending_tex: dict[str, object] = {}; self._sources: dict[str, object] = {}
        self._failed = ""; self._initialized = False

    # ------------------------------------------------------------------ public API
    def set_meshes(self, head: dict | None, shell: dict | None, frame: bool = True):
        self.meshes = {}
        if head is not None: self.meshes["head"] = corners(head); self._head_geo = (np.asarray(head["P"], float), np.asarray(head["T"]).astype(np.int64))
        if shell is not None: self.meshes["shell"] = corners(shell)
        self._pending_mesh = True
        if frame and head is not None:
            P = head["P"]; lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2
            self.radius = float(np.linalg.norm(hi - lo)) / 2 * 0.9
            self._home = (0.0, 8.0, np.array([c[0], c[1], c[2] - 2.0], np.float32), self.radius * 3.6)
            self.reset_view()
        self.update()

    def set_texture(self, slot: str, rgb: np.ndarray | None):
        self._pending_tex[slot] = rgb
        if rgb is None: self._sources.pop(slot, None)
        else: self._sources[slot] = rgb
        self.update()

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
        self.yaw, self.pitch, tgt, self.distance = self._home[0], self._home[1], self._home[2], self._home[3]
        self.target = np.array(tgt, np.float32); self.update()

    def view(self, yaw: float, pitch: float = 8.0, zoom: float = 1.0, offset=(0.0, 0.0, 0.0)):
        """camera preset: angles, zoom (1 = the whole head in frame) and a shift of the look-at point from the head centre (model units)"""
        self.yaw, self.pitch = yaw, pitch; self.distance = self._home[3] * zoom
        self.target = np.array(self._home[2], np.float32) + np.asarray(offset, np.float32); self.update()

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
            self._pending_mesh = bool(self.meshes); self._pending_tex = {**self._sources, **self._pending_tex}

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

    def _matrices(self, w=None, h=None):
        w, h = max(1, w or self.width()), max(1, h or self.height())
        proj = QMatrix4x4(); proj.perspective(30.0, w / h, max(0.5, self.radius * 0.05), self.radius * 40.0)
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        off = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        eye = self.target + off * self.distance
        view = QMatrix4x4(); view.lookAt(QVector3D(*eye), QVector3D(*self.target), QVector3D(0.0, 0.0, 1.0)); return proj, view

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
            for part in ("head", "shell"):
                if part not in self._buffers or not self.visible.get(part): continue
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
            f.glActiveTexture(0x84C0); f.glDisable(GL_DEPTH_TEST)
        except Exception: pass

    # ------------------------------------------------------------------ mouse
    def pick_head(self, pos):
        """3D point on the head under a widget position (model coordinates) or None"""
        if self._head_geo is None: return None
        import studio_ear as EAR
        w, h = max(1, self.width()), max(1, self.height()); proj, view = self._matrices(w, h)
        inv = (proj * view).inverted(); inv = inv[0] if isinstance(inv, tuple) else inv
        nx, ny = 2.0 * pos.x() / w - 1.0, 1.0 - 2.0 * pos.y() / h
        p0 = inv.map(QVector4D(nx, ny, -1.0, 1.0)); p1 = inv.map(QVector4D(nx, ny, 1.0, 1.0))
        a = np.array([p0.x(), p0.y(), p0.z()]) / p0.w(); b = np.array([p1.x(), p1.y(), p1.z()]) / p1.w(); d = (b - a) / np.linalg.norm(b - a)
        r = EAR.ray_triangles(a, d, *self._head_geo)
        return None if r is None else a + d * r[0]

    def _paint_at(self, pos):
        hit = self.pick_head(pos)
        if hit is not None: self.stroke.emit(float(hit[0]), float(hit[1]), float(hit[2]))

    def mousePressEvent(self, e):
        btn = e.button(); L = btn == Qt.MouseButton.LeftButton
        if self.paint_mode:                                                  # left paints, right turns, middle moves
            if L: self._drag = ("paint", e.position()); self._paint_at(e.position()); return
            self._drag = ("rotate" if btn == Qt.MouseButton.RightButton else "pan", e.position()); self.setCursor(Qt.CursorShape.ClosedHandCursor); return
        pan = btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (L and e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._drag = ("pan" if pan else "rotate", e.position()); self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _update_ring(self, pos):
        """the brush circle at the cursor: its size is the brush radius (model units) seen from the camera at the hit point"""
        hit = self.pick_head(pos) if (self.paint_mode and pos is not None) else None
        if hit is None: self._ring.hide(); return
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        eye = self.target + np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)]) * self.distance
        depth = max(1.0, float(np.linalg.norm(hit - eye)))
        self._ring.set(pos, self.brush_units * self.height() / (2.0 * depth * math.tan(math.radians(15.0))))

    def leaveEvent(self, e): self._ring.hide()

    def mouseMoveEvent(self, e):
        if not self._drag:
            self._update_ring(e.position()); return
        mode, last = self._drag; pos = e.position(); dx, dy = pos.x() - last.x(), pos.y() - last.y(); self._drag = (mode, QPointF(pos))
        if mode == "paint": self._paint_at(pos); self._update_ring(pos); return
        if mode == "rotate":
            self.yaw = (self.yaw + dx * 0.45) % 360.0; self.pitch = max(-85.0, min(85.0, self.pitch + dy * 0.35))
        else:
            per_px = 2 * self.distance * math.tan(math.radians(15.0)) / max(1, self.height())
            yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
            left = np.array([math.cos(yaw), -math.sin(yaw), 0.0]); fwd = -np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
            down = np.cross(left, fwd); self.target = (self.target + left * dx * per_px - down * dy * per_px).astype(np.float32)
        self.update()

    def mouseReleaseEvent(self, e):
        was = self._drag[0] if self._drag else None; self._drag = None; self.unsetCursor()
        if was == "paint": self.stroke_end.emit()

    def mouseDoubleClickEvent(self, e): self.reset_view()
    def wheelEvent(self, e):
        self.distance = max(self.radius * 0.4, min(self.radius * 12.0, self.distance * (0.88 ** (e.angleDelta().y() / 120.0)))); self.update()
