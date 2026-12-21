"""Headless rendering with wgpu: shaded faces, B-rep edges, section caps.

One draw call for all faces and one for all edges; per-body color, visibility,
opacity and placement (a 3x4 matrix) come from a small storage buffer, so no
edit to a scene touches the vertex data, which is uploaded once per mesh.

Cut planes are in world space, after the bodies' matrices. Section caps are
drawn without building any geometry. For one plane, every fragment of the model
on its kept side adds +id (back-facing) or -id (front-facing) of its body to an
offscreen target; where the sum is non-zero the view ray meets the plane inside
a solid, and the sum says which one. A quad in the plane, clipped by the other
planes, then fills those pixels with the body's color and outlines them.

Bodies with opacity below 1 are drawn after the opaque ones: their faces go to
the depth buffer first, so only the nearest translucent surface is blended over
what is behind it, whatever the drawing order. Their edges and caps are blended
with the same opacity.
"""

import numpy as np

MAX_PLANES = 8
UNIFORM_FLOATS = 76   # the Camera struct below
BODY_FLOATS = 20      # the Body struct below

SHADER = """
struct Camera {
    view_proj: mat4x4f,
    to_camera: vec4f,     // unit vector toward the camera; w = number of cut planes
    viewport: vec4f,      // width, height, edge half-width (px), edge depth bias
    cap: vec4f,           // while capping: plane index, cut layer (< 0: any),
                          //   0 opaque bodies / 1 translucent, |plane normal . view|
    quad: array<vec4f, 4>,    // quad[0].w: 0 keep what every plane keeps, 1 what any plane keeps
    planes: array<vec4f, 8>,  // keep dot(plane.xyz, p) + plane.w >= 0
};
struct Body {
    color: vec4f,         // rgb; a = 0 hidden, 1 shown, 2 shown and a closed solid
    m0: vec4f,            // rows of the 3x4 matrix that places the body
    m1: vec4f,
    m2: vec4f,
    extra: vec4f,         // added to every plane.w, cut layer, opacity
};
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(1) @binding(0) var sums: texture_multisampled_2d<f32>;

const NOWHERE = vec4f(0.0, 0.0, 2.0, 1.0);
const EDGE_COLOR = vec3f(0.1, 0.1, 0.1);

struct FaceOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) @interpolate(flat) body: u32,
    @location(3) near: vec4f,   // CUT how far this is onto the kept side of planes 0 to 3,
    @location(4) far: vec4f,    // CUT   and of planes 4 to 7 (see `sides`)
};

fn shade(color: vec3f, d: f32) -> vec3f {
    return color * (0.25 + 0.75 * d + 0.15 * d);
}

fn placed(pos: vec3f, body: u32) -> vec3f {
    let b = bodies[body];
    return vec3f(dot(b.m0.xyz, pos) + b.m0.w, dot(b.m1.xyz, pos) + b.m1.w,
                 dot(b.m2.xyz, pos) + b.m2.w);
}

// A fragment is shaded once, at the middle of its pixel, and says which of the
// pixel's four samples it covers: those on the kept side of the cut, at the
// places where the samples of 4x multisampling lie from the middle of a pixel.
// This anti-aliases a cut, and lines it up with the caps, at a quarter of the
// cost of shading every sample.
struct Shaded {
    @location(0) color: vec4f,
    @builtin(sample_mask) mask: u32,
};

// The signed distance of a point from each cut plane, worked out at the vertices
// and interpolated, so a fragment only has to look at signs. A plane that is
// not in use reads as far on the side that changes nothing.
struct Sides {
    near: vec4f,
    far: vec4f,
};

fn sides(world: vec3f, body: u32) -> Sides {
    let count = u32(cam.to_camera.w);
    let unused = select(1e30, -1e30, cam.quad[0].w > 0.5);
    var d = array<f32, 8>(unused, unused, unused, unused, unused, unused, unused, unused);
    for (var i = 0u; i < count; i++) {
        d[i] = dot(cam.planes[i].xyz, world) + cam.planes[i].w + bodies[body].extra.x;
    }
    return Sides(vec4f(d[0], d[1], d[2], d[3]), vec4f(d[4], d[5], d[6], d[7]));
}

fn lowest(v: vec4f) -> f32 { return min(min(v.x, v.y), min(v.z, v.w)); }
fn highest(v: vec4f) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }

// The samples of a pixel that are kept. `dx` and `dy` are how the distances
// change from one pixel to the next.
fn kept(near: vec4f, far: vec4f, near_dx: vec4f, near_dy: vec4f, far_dx: vec4f, far_dy: vec4f) -> u32 {
    if (u32(cam.to_camera.w) == 0u) { return 15u; }
    let any = cam.quad[0].w > 0.5;
    var at = array<vec2f, 4>(vec2f(-0.125, -0.375), vec2f(0.375, -0.125),
                             vec2f(-0.375, 0.125), vec2f(0.125, 0.375));
    var mask = 0u;
    for (var s = 0u; s < 4u; s++) {
        let a = near + near_dx * at[s].x + near_dy * at[s].y;
        let b = far + far_dx * at[s].x + far_dy * at[s].y;
        let keep = select(min(lowest(a), lowest(b)) >= 0.0, max(highest(a), highest(b)) >= 0.0, any);
        if (keep) { mask |= 1u << s; }
    }
    return mask;
}

fn face(pos: vec3f, normal: vec3f, body: u32, shown: bool) -> FaceOut {
    let b = bodies[body];
    var out: FaceOut;
    out.world = placed(pos, body);
    out.pos = cam.view_proj * vec4f(out.world, 1.0);
    if (!shown) { out.pos = NOWHERE; }
    // Normals turn with the cofactor matrix, which is right for any matrix.
    out.normal = normal.x * cross(b.m1.xyz, b.m2.xyz) + normal.y * cross(b.m2.xyz, b.m0.xyz)
               + normal.z * cross(b.m0.xyz, b.m1.xyz);
    out.body = body;
    let d = sides(out.world, body);   // CUT
    out.near = d.near;                // CUT
    out.far = d.far;                  // CUT
    return out;
}

@vertex fn vs_face(@location(0) pos: vec3f, @location(1) normal: vec3f,
                   @location(2) body: u32) -> FaceOut {
    let b = bodies[body];
    return face(pos, normal, body, b.color.a > 0.5 && b.extra.z >= 1.0);
}

@vertex fn vs_ghost(@location(0) pos: vec3f, @location(1) normal: vec3f,
                    @location(2) body: u32) -> FaceOut {
    let b = bodies[body];
    return face(pos, normal, body, b.color.a > 0.5 && b.extra.z < 1.0);
}

@fragment fn fs_face(in: FaceOut) -> SHADED {
    let mask = kept(in.near, in.far, dpdx(in.near), dpdy(in.near), dpdx(in.far), dpdy(in.far));  // CUT
    if (mask == 0u) { discard; }  // CUT
    let d = min(abs(dot(normalize(in.normal), cam.to_camera.xyz)), 1.0);
    let color = vec4f(shade(bodies[in.body].color.rgb, d), min(bodies[in.body].extra.z, 1.0));
    return Shaded(color, mask);  // CUT
    return color;  // PLAIN
}

// ---- section caps: signed body ids, summed per sample  // CUT
@vertex fn vs_sum(@location(0) pos: vec3f, @location(1) normal: vec3f,  // CUT
                  @location(2) body: u32) -> FaceOut {  // CUT
    let b = bodies[body];  // CUT
    return face(pos, normal, body, b.color.a > 1.5 && (cam.cap.y < 0.0 || b.extra.y == cam.cap.y)  // CUT
                                   && (b.extra.z < 1.0) == (cam.cap.z > 0.5));  // CUT
}  // CUT

@fragment fn fs_sum(in: FaceOut, @builtin(front_facing) front: bool) -> Shaded {  // CUT
    // Only the plane being capped matters here: its distance, at each sample.  // CUT
    let i = u32(cam.cap.x);  // CUT
    let both = array<vec4f, 2>(in.near, in.far);  // CUT
    let d = both[i / 4u][i % 4u];  // CUT
    let dx = dpdx(d);  // CUT
    let dy = dpdy(d);  // CUT
    var at = array<vec2f, 4>(vec2f(-0.125, -0.375), vec2f(0.375, -0.125),  // CUT
                             vec2f(-0.375, 0.125), vec2f(0.125, 0.375));  // CUT
    var mask = 0u;  // CUT
    for (var s = 0u; s < 4u; s++) {  // CUT
        if (d + dx * at[s].x + dy * at[s].y >= 0.0) { mask |= 1u << s; }  // CUT
    }  // CUT
    if (mask == 0u) { discard; }  // CUT
    let id = in.body + 1u;  // as four base-16 digits, exact in 16-bit floats  // CUT
    let digits = vec4f(vec4u(id, id >> 4u, id >> 8u, id >> 12u) & vec4u(15u));  // CUT
    return Shaded(select(digits, -digits, front), mask);  // CUT
}  // CUT

struct CapOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(perspective, sample) world: vec3f,
};

@vertex fn vs_cap(@builtin(vertex_index) i: u32) -> CapOut {
    var out: CapOut;
    out.world = cam.quad[i].xyz;
    out.pos = cam.view_proj * vec4f(out.world, 1.0);
    return out;
}

fn solid_at(p: vec2i, sample: u32) -> u32 {
    let q = clamp(p, vec2i(0), vec2i(cam.viewport.xy) - 1);
    let d = vec4u(round(abs(textureLoad(sums, q, i32(sample)))));
    return d.x + 16u * d.y + 256u * d.z + 4096u * d.w;
}

fn opacity_of(id: u32) -> f32 {
    if (id == 0u || id > arrayLength(&bodies)) { return 0.0; }
    return min(bodies[id - 1u].extra.z, 1.0);
}

@fragment fn fs_cap(in: CapOut, @builtin(sample_index) sample: u32) -> @location(0) vec4f {
    // The other planes cut the cap too: it shows where they all keep (every),
    // or where they all remove, the wall of the notch (any).
    let any = cam.quad[0].w > 0.5;
    for (var i = 0u; i < u32(cam.to_camera.w); i++) {
        let plane = cam.planes[i];
        if (i != u32(cam.cap.x) && (dot(plane.xyz, in.world) + plane.w < 0.0) != any) { discard; }
    }
    let p = vec2i(in.pos.xy);
    let id = solid_at(p, sample);
    let right = solid_at(p + vec2i(1, 0), sample);
    let left = solid_at(p - vec2i(1, 0), sample);
    let below = solid_at(p + vec2i(0, 1), sample);
    let above = solid_at(p - vec2i(0, 1), sample);
    if (right != id || left != id || below != id || above != id) {
        return vec4f(EDGE_COLOR, max(max(opacity_of(id), opacity_of(right)),
                                     max(max(opacity_of(left), opacity_of(below)), opacity_of(above))));
    }
    if (id == 0u || id > arrayLength(&bodies)) { discard; }
    return vec4f(shade(bodies[id - 1u].color.rgb, min(cam.cap.w, 1.0)), opacity_of(id));
}

// ---- B-rep edges: each segment is a screen-space quad, 1.5 px wide
struct EdgeOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) body: u32,
    @location(2) near: vec4f,   // CUT
    @location(3) far: vec4f,    // CUT
};

fn edge(i: u32, a: vec3f, b: vec3f, body: u32, shown: bool) -> EdgeOut {
    let wa = placed(a, body);
    let wb = placed(b, body);
    let pa = cam.view_proj * vec4f(wa, 1.0);
    let pb = cam.view_proj * vec4f(wb, 1.0);
    let to_px = 0.5 * cam.viewport.xy;
    var along = (pb.xy - pa.xy) * to_px;
    let len = length(along);
    along = select(vec2f(0.0), along / len, len > 1e-6);
    let end = f32(i >> 1u);
    let side = f32(i & 1u) * 2.0 - 1.0;
    let offset = (vec2f(-along.y, along.x) * side + along * (end - 0.5)) * cam.viewport.z;
    let p = mix(pa, pb, end);
    var out: EdgeOut;
    out.pos = vec4f(p.xy + offset / to_px, p.z - cam.viewport.w, 1.0);
    if (!shown) { out.pos = NOWHERE; }
    out.world = mix(wa, wb, end);
    out.body = body;
    let d = sides(out.world, body);   // CUT
    out.near = d.near;                // CUT
    out.far = d.far;                  // CUT
    return out;
}

@vertex fn vs_edge(@builtin(vertex_index) i: u32, @location(0) a: vec3f,
                   @location(1) b: vec3f, @location(2) body: u32) -> EdgeOut {
    return edge(i, a, b, body, bodies[body].color.a > 0.5 && bodies[body].extra.z >= 1.0);
}

@vertex fn vs_ghost_edge(@builtin(vertex_index) i: u32, @location(0) a: vec3f,
                         @location(1) b: vec3f, @location(2) body: u32) -> EdgeOut {
    return edge(i, a, b, body, bodies[body].color.a > 0.5 && bodies[body].extra.z < 1.0);
}

@fragment fn fs_edge(in: EdgeOut) -> SHADED {
    let mask = kept(in.near, in.far, dpdx(in.near), dpdy(in.near), dpdx(in.far), dpdy(in.far));  // CUT
    if (mask == 0u) { discard; }  // CUT
    let color = vec4f(EDGE_COLOR, min(bodies[in.body].extra.z, 1.0));
    return Shaded(color, mask);  // CUT
    return color;  // PLAIN
}
"""

SAMPLES = 4  # the sample positions in the shader are those of 4


def _shader(cut):
    """The shader as it is compiled. There are two of it: lines marked CUT are
    only in the one that draws section views, lines marked PLAIN only in the
    other. A view with no cut planes then pays nothing for them: no distances
    worked out at every vertex and carried to every fragment, no coverage mask,
    and no `discard`, which stops a GPU from skipping the fragments it can tell
    are hidden."""
    drop = "// PLAIN" if cut else "// CUT"
    lines = [line for line in SHADER.split("\n") if drop not in line]
    return "\n".join(lines).replace("SHADED", "Shaded" if cut else "@location(0) vec4f")
_gpu = None


def _device():
    """The GPU device and pipelines, opened on first use."""
    global _gpu
    if _gpu is None:
        _gpu = _Gpu()
    return _gpu


class _Gpu:
    """The device, pipelines and render targets; created once per process."""

    def __init__(self):
        from . import _wgpu
        self.wgpu = wgpu = _wgpu.load()
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = device = adapter.request_device_sync()
        both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
        self.scene_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": both, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": both, "buffer": {"type": "read-only-storage"}}])
        self.sums_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "unfilterable-float", "multisampled": True}}])
        self.shaders, self.pipelines, self.targets = {}, {}, {}
        self.pipeline("face")
        self.pipeline("edge")

    def pipeline(self, name, cut=False):
        """name: face | edge | ghost_depth | ghost | ghost_edge | sum | cap.
        With cut planes the variant of the shader that knows about them is used."""
        key = (name, bool(cut) or name in ("sum", "cap"))
        if key in self.pipelines:
            return self.pipelines[key]

        def buffers(step, *formats):
            return [{"array_stride": 4 * n, "step_mode": step, "attributes": [
                {"format": f, "offset": 0, "shader_location": i}]}
                for i, (f, n) in enumerate(formats)]
        mesh = buffers("vertex", ("float32x3", 3), ("float32x3", 3), ("uint32", 1))
        segs = [{"array_stride": 24, "step_mode": "instance", "attributes": [
                    {"format": "float32x3", "offset": 0, "shader_location": 0},
                    {"format": "float32x3", "offset": 12, "shader_location": 1}]},
                {"array_stride": 4, "step_mode": "instance", "attributes": [
                    {"format": "uint32", "offset": 0, "shader_location": 2}]}]
        add = {"src_factor": "one", "dst_factor": "one", "operation": "add"}
        over = {"color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha",
                          "operation": "add"},
                "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha",
                          "operation": "add"}}
        color, blended = {"format": "rgba8unorm"}, {"format": "rgba8unorm", "blend": over}
        depth = {"format": "depth32float", "depth_write_enabled": True,
                 "depth_compare": "less"}
        # Faces are pushed back by their depth slope so that the edge quads,
        # which lie on the surface, are not half buried in it.
        sloped = dict(depth, depth_bias_slope_scale=1.0, depth_bias_clamp=0.002)
        scene = [self.scene_layout]
        vertex, fragment, topology, vertex_buffers, layouts, target, depth_stencil = {
            "face": ("face", "face", "triangle-list", mesh, scene, color, sloped),
            "edge": ("edge", "edge", "triangle-strip", segs, scene, color, depth),
            "ghost_depth": ("ghost", "face", "triangle-list", mesh, scene,
                            dict(color, write_mask=0), sloped),
            "ghost": ("ghost", "face", "triangle-list", mesh, scene, blended,
                      dict(sloped, depth_write_enabled=False, depth_compare="less-equal")),
            "ghost_edge": ("ghost_edge", "edge", "triangle-strip", segs, scene, blended,
                           dict(depth, depth_write_enabled=False)),
            "sum": ("sum", "sum", "triangle-list", mesh, scene,
                    {"format": "rgba16float", "blend": {"color": add, "alpha": add}}, None),
            "cap": ("cap", "cap", "triangle-strip", [], [self.scene_layout, self.sums_layout],
                    blended, depth),
        }[name]
        if key[1] not in self.shaders:
            self.shaders[key[1]] = self.device.create_shader_module(code=_shader(key[1]))
        shader = self.shaders[key[1]]
        self.pipelines[key] = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=layouts),
            vertex={"module": shader, "entry_point": "vs_" + vertex, "buffers": vertex_buffers},
            primitive={"topology": topology, "cull_mode": "none"},
            depth_stencil=depth_stencil,
            multisample={"count": SAMPLES},
            fragment={"module": shader, "entry_point": "fs_" + fragment, "targets": [target]})
        return self.pipelines[key]

    def target(self, name, size):
        """The render targets for one image size, made on first use:
        color | depth | resolve | sums views, the sums bind group and the
        read-back buffer with its row stride."""
        if size not in self.targets:
            use, device = self.wgpu.TextureUsage, self.device

            def texture(fmt, samples, usage):
                return device.create_texture(size=(*size, 1), format=fmt, sample_count=samples,
                                             usage=usage)
            resolve = texture("rgba8unorm", 1, use.RENDER_ATTACHMENT | use.COPY_SRC)
            stride = -(-4 * size[0] // 256) * 256  # rows in a copy are 256-byte aligned
            buffers = self.wgpu.BufferUsage
            self.targets[size] = {
                "color": texture("rgba8unorm", SAMPLES, use.RENDER_ATTACHMENT).create_view(),
                "depth": texture("depth32float", SAMPLES, use.RENDER_ATTACHMENT).create_view(),
                "resolve": resolve.create_view(), "resolve_texture": resolve, "stride": stride,
                "readback": device.create_buffer(size=stride * size[1],
                                                 usage=buffers.COPY_DST | buffers.MAP_READ)}
        targets = self.targets[size]
        if name == "sums" and "sums" not in targets:  # only section views need these
            use = self.wgpu.TextureUsage
            targets["sums"] = self.device.create_texture(
                size=(*size, 1), format="rgba16float", sample_count=SAMPLES,
                usage=use.RENDER_ATTACHMENT | use.TEXTURE_BINDING).create_view()
            targets["sums_bind"] = self.device.create_bind_group(
                layout=self.sums_layout, entries=[{"binding": 0, "resource": targets["sums"]}])
        return targets


class _MeshBuffers:
    """A mesh's GPU buffers, kept for every later render of any scene on it."""

    def __init__(self, gpu, mesh):
        use = gpu.wgpu.BufferUsage
        device = gpu.device

        def upload(array, usage):
            data = np.ascontiguousarray(array)
            if not data.size:
                data = np.zeros(4, array.dtype)
            return device.create_buffer_with_data(data=data, usage=usage)

        self.vertex = [upload(a, use.VERTEX) for a in (mesh.pos, mesh.nrm, mesh.vbody)]
        self.index = upload(mesh.tris, use.INDEX)
        self.segs = [upload(a, use.VERTEX) for a in (mesh.seg, mesh.sbody)]
        self.n_index, self.n_segs = mesh.tris.size, len(mesh.seg)
        self.uniform = device.create_buffer(size=4 * UNIFORM_FLOATS,
                                            usage=use.UNIFORM | use.COPY_DST)
        self.bodies = device.create_buffer(size=4 * BODY_FLOATS * max(len(mesh.bodies), 1),
                                           usage=use.STORAGE | use.COPY_DST)
        self.bind = device.create_bind_group(layout=gpu.scene_layout, entries=[
            {"binding": 0, "resource": {"buffer": self.uniform}},
            {"binding": 1, "resource": {"buffer": self.bodies}}])


def render(mesh, bodies, uniform, caps, size, edges, background):
    """Draw one view and return (height, width, 4) uint8 RGBA pixels.

    background  (r, g, b), or None for a transparent one
    bodies  (B, 20) float32: the Body struct of the shader, one row per body
    uniform (76,) float32: the Camera struct, without `cap` and `quad`
    caps    [(plane index, cut layer or -1, 0 opaque / 1 translucent bodies,
              |plane normal . view|, quad corners (4, 3))]: the caps to draw
    """
    gpu = _device()
    device = gpu.device
    if mesh.gpu is None:
        mesh.gpu = _MeshBuffers(gpu, mesh)
    buf = mesh.gpu
    width, height = size
    cut = uniform[19] > 0
    clear = (0.0, 0.0, 0.0, 0.0) if background is None else (*background, 1.0)
    targets = gpu.target("sums" if caps else "color", size)
    if len(bodies):
        device.queue.write_buffer(buf.bodies, 0, bodies)
        shown = bodies[bodies[:, 3] > 0.5, 18]
        ghosts = bool((shown < 1).any())
    else:
        ghosts = False

    # What to draw, in order: the opaque bodies, their caps, then the translucent
    # bodies and theirs. Each cap needs its own uniforms, so its own submit, but
    # the first cap after a scene shares that scene's submit and its render pass:
    # its tally is drawn before the scene, so the multisampled color and depth
    # are not stored and loaded again in between (which costs more than drawing).
    steps = ["opaque"] + [c for c in caps if c[2] == 0]
    if ghosts:
        steps += ["ghost"] + [c for c in caps if c[2] == 1]
    units = []  # [scene or None, cap or None]: one submit and one color pass each
    for step in steps:
        if isinstance(step, str):
            units.append([step, None])
        elif units[-1][1] is None:
            units[-1][1] = step
        else:
            units.append([None, step])
    last = len(units) - 1

    def color_attachment(n):
        return {"view": targets["color"],
                "resolve_target": targets["resolve"] if n == last else None,
                "clear_value": clear, "load_op": "load" if n else "clear",
                "store_op": "discard" if n == last else "store"}

    def depth_attachment(n):
        return {"view": targets["depth"], "depth_clear_value": 1.0,
                "depth_load_op": "load" if n else "clear",
                "depth_store_op": "discard" if n == last else "store"}

    def draw_faces(render_pass, pipeline):
        render_pass.set_pipeline(gpu.pipeline(pipeline, cut))
        render_pass.set_bind_group(0, buf.bind)
        for slot, vertex_buffer in enumerate(buf.vertex):
            render_pass.set_vertex_buffer(slot, vertex_buffer)
        render_pass.set_index_buffer(buf.index, "uint32")
        render_pass.draw_indexed(buf.n_index)

    def draw_edges(render_pass, pipeline):
        render_pass.set_pipeline(gpu.pipeline(pipeline, cut))
        render_pass.set_bind_group(0, buf.bind)
        render_pass.set_vertex_buffer(0, buf.segs[0])
        render_pass.set_vertex_buffer(1, buf.segs[1])
        render_pass.draw(4, buf.n_segs)

    for n, (scene, cap) in enumerate(units):
        if cap is not None:
            uniform[24:28] = cap[:4]
            uniform[28:44].reshape(4, 4)[:, :3] = cap[4]
        device.queue.write_buffer(buf.uniform, 0, uniform)
        encoder = device.create_command_encoder()
        if cap is not None:
            tally = encoder.begin_render_pass(color_attachments=[
                {"view": targets["sums"], "clear_value": (0, 0, 0, 0), "load_op": "clear",
                 "store_op": "store"}])
            if buf.n_index:
                draw_faces(tally, "sum")
            tally.end()
        drawing = encoder.begin_render_pass(color_attachments=[color_attachment(n)],
                                            depth_stencil_attachment=depth_attachment(n))
        if scene == "opaque":
            if buf.n_index:
                draw_faces(drawing, "face")
            if edges and buf.n_segs:
                draw_edges(drawing, "edge")
        elif scene == "ghost":
            if buf.n_index:
                draw_faces(drawing, "ghost_depth")
                draw_faces(drawing, "ghost")
            if edges and buf.n_segs:
                draw_edges(drawing, "ghost_edge")
        if cap is not None:
            drawing.set_pipeline(gpu.pipeline("cap"))
            drawing.set_bind_group(0, buf.bind)
            drawing.set_bind_group(1, targets["sums_bind"])
            drawing.draw(4)
        drawing.end()
        if n != last:
            device.queue.submit([encoder.finish()])
    encoder.copy_texture_to_buffer(
        {"texture": targets["resolve_texture"]},
        {"buffer": targets["readback"], "bytes_per_row": targets["stride"],
         "rows_per_image": height}, (width, height, 1))
    device.queue.submit([encoder.finish()])

    readback = targets["readback"]
    readback.map_sync("READ")
    rows = np.frombuffer(readback.read_mapped(copy=False), np.uint8)
    pixels = rows.reshape(height, -1)[:, :4 * width].copy().reshape(height, width, 4)
    readback.unmap()
    if background is None:  # the colors come out multiplied by alpha: divide it back out
        flat = pixels.reshape(-1, 4)
        alpha = flat[:, 3]
        part = np.flatnonzero((alpha - 1).view(np.uint8) < 254)  # 0 < alpha < 255: the soft rim
        a = alpha[part].astype(np.uint16)[:, None]
        flat[part, :3] = np.minimum((flat[part, :3].astype(np.uint16) * 255 + a // 2) // a, 255)
    return pixels
