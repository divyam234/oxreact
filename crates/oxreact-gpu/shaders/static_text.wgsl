// SPDX-License-Identifier: MIT

struct Instance {
    bounds: vec4f,
    shape: vec4f,
    radii: array<vec4f, 2>,
    inner: vec4f,
    inner_radii: array<vec4f, 2>,
    colors: array<vec4f, 4>,
    params: vec4f,
    extra: vec4f,
    texels: vec4f,
    sample_rect: vec4f,
    tile: vec4f,
    period: vec4f,
    flags: vec4u,
    clip_stop: vec4u,
}

struct Clip {
    inverse: array<vec4f, 3>,
    shape: vec4f,
    radii: array<vec4f, 2>,
    texels: vec4f,
    flags: vec4u,
}

struct RasterViewport {
    css_size: vec2f,
    scale: f32,
    origin: vec2f,
}

struct PaintTransform {
    forward: mat4x4f,
    inverse: array<vec4f, 3>,
}

@group(0) @binding(0) var<uniform> viewport: RasterViewport;
@group(0) @binding(1) var<storage, read> transforms: array<PaintTransform>;
@group(0) @binding(2) var<storage, read> clips: array<Clip>;
@group(0) @binding(3) var<storage, read> items: array<Instance>;
@group(0) @binding(4) var path_atlas: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(1) @binding(0) var image: texture_2d<f32>;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) index: u32,
}

@vertex
fn vertex(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) index: u32) -> Vertex {
    let corners = array(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
    let bounds = items[index].bounds;
    let tx = items[index].flags.x;
    var world: vec4f;
    if (items[index].flags.w & 1u) == 0u {
        let origin_world = (transforms[tx].forward * vec4f(bounds.xy, 0.0, 1.0)).xy;
        let origin_dev = floor(origin_world * viewport.scale + 0.5);
        let pos_dev = origin_dev + corners[vertex_id] * items[index].texels.zw;
        world = vec4f(pos_dev / viewport.scale, 0.0, 1.0);
    } else {
        let point = bounds.xy + corners[vertex_id] * bounds.zw;
        world = transforms[tx].forward * vec4f(point, 0.0, 1.0);
    }
    let local_world = world.xy - viewport.origin * (world.w / viewport.scale);
    let ndc = local_world * (vec2f(2.0, -2.0) / viewport.css_size) + vec2f(-world.w, world.w);
    return Vertex(vec4f(ndc, 0.0, world.w), index);
}

fn corner_distance(offset: vec2f, radius: vec2f) -> f32 {
    let normalized = (radius - offset) / radius;
    let slope = length(normalized / radius);
    return (dot(normalized, normalized) - 1.0) / max(2.0 * slope, 1e-6);
}

fn rounded_distance(point: vec2f, rect: vec4f, r0: vec4f, r1: vec4f) -> f32 {
    let a = point - rect.xy;
    let b = rect.zw - a;
    let distances = min(a, b);
    let edge = -min(distances.x, distances.y);
    if all(r0.xy > vec2f(0.0)) && all(a < r0.xy) {
        return corner_distance(a, r0.xy);
    }
    let tr = vec2f(b.x, a.y);
    if all(r0.zw > vec2f(0.0)) && all(tr < r0.zw) {
        return corner_distance(tr, r0.zw);
    }
    if all(r1.xy > vec2f(0.0)) && all(b < r1.xy) {
        return corner_distance(b, r1.xy);
    }
    let bl = vec2f(a.x, b.y);
    if all(r1.zw > vec2f(0.0)) && all(bl < r1.zw) {
        return corner_distance(bl, r1.zw);
    }
    return edge;
}

fn aa(distance: f32, pixel: f32) -> f32 {
    return clamp(0.5 - distance / max(pixel, 1e-5), 0.0, 1.0);
}

fn local_pixel(inv0: vec4f, inv1: vec4f, inv2: vec4f, at: vec2f, w: f32) -> f32 {
    let dx = (vec2f(inv0.x, inv1.x) - at * inv2.x) / w;
    let dy = (vec2f(inv0.y, inv1.y) - at * inv2.y) / w;
    return max(length(dx), length(dy)) / viewport.scale;
}

fn clip_amount(mut_id: u32, stop: u32, root: vec3f) -> f32 {
    var amount = 1.0;
    var id = mut_id;
    loop {
        if id == stop { break; }
        let cflags = clips[id].flags;
        if cflags.y == 3u { return 0.0; }
        let inv2 = clips[id].inverse[2];
        let w = dot(inv2.xyz, root);
        if w <= 0.0 { return 0.0; }
        let inv0 = clips[id].inverse[0];
        let inv1 = clips[id].inverse[1];
        let local = vec2f(dot(inv0.xyz, root), dot(inv1.xyz, root)) / w;
        let shape = clips[id].shape;
        if cflags.y == 2u {
            let uv = (local - shape.xy) / shape.zw;
            if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) { return 0.0; }
            let texels = clips[id].texels;
            let texel = texels.xy + clamp(uv * texels.zw, vec2f(0.5), texels.zw - 0.5);
            if cflags.z != 0u {
                amount *= textureLoad(path_atlas, vec2i(floor(texel)), 0).a;
            } else {
                amount *= textureSampleLevel(path_atlas, linear_sampler, texel / vec2f(textureDimensions(path_atlas)), 0.0).a;
            }
        } else if cflags.y == 1u {
            let edges = max(shape.xy - local, local - (shape.xy + shape.zw));
            let distance = max(
                select(-1e10, edges.x, cflags.z != 0u),
                select(-1e10, edges.y, cflags.w != 0u)
            );
            amount *= aa(distance, local_pixel(inv0, inv1, inv2, local, w));
        } else {
            let r0 = clips[id].radii[0];
            let r1 = clips[id].radii[1];
            amount *= aa(rounded_distance(local, shape, r0, r1), local_pixel(inv0, inv1, inv2, local, w));
        }
        if amount <= 0.0 { return 0.0; }
        id = cflags.x;
    }
    return amount;
}

fn premul(color: vec4f) -> vec4f {
    return vec4f(color.rgb * color.a, color.a);
}

fn texel_center(rect: vec4f, point: vec2f) -> vec2f {
    return clamp(point, rect.xy + 0.5, rect.xy + rect.zw - 0.5);
}

@fragment
fn draw_text(in: Vertex) -> @location(0) vec4f {
    let idx = in.index;
    let flags = items[idx].flags;
    let root = vec3f((in.position.xy + viewport.origin) / viewport.scale, 1.0);
    let stop = items[idx].clip_stop.x;
    var clip = 1.0;
    if flags.y != stop {
        clip = clip_amount(flags.y, stop, root);
        if clip <= 0.0 { return vec4f(0.0); }
    }
    let inv2 = transforms[flags.x].inverse[2];
    let w = dot(inv2.xyz, root);
    if w <= 0.0 { return vec4f(0.0); }
    let inv0 = transforms[flags.x].inverse[0];
    let inv1 = transforms[flags.x].inverse[1];
    let local = vec2f(dot(inv0.xyz, root), dot(inv1.xyz, root)) / w;
    let shape = items[idx].shape;
    let uv = (local - shape.xy) / shape.zw;
    let texels = items[idx].texels;
    let sample_rect = items[idx].sample_rect;
    let texel = texel_center(texels, sample_rect.xy + uv * sample_rect.zw);
    var cov_r: f32;
    if (flags.w & 1u) == 0u {
        cov_r = textureLoad(image, vec2i(floor(texel)), 0).r;
    } else {
        cov_r = textureSampleLevel(image, linear_sampler, texel / vec2f(textureDimensions(image)), 0.0).r;
    }
    let color = items[idx].colors[0];
    let coverage = text_coverage(cov_r, color.rgb);
    return premul(color) * (coverage * clip);
}
