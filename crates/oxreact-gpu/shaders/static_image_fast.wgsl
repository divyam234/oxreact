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
@group(0) @binding(3) var<storage, read> items: array<Instance>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(1) @binding(0) var image: texture_2d<f32>;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) texel: vec2f,
    @location(1) @interpolate(flat) texel_bounds: vec4f,
    @location(2) @interpolate(flat) mode_alpha: vec2f,
}

@vertex
fn vertex(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) index: u32) -> Vertex {
    let corners = array(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
    let bounds = items[index].bounds;
    let point = bounds.xy + corners[vertex_id] * bounds.zw;
    let tx = items[index].flags.x;
    let world = transforms[tx].forward * vec4f(point, 0.0, 1.0);
    let local_world = world.xy - viewport.origin * (world.w / viewport.scale);
    let ndc = local_world * (vec2f(2.0, -2.0) / viewport.css_size) + vec2f(-world.w, world.w);
    let shape = items[index].shape;
    let uv = (point - shape.xy) / shape.zw;
    let texels = items[index].texels;
    let sample_rect = items[index].sample_rect;
    let texel = sample_rect.xy + uv * sample_rect.zw;
    let texel_bounds = vec4f(texels.xy + 0.5, texels.xy + texels.zw - 0.5);
    let flags_w = items[index].flags.w;
    let mode = select(2u, select(1u, 3u, (flags_w & 8u) != 0u), (flags_w & 4u) != 0u);
    return Vertex(
        vec4f(ndc, 0.0, world.w),
        texel,
        texel_bounds,
        vec2f(f32(mode), items[index].colors[0].a),
    );
}

@fragment
fn draw_image_fast(in: Vertex) -> @location(0) vec4f {
    let mode = u32(in.mode_alpha.x);
    let clamped = clamp(in.texel, in.texel_bounds.xy, in.texel_bounds.zw);
    if mode == 3u {
        let exact = textureLoad(image, vec2i(floor(clamped)), 0);
        return vec4f(exact.rgb, 1.0) * in.mode_alpha.y;
    }
    let sample = select(clamped, floor(clamped * 16.0 + 1e-4) / 16.0, mode == 2u);
    let sampled = textureSampleLevel(image, linear_sampler, sample / vec2f(textureDimensions(image)), 0.0);
    return select(sampled, vec4f(sampled.rgb, 1.0), mode == 1u) * in.mode_alpha.y;
}
