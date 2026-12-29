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
    @location(2) @interpolate(flat) color: vec4f,
    @location(3) @interpolate(flat) aligned: u32,
}

@vertex
fn vertex(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) index: u32) -> Vertex {
    let corners = array(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
    let bounds = items[index].bounds;
    let tx = items[index].flags.x;
    let aligned = select(0u, 1u, (items[index].flags.w & 1u) == 0u);
    let texels = items[index].texels;
    let sample_rect = items[index].sample_rect;
    var world: vec4f;
    var texel: vec2f;
    if aligned != 0u {
        let origin_world = (transforms[tx].forward * vec4f(bounds.xy, 0.0, 1.0)).xy;
        let origin_dev = floor(origin_world * viewport.scale + 0.5);
        let pos_dev = origin_dev + corners[vertex_id] * texels.zw;
        world = vec4f(pos_dev / viewport.scale, 0.0, 1.0);
        texel = sample_rect.xy + corners[vertex_id] * sample_rect.zw;
    } else {
        let point = bounds.xy + corners[vertex_id] * bounds.zw;
        world = transforms[tx].forward * vec4f(point, 0.0, 1.0);
        let shape = items[index].shape;
        let uv = (point - shape.xy) / shape.zw;
        texel = sample_rect.xy + uv * sample_rect.zw;
    }
    let local_world = world.xy - viewport.origin * (world.w / viewport.scale);
    let ndc = local_world * (vec2f(2.0, -2.0) / viewport.css_size) + vec2f(-world.w, world.w);
    let texel_bounds = vec4f(texels.xy + 0.5, texels.xy + texels.zw - 0.5);
    return Vertex(vec4f(ndc, 0.0, world.w), texel, texel_bounds, items[index].colors[0], aligned);
}

@fragment
fn draw_text_fast(in: Vertex) -> @location(0) vec4f {
    let clamped = clamp(in.texel, in.texel_bounds.xy, in.texel_bounds.zw);
    var cov_r: f32;
    if in.aligned != 0u {
        cov_r = textureLoad(image, vec2i(floor(clamped)), 0).r;
    } else {
        cov_r = textureSampleLevel(image, linear_sampler, clamped / vec2f(textureDimensions(image)), 0.0).r;
    }
    let coverage = text_coverage(cov_r, in.color.rgb);
    return vec4f(in.color.rgb * in.color.a, in.color.a) * coverage;
}
