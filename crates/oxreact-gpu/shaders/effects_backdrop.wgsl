// SPDX-License-Identifier: MIT

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var backdrop: texture_2d<f32>;
@group(0) @binding(2) var mask: texture_2d<f32>;

struct Params {
    options: vec4u,
    values: vec4f,
    color: vec4f,
}

@group(0) @binding(3) var<uniform> params: Params;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let vertices = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(vertices[index], 0.0, 1.0);
}

@fragment
fn draw(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let p = vec2i(position.xy);
    let origin = vec2i(i32(round(params.values.y)), i32(round(params.values.z)));
    let mask_origin = vec2i(i32(round(params.color.x)), i32(round(params.color.y)));
    let dim = vec2i(textureDimensions(source));
    let mdim = vec2i(textureDimensions(mask));
    let q = clamp(p - origin, vec2i(0), max(dim - vec2i(1), vec2i(0)));
    let mq = clamp(p - mask_origin, vec2i(0), max(mdim - vec2i(1), vec2i(0)));
    let s = textureLoad(source, q, 0);
    let b = textureLoad(backdrop, q, 0);
    let amount = textureLoad(mask, mq, 0).a * clamp(params.values.x, 0.0, 1.0);
    return mix(b, s, amount);
}
