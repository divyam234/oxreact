// SPDX-License-Identifier: MIT

@group(0) @binding(0) var source: texture_2d<f32>;

struct Params {
    options: vec4u,
    values: vec4f,
    color: vec4f,
}

@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var linear_sampler: sampler;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let vertices = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(vertices[index], 0.0, 1.0);
}

@fragment
fn draw(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let uv = position.xy / max(params.values.xy, vec2f(1.0));
    return textureSampleLevel(source, linear_sampler, uv, 0.0);
}
