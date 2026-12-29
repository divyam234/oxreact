// SPDX-License-Identifier: MIT

@group(0) @binding(0) var source: texture_2d<f32>;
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
    let sdim = vec2i(textureDimensions(source));
    let sq = clamp(p - origin, vec2i(0), max(sdim - vec2i(1), vec2i(0)));
    var amount = clamp(params.values.x, 0.0, 1.0);
    if params.options.w != 0u {
        let mdim = vec2i(textureDimensions(mask));
        let mq = clamp(p - origin, vec2i(0), max(mdim - vec2i(1), vec2i(0)));
        amount *= textureLoad(mask, mq, 0).a;
    }
    return textureLoad(source, sq, 0) * amount;
}
