// SPDX-License-Identifier: MIT

@group(0) @binding(0) var source: texture_2d<f32>;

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
    let sigma = params.values.x;
    if sigma <= 0.0 { return textureLoad(source, p, 0); }
    let vertical = params.options.y != 0u;
    let clamp_edges = params.options.z != 0u;
    let radius = ceil(sigma * 3.0);
    let step = max(1.0, ceil(radius / 24.0));
    let taps = i32(ceil(radius / step));
    let dim = vec2i(textureDimensions(source));
    var total = vec4f(0.0);
    var weight = 0.0;
    for (var i = -taps; i <= taps; i++) {
        let d = f32(i) * step;
        let w = exp(-0.5 * (d / sigma) * (d / sigma));
        let offset = select(vec2i(i32(d), 0), vec2i(0, i32(d)), vertical);
        let q = p + offset;
        if clamp_edges {
            total += textureLoad(source, clamp(q, vec2i(0), dim - 1), 0) * w;
        } else if all(q >= vec2i(0)) && all(q < dim) {
            total += textureLoad(source, q, 0) * w;
        }
        weight += w;
    }
    return total / weight;
}
