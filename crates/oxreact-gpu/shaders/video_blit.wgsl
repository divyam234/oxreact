// SPDX-License-Identifier: MIT

struct Params {
    // x = tex_w, y = tex_h, z = exact_1to1 (1.0 => textureLoad), w = unused
    info: vec4f,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var image: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vertex(@builtin(vertex_index) vertex_id: u32) -> Vertex {
    // Fullscreen triangle covering WebGPU NDC with top-left origin UV (v=0 top, v=1 bottom).
    let positions = array(
        vec2f(-1.0, 1.0),
        vec2f(3.0, 1.0),
        vec2f(-1.0, -3.0),
    );
    let uvs = array(
        vec2f(0.0, 0.0),
        vec2f(2.0, 0.0),
        vec2f(0.0, 2.0),
    );
    return Vertex(vec4f(positions[vertex_id], 0.0, 1.0), uvs[vertex_id]);
}

@fragment
fn fragment(in: Vertex) -> @location(0) vec4f {
    if params.info.z > 0.5 {
        let dims = vec2i(textureDimensions(image));
        let coord = clamp(vec2i(in.position.xy), vec2i(0), dims - vec2i(1));
        let exact = textureLoad(image, coord, 0);
        return vec4f(exact.rgb, 1.0);
    }
    let sampled = textureSampleLevel(
        image,
        linear_sampler,
        clamp(in.uv, vec2f(0.0), vec2f(1.0)),
        0.0,
    );
    return vec4f(sampled.rgb, 1.0);
}
