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
    let point = bounds.xy + corners[vertex_id] * bounds.zw;
    let world = transforms[items[index].flags.x].forward * vec4f(point, 0.0, 1.0);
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
    // A radius may extend past its box midpoint. Test each corner box in order.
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

// Explicit pixel footprints keep gradients defined in a varying clip chain.
fn aa(distance: f32, pixel: f32) -> f32 {
    return clamp(0.5 - distance / max(pixel, 1e-5), 0.0, 1.0);
}

fn local_pixel(inv0: vec4f, inv1: vec4f, inv2: vec4f, at: vec2f, w: f32) -> f32 {
    let dx = (vec2f(inv0.x, inv1.x) - at * inv2.x) / w;
    let dy = (vec2f(inv0.y, inv1.y) - at * inv2.y) / w;
    return max(length(dx), length(dy)) / viewport.scale;
}

fn clip_amount(mut_id: u32, stop: u32, root: vec3f) -> f32 {
    if mut_id == stop { return 1.0; }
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
            let distance = rounded_distance(local, shape, r0, r1);
            amount *= aa(distance, local_pixel(inv0, inv1, inv2, local, w));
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

fn tile_point(tile_rect: vec4f, period_xy: vec2f, point: vec2f) -> vec2f {
    let delta = point - tile_rect.xy;
    let period = max(period_xy, vec2f(1e-5));
    let wrapped = delta - floor(delta / period) * period;
    return tile_rect.xy + select(delta, wrapped, period_xy > vec2f(0.0));
}

fn inside_tile(tile_rect: vec4f, point: vec2f) -> bool {
    let delta = point - tile_rect.xy;
    return all(delta >= vec2f(0.0)) && all(delta < tile_rect.zw);
}

// Vello writes straight alpha. Convert the taps before interpolation.
fn sample_straight(at: vec2f, rect: vec4f) -> vec4f {
    let texel = at - 0.5;
    let lo = vec2i(floor(texel));
    let hi = min(lo + 1, vec2i(rect.xy + rect.zw) - 1);
    let t = fract(texel);
    let top = mix(premul(textureLoad(image, lo, 0)), premul(textureLoad(image, vec2i(hi.x, lo.y), 0)), t.x);
    let bottom = mix(premul(textureLoad(image, vec2i(lo.x, hi.y), 0)), premul(textureLoad(image, hi, 0)), t.x);
    return mix(top, bottom, t.y);
}

fn sample_image(idx: u32, point: vec2f, pixel: f32) -> vec4f {
    let shape = items[idx].shape;
    let tiled = items[idx].period.z != 0.0;
    var uv = (point - shape.xy) / shape.zw;
    var coverage = 1.0;
    if tiled {
        let tile_rect = items[idx].tile;
        let local = tile_point(tile_rect, items[idx].period.xy, point);
        if !inside_tile(tile_rect, local) { return vec4f(0.0); }
        uv = (local - tile_rect.xy) / tile_rect.zw;
        coverage = aa(rounded_distance(point, shape, items[idx].radii[0], items[idx].radii[1]), pixel);
    }
    let texels = items[idx].texels;
    let sample_rect = items[idx].sample_rect;
    let texel = texel_center(texels, sample_rect.xy + uv * sample_rect.zw);
    let flags_w = items[idx].flags.w;
    let straight = (flags_w & 2u) != 0u;
    let opaque = (flags_w & 4u) != 0u;
    if (flags_w & 1u) == 0u || (flags_w & 8u) != 0u {
        let sample = textureLoad(image, vec2i(floor(texel)), 0);
        let mapped = select(sample, premul(sample), straight);
        return select(mapped, vec4f(sample.rgb, 1.0), opaque) * coverage;
    }
    if straight {
        return sample_straight(texel, texels) * coverage;
    }
    // Match the fractional weights of Chromium's software replaced-image
    // sampling. CSS background tiles, glyph masks, and opaque video use full coordinates.
    let replaced = items[idx].flags.z == 4u && !tiled && !opaque;
    let sample = select(texel, floor(texel * 16.0 + 1e-4) / 16.0, replaced);
    let sampled = textureSampleLevel(image, linear_sampler, sample / vec2f(textureDimensions(image)), 0.0);
    return select(sampled, vec4f(sampled.rgb, 1.0), opaque) * coverage;
}

fn sample_path(idx: u32, point: vec2f) -> vec4f {
    let shape = items[idx].shape;
    let texels = items[idx].texels;
    let uv = (point - shape.xy) / shape.zw;
    let texel = texel_center(texels, texels.xy + uv * texels.zw);
    if items[idx].flags.w != 0u {
        return premul(textureLoad(image, vec2i(floor(texel)), 0));
    }
    return sample_straight(texel, texels);
}

fn border(idx: u32, point: vec2f, pixel: f32) -> vec4f {
    let shape = items[idx].shape;
    let r0 = items[idx].radii[0];
    let r1 = items[idx].radii[1];
    let outer = aa(rounded_distance(point, shape, r0, r1), pixel);
    let inner_rect = items[idx].inner;
    var inner = 0.0;
    if all(inner_rect.zw > vec2f(0.0)) {
        inner = aa(rounded_distance(point, inner_rect, items[idx].inner_radii[0], items[idx].inner_radii[1]), pixel);
    }
    let p = point - shape.xy;
    let e0 = p.y;
    let e1 = shape.z - p.x;
    let e2 = shape.w - p.y;
    let e3 = p.x;
    let params = items[idx].params;
    let extra = items[idx].extra;

    var side = 0u;
    var best = 1e15;
    var width_raw = params.x;
    var edge_dist = e0;
    var style = u32(extra.x);
    if params.x > 0.0 && e0 / params.x < best {
        best = e0 / params.x;
        side = 0u;
        width_raw = params.x;
        edge_dist = e0;
        style = u32(extra.x);
    }
    if params.y > 0.0 && e1 / params.y < best {
        best = e1 / params.y;
        side = 1u;
        width_raw = params.y;
        edge_dist = e1;
        style = u32(extra.y);
    }
    if params.z > 0.0 && e2 / params.z < best {
        best = e2 / params.z;
        side = 2u;
        width_raw = params.z;
        edge_dist = e2;
        style = u32(extra.z);
    }
    if params.w > 0.0 && e3 / params.w < best {
        side = 3u;
        width_raw = params.w;
        edge_dist = e3;
        style = u32(extra.w);
    }

    let width = max(width_raw, 1e-5);
    let along = select(p.x, p.y, side == 1u || side == 3u);
    let side_length = select(shape.z, shape.w, side == 1u || side == 3u);
    var impact = 1.0;
    var color: vec4f;
    switch side {
        case 1u: { color = items[idx].colors[1]; }
        case 2u: { color = items[idx].colors[2]; }
        case 3u: { color = items[idx].colors[3]; }
        default: { color = items[idx].colors[0]; }
    }
    switch style {
        case 0u, 1u: { impact = 0.0; }
        case 3u, 4u: {
            let uniform_square = all(params == vec4f(width)) &&
                all(extra == vec4f(f32(style))) &&
                all(r0 == vec4f(0.0)) && all(r1 == vec4f(0.0));
            if uniform_square {
                if style == 3u {
                    // Center one dot in each corner and space the in-between dots evenly.
                    let span = max(side_length - width, 0.0);
                    let count = max(round(span / (2.0 * width)), 1.0);
                    let step = max(span / count, 1e-5);
                    let travel = along - width * 0.5;
                    let center = clamp(round(travel / step), 0.0, count) * step;
                    let distance = length(vec2f(travel - center, edge_dist - width * 0.5));
                    impact = aa(distance - width * 0.5, pixel);
                } else {
                    // Fit full dashes into the side with an equal gap between each pair.
                    let dash = width * 2.0;
                    let span = max(side_length - 2.0 * dash, 0.0);
                    let count = max(round((span - width) / (dash + width)), 0.0);
                    let gap = max((span - count * dash) / (count + 1.0), 0.0);
                    let step = dash + gap;
                    let travel = along - dash;
                    let edge = min(travel, span - travel);
                    let phase = travel - floor(travel / step) * step;
                    let distance = min(edge, max(gap - phase, phase - step));
                    impact = aa(distance, pixel);
                }
            } else {
                let dash = select(width * 3.0, width, style == 3u);
                let periods = max(round(side_length / (2.0 * dash)), 1.0);
                let period = max(side_length / periods, 1e-5);
                let travel = abs(fract(along / period + 0.5) - 0.5) * period;
                if style == 3u {
                    let distance = length(vec2f(travel, edge_dist - width * 0.5));
                    impact = aa(distance - width * 0.5, pixel);
                } else {
                    impact = aa(travel - period * 0.25, pixel);
                }
            }
        }
        case 5u: {
            if width >= 3.0 * pixel {
                impact = max(aa(edge_dist - width / 3.0, pixel), aa(2.0 * width / 3.0 - edge_dist, pixel));
            }
        }
        case 6u, 7u: {
            // The CPU shades both halves of a groove or ridge side. Chromium
            // splits it on a whole CSS pixel at every device scale, and the
            // top or left half takes the odd one. Snapped widths are within
            // half a pixel of the CSS width.
            let odd = select(0.0, 1.0, side == 0u || side == 3u);
            let split = floor((floor(width + 0.5) + odd) * 0.5);
            var inner_color: vec4f;
            switch side {
                case 1u: { inner_color = items[idx].sample_rect; }
                case 2u: { inner_color = items[idx].tile; }
                case 3u: { inner_color = items[idx].period; }
                default: { inner_color = items[idx].texels; }
            }
            color = mix(color, inner_color, aa(split - edge_dist, pixel));
        }
        default: {}
    }
    return premul(color) * (max(outer - inner, 0.0) * impact);
}

fn edge_eval(point: vec2f, p0: vec2f, p1: vec2f, winding: f32) -> vec2f {
    let edge = p1 - p0;
    let offset = point - p0;
    let away = offset - edge * clamp(dot(offset, edge) / max(dot(edge, edge), 1e-10), 0.0, 1.0);
    return vec2f(dot(away, away), winding * (offset.x * edge.y - offset.y * edge.x));
}

// The signed distance to a triangle, negative inside.
fn triangle_distance(point: vec2f, a: vec2f, b: vec2f, c: vec2f) -> f32 {
    let winding = sign((b.x - a.x) * (a.y - c.y) - (b.y - a.y) * (a.x - c.x));
    let e0 = edge_eval(point, a, b, winding);
    let e1 = edge_eval(point, b, c, winding);
    let e2 = edge_eval(point, c, a, winding);
    let nearest = min(e0.x, min(e1.x, e2.x));
    let side = min(e0.y, min(e1.y, e2.y));
    return -sqrt(nearest) * select(-1.0, 1.0, side > 0.0);
}

fn arrow(idx: u32, point: vec2f, pixel: f32) -> vec4f {
    let params = items[idx].params;
    let extra = items[idx].extra;
    let distance = triangle_distance(point, params.xy, params.zw, extra.xy);
    let button = aa(rounded_distance(point, items[idx].shape, items[idx].radii[0], items[idx].radii[1]), pixel);
    return premul(items[idx].colors[0]) * (aa(distance - extra.z, pixel) * button);
}

fn normal_cdf(x: f32) -> f32 {
    let z = clamp(x, -6.0, 6.0);
    // 0.5 + 0.5 * tanh(y), written as the logistic 1 / (1 + exp(-2y)):
    // WARP's tanh is too coarse in the tails, which spread box-shadow
    // blur far past the shadow and cut it off at the instance's quad.
    let y = 0.79788456 * z * (1.0 + 0.044715 * z * z);
    return 1.0 / (1.0 + exp(-2.0 * y));
}

fn blur_box(rect: vec4f, point: vec2f, distance: f32, sigma: f32) -> f32 {
    let lo = (rect.xy - point) / sigma;
    let hi = (rect.xy + rect.zw - point) / sigma;
    let x = max(normal_cdf(hi.x) - normal_cdf(lo.x), 0.0);
    let y = max(normal_cdf(hi.y) - normal_cdf(lo.y), 0.0);
    let edges = max(lo, -hi);
    let square = length(max(edges, vec2f(0.0))) + min(max(edges.x, edges.y), 0.0);
    // Account for the part of the rectangular kernel outside a rounded
    // corner, keeping the exact separable box response along straight edges.
    let corner = min(1.0, normal_cdf(-distance / sigma) / max(normal_cdf(-square), 1e-5));
    return x * y * corner;
}

fn shadow(idx: u32, point: vec2f, pixel: f32) -> vec4f {
    let original = aa(rounded_distance(point, items[idx].inner, items[idx].inner_radii[0], items[idx].inner_radii[1]), pixel);
    let shape = items[idx].shape;
    let distance = rounded_distance(point, shape, items[idx].radii[0], items[idx].radii[1]);
    let sigma = items[idx].params.x;
    var blurred = aa(distance, pixel);
    if sigma > 0.0 {
        blurred = blur_box(shape, point, distance, sigma);
    }
    let amount = select(blurred * (1.0 - original), (1.0 - blurred) * original, items[idx].flags.w != 0u);
    return premul(items[idx].colors[0]) * amount;
}

// The angle of `delta` clockwise from 12 o'clock, in turns. GPU atan2 is not
// reliable when an argument is a signed zero: on the axes through a conic
// gradient's center, as when the center lies on a pixel center, it returned
// the opposite angle and drew a seam. Only comparisons pick the quadrant here,
// and atan sees a ratio in [0, 1].
fn conic_turns(delta: vec2f) -> f32 {
    let x = delta.x;
    let y = -delta.y;
    let ax = abs(x);
    let ay = abs(y);
    if ax == 0.0 && ay == 0.0 { return 0.0; }
    var angle = atan(min(ax, ay) / max(ax, ay));
    if ax > ay { angle = 1.57079632679 - angle; }
    if y < 0.0 { angle = 3.14159265359 - angle; }
    if x < 0.0 { angle = 6.28318530718 - angle; }
    return angle / 6.28318530718;
}

fn gradient(idx: u32, point: vec2f, pixel: f32) -> vec4f {
    var local = point;
    if items[idx].period.z != 0.0 {
        let tile_rect = items[idx].tile;
        local = tile_point(tile_rect, items[idx].period.xy, point);
        if !inside_tile(tile_rect, local) { return vec4f(0.0); }
    }
    let params = items[idx].params;
    let delta = local - params.xy;
    let flags_w = items[idx].flags.w;
    var t: f32;
    switch flags_w & 3u {
        case 1u: { t = length(delta / max(params.zw, vec2f(1e-5))); }
        case 2u: { t = fract(conic_turns(delta) - params.z / 6.28318530718); }
        default: {
            let direction = params.zw - params.xy;
            t = dot(delta, direction) / max(dot(direction, direction), 1e-10);
        }
    }
    let extra = items[idx].extra;
    let span = extra.y;
    t = select(1.0, (t - extra.x) / max(span, 1e-10), span > 0.0);
    if (flags_w & 4u) != 0u && span > 0.0 { t = fract(t); }
    let texels = items[idx].texels;
    var along = clamp(t, 0.0, 1.0) * (texels.z - 1.0);
    // A CSS gradient's ramp holds the gradient sampled once per texel. Read
    // the first texel at or past the pixel's position instead of blending
    // two, as Chromium evaluates the gradient at each pixel center: a pixel
    // center exactly on a hard stop then takes the color after the stop
    // rather than a blend of both sides.
    if (flags_w & 8u) != 0u { along = ceil(along); }
    let texel = texels.xy + vec2f(0.5 + along, 0.5);
    let color = textureSampleLevel(image, linear_sampler, texel / vec2f(textureDimensions(image)), 0.0);
    return color * aa(rounded_distance(point, items[idx].shape, items[idx].radii[0], items[idx].radii[1]), pixel);
}

fn shade(in: Vertex) -> vec4f {
    let idx = in.index;
    let flags = items[idx].flags;
    // The same device pixel must have the same coverage in the full scene
    // and in every cropped viewport. Triangle varying interpolation can
    // round differently when the viewport changes.
    let root = vec3f((in.position.xy + viewport.origin) / viewport.scale, 1.0);
    let inv2 = transforms[flags.x].inverse[2];
    let w = dot(inv2.xyz, root);
    if w <= 0.0 { return vec4f(0.0); }
    let inv0 = transforms[flags.x].inverse[0];
    let inv1 = transforms[flags.x].inverse[1];
    let local = vec2f(dot(inv0.xyz, root), dot(inv1.xyz, root)) / w;
    let pixel = local_pixel(inv0, inv1, inv2, local, w);
    let clip = clip_amount(flags.y, items[idx].clip_stop.x, root);
    if clip <= 0.0 { return vec4f(0.0); }
    var color: vec4f;
    switch flags.z {
        case 1u: { color = border(idx, local, pixel); }
        case 2u: { color = shadow(idx, local, pixel); }
        case 3u: { color = gradient(idx, local, pixel); }
        case 4u: { color = sample_image(idx, local, pixel); }
        case 5u: {
            let rgb = items[idx].colors[0].rgb;
            let coverage = text_coverage(sample_image(idx, local, pixel).r, rgb);
            color = premul(items[idx].colors[0]) * coverage;
        }
        case 6u: { color = sample_path(idx, local); }
        case 7u: { color = arrow(idx, local, pixel); }
        default: {
            let shape = items[idx].shape;
            let dist = rounded_distance(local, shape, items[idx].radii[0], items[idx].radii[1]);
            color = premul(items[idx].colors[0]) * aa(dist, pixel);
        }
    }
    return color * clip;
}

@fragment
fn draw(in: Vertex) -> @location(0) vec4f {
    return shade(in);
}

// The overdraw overlay counts how many draws touch each pixel: every fragment
// that would paint adds 8/255 to an 8-bit count, so 31 draws fit.
@fragment
fn fs_overdraw(in: Vertex) -> @location(0) vec4f {
    return vec4f(select(0.0, 8.0 / 255.0, shade(in).a > 0.0), 0.0, 0.0, 0.0);
}
