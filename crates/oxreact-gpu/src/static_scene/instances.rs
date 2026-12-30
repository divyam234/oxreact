// SPDX-License-Identifier: MIT

use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

use bytemuck::{Pod, Zeroable};
use oxreact_paint::{
    BorderStyle, ClipId, ClipShape, CommittedFrame, EffectId, GradientGeometry, ImageSource,
    InversePlane, Matrix, Primitive, PropertyRefs, RoundedRect, SamplingMode, ScrollbarArrow,
    ScrollbarMark, resolve_gradient,
};
use oxreact_types::{
    Point, Rect, Size,
    fragment::{BackgroundImage, FragmentId},
    render::ResourceKey,
};

use super::{
    background::{Tile, tile},
    color::{RAMP_WIDTH, bevel, gradient_ramp, srgb},
    depth,
    paths::Paths,
    resources::{Resources, texture},
};
use crate::{Error, SCENE_FORMAT, extent};

/// Reads the first gradient ramp texel at or past a pixel instead of blending
/// two. A CSS gradient's ramp samples the gradient per texel, so this matches
/// Chromium's per-pixel evaluation at hard stops; a ramp resource with a few
/// texels to interpolate keeps the linear blend.
const UNBLENDED_RAMP: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct Instance {
    bounds: [f32; 4],
    shape: [f32; 4],
    radii: [[f32; 4]; 2],
    inner: [f32; 4],
    inner_radii: [[f32; 4]; 2],
    colors: [[f32; 4]; 4],
    params: [f32; 4],
    extra: [f32; 4],
    texels: [f32; 4],
    sample_rect: [f32; 4],
    tile: [f32; 4],
    period: [f32; 4],
    flags: [u32; 4],
    clip_stop: [u32; 4],
}

impl Instance {
    fn new(bounds: Rect, props: PropertyRefs, kind: u32) -> Self {
        Self {
            bounds: rect(bounds),
            flags: [props.transform.0, props.clip.0, kind, 0],
            ..Self::zeroed()
        }
    }

    fn shape(&mut self, shape: RoundedRect) {
        self.shape = rect(shape.rect);
        self.radii = radii(shape);
    }

    fn tile(&mut self, tile: Tile) {
        self.tile = rect(tile.rect);
        self.period[..2].copy_from_slice(&tile.period);
        self.period[2] = 1.0;
    }

    /// `flags.w`: geometry kind in bits 0-1, repeating in bit 2, and
    /// [`UNBLENDED_RAMP`] in bit 3.
    fn gradient(
        &mut self,
        shape: RoundedRect,
        geometry: GradientGeometry,
        range: [f32; 2],
        repeating: bool,
    ) {
        self.flags[2] = 3;
        self.shape(shape);
        let (kind, params) = gradient_geometry(geometry);
        self.flags[3] = kind | ((repeating as u32) << 2);
        self.params = params;
        self.extra[..2].copy_from_slice(&range);
    }

    /// A scrollbar arrow: `params` holds two corners of its triangle, and
    /// `extra` the third and the corner radius.
    fn arrow(&mut self, button: Rect, arrow: ScrollbarArrow, color: [f32; 4]) {
        self.flags[2] = 7;
        self.shape(RoundedRect::new(button, Default::default()));
        let [a, b, c] = arrow.corners;
        self.params = [a.x, a.y, b.x, b.y];
        self.extra = [c.x, c.y, arrow.radius, 0.0];
        self.colors[0] = color;
    }

    /// The colours of the inner halves of groove and ridge sides. Borders
    /// sample no image, so they use the sampling fields.
    fn inner_half_colors(&mut self, [top, right, bottom, left]: [[f32; 4]; 4]) {
        self.texels = top;
        self.sample_rect = right;
        self.tile = bottom;
        self.period = left;
    }

    fn inner(&mut self, shape: RoundedRect) {
        self.inner = rect(shape.rect);
        self.inner_radii = radii(shape);
    }

    pub(super) fn with_inlined_opacity(mut self, opacity: f32) -> Self {
        match self.flags[2] {
            0 | 2 | 4 => {
                self.colors[0][3] *= opacity;
            }
            1 => {
                for c in &mut self.colors {
                    c[3] *= opacity;
                }
                self.texels[3] *= opacity;
                self.sample_rect[3] *= opacity;
                self.tile[3] *= opacity;
                self.period[3] *= opacity;
            }
            _ => {}
        }
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct RasterTransform {
    forward: Matrix,
    inverse: [[f32; 4]; 3],
}

impl RasterTransform {
    pub fn new(forward: Matrix) -> Self {
        Self {
            forward,
            inverse: inverse_plane(forward).unwrap_or_default(),
        }
    }
}

fn inverse_plane(world: Matrix) -> Option<[[f32; 4]; 3]> {
    let InversePlane(inverse) = InversePlane::new(world)?;
    Some(inverse.map(|[a, b, c]| [a as f32, b as f32, c as f32, 0.0]))
}

pub(super) fn is_affine_2d(world: Matrix) -> bool {
    world[0][3] == 0.0 && world[1][3] == 0.0 && world[3][3] == 1.0 && inverse_plane(world).is_some()
}

pub(super) fn is_pure_translation_2d(world: Matrix) -> bool {
    world[0][0] == 1.0
        && world[0][1] == 0.0
        && world[0][3] == 0.0
        && world[1][0] == 0.0
        && world[1][1] == 1.0
        && world[1][3] == 0.0
        && world[3][3] == 1.0
}

fn axis_aligned_2d(world: Matrix) -> bool {
    world[0][1] == 0.0
        && world[0][2] == 0.0
        && world[0][3] == 0.0
        && world[1][0] == 0.0
        && world[1][2] == 0.0
        && world[1][3] == 0.0
        && world[3][3] == 1.0
        && world[0][0] > 0.0
        && world[1][1] > 0.0
}

fn clip_device_box(rect: Rect, world: Matrix, scale: f32, axes: [bool; 2]) -> [f64; 4] {
    let s = f64::from(scale);
    let sx = f64::from(world[0][0]);
    let sy = f64::from(world[1][1]);
    let tx = f64::from(world[3][0]);
    let ty = f64::from(world[3][1]);
    let (x0, x1) = if axes[0] {
        let a = (f64::from(rect.origin.x) * sx + tx) * s;
        let b = (f64::from(rect.max_x()) * sx + tx) * s;
        (a.min(b), a.max(b))
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    let (y0, y1) = if axes[1] {
        let a = (f64::from(rect.origin.y) * sy + ty) * s;
        let b = (f64::from(rect.max_y()) * sy + ty) * s;
        (a.min(b), a.max(b))
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    [x0, y0, x1, y1]
}

fn is_near_int(v: f64) -> bool {
    v.is_finite() && (v - v.round()).abs() <= 1e-3
}

fn snap_near_int(v: f64) -> f64 {
    if is_near_int(v) { v.round() } else { v }
}

fn encloses_box(outer: [f64; 4], inner: [f64; 4]) -> bool {
    outer[0] <= inner[0] + 1e-3
        && outer[1] <= inner[1] + 1e-3
        && outer[2] >= inner[2] - 1e-3
        && outer[3] >= inner[3] - 1e-3
}

fn intersect_box(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

fn exact_integer_scissor_axes(rect: Rect, world: Matrix, scale: f32, axes: [bool; 2]) -> bool {
    if rect.size.width < 0.0 || rect.size.height < 0.0 || !axis_aligned_2d(world) {
        return false;
    }
    let [x0, y0, x1, y1] = clip_device_box(rect, world, scale, axes);
    (!axes[0] || (is_near_int(x0) && is_near_int(x1)))
        && (!axes[1] || (is_near_int(y0) && is_near_int(y1)))
}

fn exact_integer_scissor(rect: Rect, world: Matrix, scale: f32) -> bool {
    exact_integer_scissor_axes(rect, world, scale, [true, true])
}

fn is_uniform_solid_border(inst: &Instance) -> bool {
    let Some(first) = (0..4).find(|&i| inst.params[i] > 0.0) else {
        return false;
    };
    (0..4)
        .filter(|&j| inst.params[j] > 0.0)
        .all(|j| inst.extra[j] == 2.0 && inst.colors[j] == inst.colors[first])
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct Clip {
    inverse: [[f32; 4]; 3],
    shape: [f32; 4],
    radii: [[f32; 4]; 2],
    texels: [f32; 4],
    flags: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PipelineKind {
    SolidFast,
    ImageFast,
    TextFast,
    ShadowFast,
    BorderFast,
    GradientFast,
    PathFast,
    SolidRClipFast,
    ImageRClipFast,
    TextRClipFast,
    ShadowRClipFast,
    BorderRClipFast,
    GradientRClipFast,
    Solid,
    Image,
    Text,
    Complex,
}

#[derive(Debug)]
pub(super) struct Batch {
    pub indices: Range<u32>,
    pub effect: EffectId,
    pub texture: usize,
    pub scissor: [u32; 4],
    pub bounds: [u32; 4],
    pub pipeline: PipelineKind,
}

pub(super) fn instance_pixel_bounds(
    bounds: [f32; 4],
    world: Matrix,
    scale: f32,
    clamp_to: [u32; 4],
) -> Option<[u32; 4]> {
    let rect = Rect::new(bounds[0], bounds[1], bounds[2], bounds[3]);
    let Some(projected) = oxreact_paint::project_bounds(rect, world) else {
        return Some(clamp_to);
    };
    if projected.size.width <= 0.0 || projected.size.height <= 0.0 {
        return None;
    }
    let s = f64::from(scale);
    let min_x = f64::from(clamp_to[0]);
    let min_y = f64::from(clamp_to[1]);
    let max_x = f64::from(clamp_to[0].saturating_add(clamp_to[2]));
    let max_y = f64::from(clamp_to[1].saturating_add(clamp_to[3]));
    let x0 = (f64::from(projected.origin.x) * s)
        .floor()
        .clamp(min_x, max_x) as u32;
    let y0 = (f64::from(projected.origin.y) * s)
        .floor()
        .clamp(min_y, max_y) as u32;
    let x1 = (f64::from(projected.max_x()) * s)
        .ceil()
        .clamp(min_x, max_x) as u32;
    let y1 = (f64::from(projected.max_y()) * s)
        .ceil()
        .clamp(min_y, max_y) as u32;
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
}

fn union_rect(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let x0 = a[0].min(b[0]);
    let y0 = a[1].min(b[1]);
    let x1 = (a[0] + a[2]).max(b[0] + b[2]);
    let y1 = (a[1] + a[3]).max(b[1] + b[3]);
    [x0, y0, x1 - x0, y1 - y0]
}

pub(super) fn needs_isolation(effect: &oxreact_paint::EffectNode) -> bool {
    effect.opacity < 1.0
        || !effect.filters.is_empty()
        || effect.blend != oxreact_types::fragment::BlendMode::Normal
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Masks {
    pub composite: Option<u32>,
    pub backdrop: Option<u32>,
    pub backdrop_scissor: [u32; 4],
}

#[derive(Debug)]
pub(super) struct Prepared {
    pub instances: Vec<Instance>,
    pub batches: Vec<Batch>,
    pub textures: Vec<wgpu::TextureView>,
    pub matrices: Vec<Matrix>,
    pub clips: Vec<Clip>,
    pub masks: Vec<Masks>,
    scale: f32,
    no_early_clip: Vec<bool>,
}

fn border_instance(
    mut draw: Instance,
    shape: RoundedRect,
    sides: [oxreact_paint::BorderSide; 4],
    world: Matrix,
    scale: f32,
) -> Option<Instance> {
    draw.flags[2] = 1;
    let mut outer = shape;
    draw.params = sides.map(|side| side.width.max(0.0));
    let mut inner = shape.inset(draw.params);
    if pixel_aligned(world, scale) {
        let snapped = snap_rect(outer.rect, scale);
        if snapped.size.width <= 0.0 || snapped.size.height <= 0.0 {
            return None;
        }
        // The curved corners keep analytic coverage. Snap the
        // straight outer and inner edges in the same paint space.
        outer = RoundedRect::new(snapped, outer.radii);
        inner = RoundedRect::new(snap_rect(inner.rect, scale), inner.radii);
        draw.params = [
            inner.rect.origin.y - outer.rect.origin.y,
            outer.rect.max_x() - inner.rect.max_x(),
            outer.rect.max_y() - inner.rect.max_y(),
            inner.rect.origin.x - outer.rect.origin.x,
        ];
        draw.bounds = rect(inflate(outer.rect, 1.0 / scale));
    }
    draw.shape(outer);
    draw.inner(inner);
    draw.extra = sides.map(|side| border_style(side.style) as f32);
    let colors: [_; 4] = std::array::from_fn(|index| side_colors(sides[index], index));
    draw.colors = colors.map(|[outer, _]| outer);
    draw.inner_half_colors(colors.map(|[_, inner]| inner));
    Some(draw)
}

pub(super) struct ClipPrep {
    pub clips: Vec<Clip>,
    pub scissor: Vec<[u32; 4]>,
    pub exact_scissor: Vec<bool>,
    pub single_rclip: Vec<Option<u32>>,
}

pub(super) fn prepare_clips(
    props: &oxreact_paint::PropertyTrees,
    viewport: oxreact_types::render::Viewport,
    matrices: &[Matrix],
    paths: Option<&Paths>,
) -> ClipPrep {
    let scale = viewport.scale as f32;
    let full_box = [
        0.0,
        0.0,
        f64::from(viewport.device[0]),
        f64::from(viewport.device[1]),
    ];
    let mut scissor = Vec::with_capacity(props.clips.len());
    let mut exact_scissor = Vec::with_capacity(props.clips.len());
    let mut single_rclip: Vec<Option<u32>> = Vec::with_capacity(props.clips.len());
    let mut clip_boxes: Vec<[f64; 4]> = Vec::with_capacity(props.clips.len());
    let mut clips = Vec::with_capacity(props.clips.len());
    for (index, node) in props.clips.iter().enumerate() {
        let mut clip = Clip::zeroed();
        let mut bounds = scissor.get(node.parent.0 as usize).copied().unwrap_or([
            0,
            0,
            viewport.device[0],
            viewport.device[1],
        ]);
        let parent_box = clip_boxes
            .get(node.parent.0 as usize)
            .copied()
            .unwrap_or(full_box);
        let mut cur_box = parent_box;
        let parent_exact = if index == 0 {
            true
        } else {
            exact_scissor
                .get(node.parent.0 as usize)
                .copied()
                .unwrap_or(false)
        };
        let parent_rclip = if index == 0 {
            None
        } else {
            single_rclip
                .get(node.parent.0 as usize)
                .copied()
                .flatten()
        };
        let mut is_exact = false;
        let mut rclip: Option<u32> = None;
        clip.flags[0] = node.parent.0;
        let world = matrices[node.space.0 as usize];
        if let Some(inverse) = inverse_plane(world) {
            clip.inverse = inverse;
            match &node.shape {
                Some(ClipShape::RoundedRect(shape)) => {
                    let shape_radii = radii(*shape);
                    let (snapped_rect, snapped_radii) = if shape_radii == [[0.0; 4]; 2] {
                        (snap_clip_rect(shape.rect, world, scale), [[0.0; 4]; 2])
                    } else {
                        let s = snap_shape(*shape, world, scale);
                        (s.rect, radii(s))
                    };
                    clip.shape = rect(snapped_rect);
                    clip.radii = snapped_radii;
                    let self_box = axis_aligned_2d(world)
                        .then(|| clip_device_box(snapped_rect, world, scale, [true, true]));
                    if let Some(b) = self_box {
                        cur_box = intersect_box(parent_box, b);
                    }
                    // Square overflow takes the same scissor fast path as a rect.
                    if clip.radii == [[0.0; 4]; 2] {
                        let redundant = self_box.is_some_and(|b| encloses_box(b, parent_box));
                        if redundant {
                            is_exact = parent_exact;
                            rclip = parent_rclip;
                        } else {
                            bounds = scissor_rect(bounds, snapped_rect, world, scale);
                            let exact_self = exact_integer_scissor(snapped_rect, world, scale);
                            is_exact = parent_exact && exact_self;
                            if exact_self {
                                rclip = parent_rclip;
                            }
                        }
                    } else if parent_exact && is_affine_2d(world) {
                        rclip = Some(index as u32);
                    }
                }
                Some(ClipShape::Rect(shape)) => {
                    let shape = snap_clip_rect(*shape, world, scale);
                    clip.shape = rect(shape);
                    let self_box = axis_aligned_2d(world)
                        .then(|| clip_device_box(shape, world, scale, [true, true]));
                    if let Some(b) = self_box {
                        cur_box = intersect_box(parent_box, b);
                    }
                    let redundant = self_box.is_some_and(|b| encloses_box(b, parent_box));
                    if redundant {
                        is_exact = parent_exact;
                        rclip = parent_rclip;
                    } else {
                        bounds = scissor_rect(bounds, shape, world, scale);
                        let exact_self = exact_integer_scissor(shape, world, scale);
                        is_exact = parent_exact && exact_self;
                        if exact_self {
                            rclip = parent_rclip;
                        }
                    }
                }
                Some(ClipShape::AxisAligned { rect: shape, axes }) => {
                    let snapped = snap_clip_rect(*shape, world, scale);
                    clip.shape = rect(snapped);
                    clip.flags[1..].copy_from_slice(&[1, axes[0] as u32, axes[1] as u32]);
                    if axis_aligned_2d(world) {
                        let b = clip_device_box(snapped, world, scale, *axes);
                        cur_box = intersect_box(parent_box, b);
                        if encloses_box(b, parent_box) {
                            is_exact = parent_exact;
                            rclip = parent_rclip;
                        } else {
                            bounds = scissor_rect_axes(bounds, snapped, world, scale, *axes);
                            let exact_self =
                                exact_integer_scissor_axes(snapped, world, scale, *axes);
                            is_exact = parent_exact && exact_self;
                            if exact_self {
                                rclip = parent_rclip;
                            }
                        }
                    }
                }
                Some(ClipShape::Path(..)) => {
                    if let Some(sprite) = paths.and_then(|p| p.clips[index]) {
                        clip.shape = rect(sprite.bounds);
                        clip.texels = sprite.texels.map(|p| p as f32);
                        clip.flags[1] = 2;
                        clip.flags[2] = sprite.aligned as u32;
                    } else {
                        clip.flags[1] = 3;
                    }
                }
                None => {
                    is_exact = parent_exact;
                    rclip = parent_rclip;
                }
            }
        } else {
            clip.flags[1] = 3;
        }
        scissor.push(bounds);
        exact_scissor.push(is_exact);
        single_rclip.push(rclip);
        clip_boxes.push(cur_box);
        clips.push(clip);
    }
    ClipPrep {
        clips,
        scissor,
        exact_scissor,
        single_rclip,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn item_inlined_opacity_eligible(
    item: &oxreact_paint::DisplayItem,
    props: &oxreact_paint::PropertyTrees,
    effect: &oxreact_paint::EffectNode,
    matrices: &[Matrix],
    exact_scissor: &[bool],
    single_rclip: &[Option<u32>],
    isolated_clip: &[ClipId],
    allow_video: bool,
) -> bool {
    if clip_stop(&props.clips, item.properties.clip, effect.clip) != effect.clip {
        return false;
    }
    match &item.primitive {
        Primitive::RoundedRect { .. } | Primitive::Border { .. } | Primitive::Shadow { .. } => {
            true
        }
        Primitive::Image(img) => {
            let stop_parent = clip_stop(
                &props.clips,
                item.properties.clip,
                isolated_clip[effect.parent.0 as usize],
            );
            let source_ok = match img.source {
                ImageSource::Canvas { .. } => false,
                ImageSource::Video { .. } => allow_video,
                ImageSource::Decoded(_) => true,
            };
            img.sampling == SamplingMode::Linear
                && source_ok
                && img.dst.size.width > 0.0
                && img.dst.size.height > 0.0
                && is_affine_2d(matrices[item.properties.transform.0 as usize])
                && ((stop_parent == ClipId(0)
                    && (exact_scissor[item.properties.clip.0 as usize]
                        || single_rclip[item.properties.clip.0 as usize].is_some()))
                    || item.properties.clip == stop_parent)
        }
        _ => false,
    }
}

impl Prepared {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &Resources,
        frame: &CommittedFrame,
        paths_and_matrices: (&Paths, Vec<Matrix>),
        placeholder: &wgpu::TextureView,
        warned_3d: &mut HashSet<FragmentId>,
        ramp_cache: Option<&mut RampCache>,
    ) -> Result<Self, Error> {
        Self::new_filtered(
            device,
            queue,
            resources,
            frame,
            paths_and_matrices,
            placeholder,
            warned_3d,
            None,
            ramp_cache,
        )
        .map(|(prepared, _)| prepared)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_filtered(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &Resources,
        frame: &CommittedFrame,
        (paths, matrices): (&Paths, Vec<Matrix>),
        placeholder: &wgpu::TextureView,
        warned_3d: &mut HashSet<FragmentId>,
        only_effects: Option<&[EffectId]>,
        ramp_cache: Option<&mut RampCache>,
    ) -> Result<(Self, Vec<usize>), Error> {
        let viewport = frame.viewport;
        let scale = viewport.scale as f32;
        let list = &frame.frame.display_list;
        let props = &frame.frame.property_trees;
        let ClipPrep {
            clips,
            scissor,
            exact_scissor,
            single_rclip,
        } = prepare_clips(props, viewport, &matrices, Some(paths));
        let effect_invisible: Vec<bool> = (0..props.effects.len())
            .map(|i| {
                let mut cur = i;
                for _ in 0..props.effects.len() {
                    let node = &props.effects[cur];
                    if node.opacity <= 0.0 {
                        return true;
                    }
                    if cur == 0 {
                        break;
                    }
                    cur = node.parent.0 as usize;
                }
                false
            })
            .collect();
        let effect_no_early_clip: Vec<bool> = (0..props.effects.len())
            .map(|i| {
                let mut cur = i;
                for _ in 0..props.effects.len() {
                    let node = &props.effects[cur];
                    if !node.filters.is_empty()
                        || node.blend != oxreact_types::fragment::BlendMode::Normal
                    {
                        return true;
                    }
                    if cur == 0 {
                        break;
                    }
                    cur = node.parent.0 as usize;
                }
                false
            })
            .collect();
        let ramps = if only_effects.is_some() {
            Arc::new(Ramps {
                rows: HashMap::new(),
                view: placeholder.clone(),
            })
        } else {
            Ramps::cached(
                device,
                queue,
                list,
                placeholder,
                &matrices,
                &scissor,
                &effect_invisible,
                &effect_no_early_clip,
                scale,
                ramp_cache,
            )?
        };
        let mut scene = Self {
            instances: Vec::new(),
            batches: Vec::new(),
            textures: vec![placeholder.clone(), paths.view.clone(), ramps.view.clone()],
            matrices,
            clips,
            masks: Vec::new(),
            scale,
            no_early_clip: effect_no_early_clip.clone(),
        };
        let prefix = frame.frame.resource_updates;
        let full = [0, 0, viewport.device[0], viewport.device[1]];
        let isolated_clip: Vec<ClipId> = (0..props.effects.len())
            .map(|i| {
                let mut cur = EffectId(i as u32);
                while cur != EffectId(0) && !needs_isolation(&props.effects[cur.0 as usize]) {
                    cur = props.effects[cur.0 as usize].parent;
                }
                props.effects[cur.0 as usize].clip
            })
            .collect();
        let mut child_effect_count = vec![0usize; props.effects.len()];
        for (i, eff) in props.effects.iter().enumerate().skip(1) {
            let p = eff.parent.0 as usize;
            if p < child_effect_count.len() {
                child_effect_count[p] += 1;
            }
            let _ = i;
        }
        let mut effect_item_count = vec![0usize; props.effects.len()];
        let mut effect_single_item = vec![None; props.effects.len()];
        for (i, item) in list.iter().enumerate() {
            let e = item.properties.effect.0 as usize;
            effect_item_count[e] += 1;
            if effect_item_count[e] == 1 {
                effect_single_item[e] = Some(i);
            }
        }
        let inlined_opacity: Vec<Option<f32>> = (0..props.effects.len())
            .map(|i| {
                if i == 0 || effect_invisible[i] || child_effect_count[i] != 0 {
                    return None;
                }
                if effect_item_count[i] != 1 {
                    return None;
                }
                let effect = &props.effects[i];
                if effect.opacity <= 0.0
                    || effect.opacity >= 1.0
                    || !effect.filters.is_empty()
                    || !effect.backdrop.is_empty()
                    || effect.blend != oxreact_types::fragment::BlendMode::Normal
                {
                    return None;
                }
                let item_idx = effect_single_item[i]?;
                let item = &list[item_idx];
                let eligible = item_inlined_opacity_eligible(
                    item,
                    props,
                    effect,
                    &scene.matrices,
                    &exact_scissor,
                    &single_rclip,
                    &isolated_clip,
                    true,
                );
                eligible.then_some(effect.opacity)
            })
            .collect();
        let flattened_effect: Vec<EffectId> = (0..props.effects.len())
            .map(|i| {
                let mut cur = EffectId(i as u32);
                while cur != EffectId(0) {
                    let node = &props.effects[cur.0 as usize];
                    let is_noop = (!needs_isolation(node)
                        || inlined_opacity[cur.0 as usize].is_some())
                        && node.backdrop.is_empty();
                    if !is_noop {
                        break;
                    }
                    cur = node.parent;
                }
                cur
            })
            .collect();
        let order = depth::paint_order(list, props, &scene.matrices, warned_3d);
        let scrolls = &props.scrolls;
        let mut instance_effect_slots = Vec::new();
        for index in order {
            let item = &list[index];
            let props_ref = item.properties;
            let slot = if let Some(patched) = only_effects {
                let Some(pos) = patched.iter().position(|&e| e == props_ref.effect) else {
                    continue;
                };
                pos
            } else {
                0
            };
            if effect_invisible[props_ref.effect.0 as usize] {
                continue;
            }
            let (effective_effect, inline_alpha) =
                if let Some(op) = inlined_opacity[props_ref.effect.0 as usize] {
                    (
                        flattened_effect
                            [props.effects[props_ref.effect.0 as usize].parent.0 as usize],
                        op,
                    )
                } else {
                    (flattened_effect[props_ref.effect.0 as usize], 1.0)
                };
            let stop = clip_stop(
                &props.clips,
                props_ref.clip,
                isolated_clip[effective_effect.0 as usize],
            );
            let no_early_clip = effect_no_early_clip[effective_effect.0 as usize];
            let scissor = if stop == ClipId(0) || !no_early_clip {
                scissor[props_ref.clip.0 as usize]
            } else {
                full
            };
            if scissor[2] == 0 || scissor[3] == 0 {
                continue;
            }
            if !no_early_clip {
                let pad = match &item.primitive {
                    Primitive::GlyphRun(_) => Some(64.0),
                    Primitive::Path(_) => None,
                    _ => Some(1.0 / scale),
                };
                if let Some(pad) = pad
                    && instance_pixel_bounds(
                        rect(inflate(item.bounds, pad)),
                        scene.matrices[props_ref.transform.0 as usize],
                        scale,
                        scissor,
                    )
                    .is_none()
                {
                    continue;
                }
            }
            let mut draw = Instance::new(inflate(item.bounds, 1.0 / scale), props_ref, 0);
            draw.clip_stop[0] = stop.0;
            if stop == ClipId(0) && exact_scissor[props_ref.clip.0 as usize] {
                draw.clip_stop[0] = draw.flags[1];
            }
            if stop == ClipId(0)
                && draw.flags[1] != draw.clip_stop[0]
                && let Some(rid) = single_rclip[props_ref.clip.0 as usize]
            {
                draw.clip_stop[1] = rid;
            }
            let mut props = props_ref;
            props.effect = effective_effect;
            match &item.primitive {
                Primitive::RoundedRect { shape, color } => {
                    let mut shape = *shape;
                    // Snap box edges in device-aligned paint spaces. Transforms
                    // that move the box off the device grid retain their geometry.
                    if pixel_aligned(scene.matrices[props.transform.0 as usize], scale) {
                        let snapped = snap_rect(shape.rect, scale);
                        if snapped.size.width <= 0.0 || snapped.size.height <= 0.0 {
                            continue;
                        }
                        shape = RoundedRect::new(snapped, shape.radii);
                        draw.bounds = rect(inflate(snapped, 1.0 / scale));
                    }
                    draw.shape(shape);
                    draw.colors[0] = srgb(*color);
                    draw.colors[0][3] *= inline_alpha;
                    scene.push(draw, props.effect, 0, scissor);
                }
                Primitive::Scrollbar { scroll, bar } => {
                    let world = scene.matrices[props.transform.0 as usize];
                    bar.paint(
                        item.bounds,
                        &scrolls[scroll.0 as usize],
                        scrolls[scroll.0 as usize].scrollbar_interaction[bar.slot()],
                        scale,
                        |mark| {
                            let (shape, color, sides) = match mark {
                                ScrollbarMark::Box {
                                    shape,
                                    color,
                                    border,
                                } => (shape, color, border),
                                ScrollbarMark::Arrow { arrow, color } => {
                                    let button = snap_box(arrow.button, world, scale);
                                    let mut part = draw;
                                    part.bounds = rect(inflate(button, 1.0 / scale));
                                    part.arrow(button, arrow, srgb(color));
                                    scene.push(part, props.effect, 0, scissor);
                                    return;
                                }
                            };
                            if shape.rect.size.width <= 0.0 || shape.rect.size.height <= 0.0 {
                                return;
                            }
                            let shape = snap_shape(shape, world, scale);
                            let mut part = draw;
                            part.bounds = rect(inflate(shape.rect, 1.0 / scale));
                            if color.rgba[3] > 0.0 {
                                part.shape(shape);
                                part.colors[0] = srgb(color);
                                scene.push(part, props.effect, 0, scissor);
                            }
                            if sides.iter().any(|side| side.width > 0.0)
                                && let Some(border) =
                                    border_instance(part, shape, sides, world, scale)
                            {
                                scene.push(border, props.effect, 0, scissor);
                            }
                        },
                    );
                }
                Primitive::Border { shape, sides } => {
                    let world = scene.matrices[props.transform.0 as usize];
                    if let Some(mut border) = border_instance(draw, *shape, *sides, world, scale) {
                        if inline_alpha < 1.0 {
                            for c in &mut border.colors {
                                c[3] *= inline_alpha;
                            }
                            border.texels[3] *= inline_alpha;
                            border.sample_rect[3] *= inline_alpha;
                            border.tile[3] *= inline_alpha;
                            border.period[3] *= inline_alpha;
                        }
                        scene.push(border, props.effect, 0, scissor);
                    }
                }
                Primitive::Shadow { shape, shadow } => {
                    draw.flags[2] = 2;
                    draw.flags[3] = shadow.inset as u32;
                    draw.inner(*shape);
                    let mut shifted = shape.inset(
                        [if shadow.inset {
                            shadow.spread
                        } else {
                            -shadow.spread
                        }; 4],
                    );
                    shifted.rect.origin.x += shadow.offset.x;
                    shifted.rect.origin.y += shadow.offset.y;
                    draw.shape(shifted);
                    draw.colors[0] = srgb(shadow.color);
                    draw.colors[0][3] *= inline_alpha;
                    draw.params[0] = shadow.blur * 0.5;
                    scene.push(draw, props.effect, 0, scissor);
                }
                Primitive::GradientRamp {
                    shape,
                    key,
                    geometry,
                    stop_range,
                    repeating,
                } => {
                    let resource =
                        resources.get(item.document, ResourceKey::Gradient(*key), prefix)?;
                    let place = &resource.levels[0];
                    let shape =
                        snap_shape(*shape, scene.matrices[props.transform.0 as usize], scale);
                    draw.gradient(shape, *geometry, *stop_range, *repeating);
                    draw.texels = place.rect.map(|p| p as f32);
                    let texture = scene.bind_texture(&place.view);
                    scene.push(draw, props.effect, texture, scissor);
                }
                Primitive::BackgroundImage {
                    shape,
                    origin,
                    layer,
                } => match layer.image {
                    BackgroundImage::Gradient(_) => {
                        if let Some(ramp) = ramps.rows.get(&index) {
                            let orig_rect = shape.rect;
                            let shape = snap_shape(
                                *shape,
                                scene.matrices[props.transform.0 as usize],
                                scale,
                            );
                            draw.gradient(shape, ramp.geometry, ramp.range, ramp.repeating);
                            draw.flags[3] |= UNBLENDED_RAMP;
                            let t = ramp.tile;
                            let covers_shape = t.rect.origin.x <= orig_rect.origin.x + 1e-3
                                && t.rect.origin.y <= orig_rect.origin.y + 1e-3
                                && t.rect.max_x() >= orig_rect.max_x() - 1e-3
                                && t.rect.max_y() >= orig_rect.max_y() - 1e-3
                                && (t.period[0] == 0.0 || t.period[0] >= t.rect.size.width - 1e-3)
                                && (t.period[1] == 0.0 || t.period[1] >= t.rect.size.height - 1e-3);
                            if !covers_shape {
                                draw.tile(t);
                            }
                            draw.texels = [0.0, ramp.row as f32, RAMP_WIDTH as f32, 1.0];
                            scene.push(draw, props.effect, 2, scissor);
                        }
                    }
                    BackgroundImage::Image(key) => {
                        let resource =
                            resources.get(item.document, ResourceKey::Image(key), prefix)?;
                        let [_, _, w, h] = resource.levels[0].rect;
                        let intrinsic = Size {
                            width: w as f32,
                            height: h as f32,
                        };
                        if let Some(tile) = tile(layer, *origin, Some(intrinsic)) {
                            let src = Rect::new(0.0, 0.0, intrinsic.width, intrinsic.height);
                            let world = scene.matrices[props.transform.0 as usize];
                            let level =
                                mip_level(src, tile.rect, world, scale, SamplingMode::Linear);
                            let placed = &resource.levels[level.min(resource.levels.len() - 1)];
                            draw.flags[2] = 4;
                            draw.flags[3] = 1;
                            draw.shape(snap_shape(*shape, world, scale));
                            draw.tile(tile);
                            draw.texels = placed.rect.map(|p| p as f32);
                            draw.sample_rect = draw.texels;
                            draw.colors[0] = [1.0, 1.0, 1.0, 1.0];
                            let texture = scene.bind_texture(&placed.view);
                            scene.push(draw, props.effect, texture, scissor);
                        }
                    }
                },
                Primitive::Backdrop => {
                    draw.shape(RoundedRect::new(item.bounds, Default::default()));
                    scene.push(draw, props.effect, 0, scissor);
                }
                Primitive::Image(image) => {
                    let canvas;
                    let video;
                    let levels = match image.source {
                        ImageSource::Decoded(key) => resources
                            .get(item.document, ResourceKey::Image(key), prefix)?
                            .levels
                            .as_slice(),
                        ImageSource::Canvas { id, .. } => {
                            canvas = resources.canvas_placement(
                                device,
                                queue,
                                item.document,
                                id,
                                prefix,
                            );
                            canvas.as_slice()
                        }
                        ImageSource::Video { id } => {
                            video = resources.video_placement(device, queue, item.document, id);
                            video.as_slice()
                        }
                    };
                    let Some(original) = levels.first() else {
                        continue;
                    };
                    let world = scene.matrices[props.transform.0 as usize];
                    let level = mip_level(image.src, image.dst, world, scale, image.sampling);
                    let placed = &levels[level.min(levels.len() - 1)];
                    draw.flags[2] = 4;
                    draw.flags[3] = (image.sampling == SamplingMode::Linear) as u32;
                    let is_video = matches!(image.source, ImageSource::Video { .. });
                    if matches!(image.source, ImageSource::Canvas { .. }) {
                        draw.flags[3] |= 2;
                    }
                    if is_video {
                        draw.flags[3] |= 1 | 4;
                    }
                    draw.bounds = rect(item.bounds);
                    draw.shape = rect(image.dst);
                    if let ImageSource::Video { id } = image.source
                        && is_pure_translation_2d(world)
                    {
                        let s = f64::from(scale);
                        let tx = f64::from(world[3][0]);
                        let ty = f64::from(world[3][1]);
                        let x0_dev = ((f64::from(image.dst.origin.x) + tx) * s + 0.5).floor();
                        let y0_dev = ((f64::from(image.dst.origin.y) + ty) * s + 0.5).floor();
                        let x1_dev = ((f64::from(image.dst.max_x()) + tx) * s + 0.5).floor();
                        let y1_dev = ((f64::from(image.dst.max_y()) + ty) * s + 0.5).floor();
                        let w_dev = (x1_dev - x0_dev).max(0.0) as u32;
                        let h_dev = (y1_dev - y0_dev).max(0.0) as u32;
                        if w_dev >= 2 && h_dev >= 2 {
                            resources.sync_video_target_size(item.document, id, [w_dev, h_dev]);
                            draw.shape = rect(Rect::new(
                                (x0_dev / s - tx) as f32,
                                (y0_dev / s - ty) as f32,
                                (f64::from(w_dev) / s) as f32,
                                (f64::from(h_dev) / s) as f32,
                            ));
                            draw.bounds = rect(snap_clip_rect(item.bounds, world, scale));
                            if placed.rect[2] == w_dev && placed.rect[3] == h_dev {
                                draw.flags[3] |= 8;
                            }
                        }
                    }
                    draw.colors[0] = [1.0, 1.0, 1.0, inline_alpha];
                    draw.texels = placed.rect.map(|p| p as f32);
                    if is_video {
                        // Video textures may be rendered at target_size rather than intrinsic
                        // video_size, so always sample the full decoded frame across draw.shape.
                        draw.sample_rect = draw.texels;
                    } else {
                        let sx = placed.rect[2] as f32 / original.rect[2] as f32;
                        let sy = placed.rect[3] as f32 / original.rect[3] as f32;
                        draw.sample_rect = [
                            draw.texels[0] + image.src.origin.x * sx,
                            draw.texels[1] + image.src.origin.y * sy,
                            image.src.size.width * sx,
                            image.src.size.height * sy,
                        ];
                    }
                    let texture = scene.bind_texture(&placed.view);
                    scene.push(draw, props.effect, texture, scissor);
                }
                Primitive::GlyphRun(run) => {
                    let world = scene.matrices[props.transform.0 as usize];
                    let pure_translation = is_pure_translation_2d(world);
                    let s = f64::from(scale);
                    let (snap_dx_dev, snap_dy_dev) = if pure_translation {
                        let tx_dev = f64::from(world[3][0]) * s;
                        let ty_dev = f64::from(world[3][1]) * s;
                        (
                            (tx_dev + 0.5).floor() - tx_dev,
                            (ty_dev + 0.5).floor() - ty_dev,
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    for &(key, position) in &run.glyphs {
                        let resource =
                            resources.get(item.document, ResourceKey::Glyph(key), prefix)?;
                        let Some(placed) = resource.levels.first() else {
                            continue;
                        };
                        let [bx, by] = resource.bearing.map(|v| v as f32);
                        let [x, y, w, h] = placed.rect.map(|p| p as f32);
                        let [anchor_x, anchor_y] = key.device_origin(position);
                        let dst = if resource.coverage && pure_translation {
                            Rect::new(
                                ((f64::from(anchor_x + bx) + snap_dx_dev) / s) as f32,
                                ((f64::from(anchor_y - by) + snap_dy_dev) / s) as f32,
                                w / scale,
                                h / scale,
                            )
                        } else {
                            Rect::new(
                                (anchor_x + bx) / scale,
                                (anchor_y - by) / scale,
                                w / scale,
                                h / scale,
                            )
                        };
                        draw.flags[2] = if resource.coverage { 5 } else { 4 };
                        draw.flags[3] = if resource.coverage && pure_translation {
                            0
                        } else {
                            1
                        };
                        draw.bounds = rect(dst);
                        draw.shape = draw.bounds;
                        draw.texels = [x, y, w, h];
                        draw.sample_rect = draw.texels;
                        draw.colors[0] = if resource.coverage {
                            srgb(run.color)
                        } else {
                            [1.0, 1.0, 1.0, 1.0]
                        };
                        let texture = scene.bind_texture(&placed.view);
                        scene.push(draw, props.effect, texture, scissor);
                    }
                }
                Primitive::Path(_) => {
                    if let Some(sprite) = paths.items[index] {
                        let world = scene.matrices[props.transform.0 as usize];
                        if !no_early_clip
                            && instance_pixel_bounds(
                                rect(inflate(sprite.bounds, 1.0 / scale)),
                                world,
                                scale,
                                scissor,
                            )
                            .is_none()
                        {
                            continue;
                        }
                        let pure_translation = sprite.aligned && is_pure_translation_2d(world);
                        let bounds = if pure_translation {
                            let s = f64::from(scale);
                            let tx_dev = f64::from(world[3][0]) * s;
                            let ty_dev = f64::from(world[3][1]) * s;
                            let dx = ((tx_dev + 0.5).floor() - tx_dev) / s;
                            let dy = ((ty_dev + 0.5).floor() - ty_dev) / s;
                            Rect::new(
                                (f64::from(sprite.bounds.origin.x) + dx) as f32,
                                (f64::from(sprite.bounds.origin.y) + dy) as f32,
                                sprite.bounds.size.width,
                                sprite.bounds.size.height,
                            )
                        } else {
                            sprite.bounds
                        };
                        draw.flags[2] = 6;
                        draw.flags[3] = (sprite.aligned as u32) | ((pure_translation as u32) << 1);
                        draw.bounds = rect(bounds);
                        draw.shape = draw.bounds;
                        draw.texels = sprite.texels.map(|p| p as f32);
                        scene.push(draw, props.effect, 1, scissor);
                    }
                }
            }
            if only_effects.is_some() {
                instance_effect_slots.resize(scene.instances.len(), slot);
            }
        }
        if only_effects.is_some() {
            return Ok((scene, instance_effect_slots));
        }
        let viewport_rect = Rect::new(0.0, 0.0, full[2] as f32 / scale, full[3] as f32 / scale);
        for (index, effect) in props.effects.iter().enumerate() {
            let ancestor = isolated_clip[effect.parent.0 as usize];
            let stop = clip_stop(&props.clips, effect.clip, ancestor);
            let basic = PropertyRefs {
                clip: effect.clip,
                ..Default::default()
            };
            let composite = (index != 0
                && inlined_opacity[index].is_none()
                && needs_isolation(effect)
                && effect.clip != stop)
                .then(|| {
                scene.push_mask(
                    RoundedRect::new(viewport_rect, Default::default()),
                    basic,
                    stop,
                    scale,
                )
            });
            let mut backdrop_scissor = [0u32; 4];
            let backdrop = (index != 0 && !effect.backdrop.is_empty()).then(|| {
                let refs = PropertyRefs {
                    transform: effect.space,
                    ..basic
                };
                if let Some(projected) = oxreact_paint::project_bounds(
                    inflate(effect.bounds.rect, 1.0 / scale),
                    scene.matrices[effect.space.0 as usize],
                ) {
                    let s = f64::from(scale);
                    let x0 = (f64::from(projected.origin.x) * s)
                        .floor()
                        .clamp(0.0, f64::from(full[2])) as u32;
                    let y0 = (f64::from(projected.origin.y) * s)
                        .floor()
                        .clamp(0.0, f64::from(full[3])) as u32;
                    let x1 = (f64::from(projected.max_x()) * s)
                        .ceil()
                        .clamp(0.0, f64::from(full[2])) as u32;
                    let y1 = (f64::from(projected.max_y()) * s)
                        .ceil()
                        .clamp(0.0, f64::from(full[3])) as u32;
                    if x1 > x0 && y1 > y0 {
                        backdrop_scissor = [x0, y0, x1 - x0, y1 - y0];
                    }
                }
                scene.push_mask(effect.bounds, refs, stop, scale)
            });
            scene.masks.push(Masks {
                composite,
                backdrop,
                backdrop_scissor,
            });
        }
        Ok((scene, instance_effect_slots))
    }

    fn push_mask(
        &mut self,
        shape: RoundedRect,
        refs: PropertyRefs,
        stop: ClipId,
        scale: f32,
    ) -> u32 {
        let mut draw = Instance::new(inflate(shape.rect, 1.0 / scale), refs, 0);
        draw.colors[0] = [1.0; 4];
        draw.clip_stop[0] = stop.0;
        draw.shape(shape);
        let index = self.instances.len() as u32;
        self.instances.push(draw);
        index
    }

    fn bind_texture(&mut self, view: &wgpu::TextureView) -> usize {
        self.textures
            .iter()
            .position(|known| known == view)
            .unwrap_or_else(|| {
                self.textures.push(view.clone());
                self.textures.len() - 1
            })
    }

    fn push(&mut self, instance: Instance, effect: EffectId, texture: usize, scissor: [u32; 4]) {
        let world = self.matrices[instance.flags[0] as usize];
        let bounds = if !self.no_early_clip[effect.0 as usize] {
            let Some(bounds) = instance_pixel_bounds(instance.bounds, world, self.scale, scissor)
            else {
                return;
            };
            bounds
        } else {
            scissor
        };
        let unclipped = instance.flags[1] == instance.clip_stop[0];
        let rclip = !unclipped && instance.clip_stop[1] != 0;
        let is_aff = is_affine_2d(world);
        let affine = unclipped && is_aff;
        let rclip_affine = rclip && is_aff;
        let pipeline = match instance.flags[2] {
            0 if affine => PipelineKind::SolidFast,
            0 if rclip_affine => PipelineKind::SolidRClipFast,
            0 => PipelineKind::Solid,
            1 if affine && is_uniform_solid_border(&instance) => PipelineKind::BorderFast,
            1 if rclip_affine && is_uniform_solid_border(&instance) => {
                PipelineKind::BorderRClipFast
            }
            2 if affine => PipelineKind::ShadowFast,
            2 if rclip_affine => PipelineKind::ShadowRClipFast,
            3 if affine && instance.period[2] == 0.0 && (instance.flags[3] & 3) != 2 => {
                PipelineKind::GradientFast
            }
            3 if rclip_affine && instance.period[2] == 0.0 && (instance.flags[3] & 3) != 2 => {
                PipelineKind::GradientRClipFast
            }
            4 if affine
                && (instance.flags[3] & 1) != 0
                && (instance.flags[3] & 2) == 0
                && instance.period[2] == 0.0
                && instance.shape[2] > 0.0
                && instance.shape[3] > 0.0 =>
            {
                PipelineKind::ImageFast
            }
            4 if rclip_affine
                && (instance.flags[3] & 1) != 0
                && (instance.flags[3] & 2) == 0
                && instance.period[2] == 0.0
                && instance.shape[2] > 0.0
                && instance.shape[3] > 0.0 =>
            {
                PipelineKind::ImageRClipFast
            }
            4 => PipelineKind::Image,
            5 if affine && instance.shape[2] > 0.0 && instance.shape[3] > 0.0 => {
                PipelineKind::TextFast
            }
            5 if rclip_affine && instance.shape[2] > 0.0 && instance.shape[3] > 0.0 => {
                PipelineKind::TextRClipFast
            }
            5 => PipelineKind::Text,
            6 if affine
                && (instance.flags[3] & 1) != 0
                && instance.shape[2] > 0.0
                && instance.shape[3] > 0.0 =>
            {
                PipelineKind::PathFast
            }
            _ => PipelineKind::Complex,
        };
        let index = self.instances.len() as u32;
        self.instances.push(instance);
        if let Some(last) = self.batches.last_mut()
            && last.effect == effect
            && last.texture == texture
            && last.scissor == scissor
            && last.pipeline == pipeline
        {
            last.indices.end += 1;
            last.bounds = union_rect(last.bounds, bounds);
        } else {
            self.batches.push(Batch {
                indices: index..index + 1,
                effect,
                texture,
                scissor,
                bounds,
                pipeline,
            });
        }
    }
}

pub(super) fn clip_stop(clips: &[oxreact_paint::ClipNode], mut clip: ClipId, ancestor: ClipId) -> ClipId {
    while clip != ancestor && clip != ClipId(0) {
        clip = clips[clip.0 as usize].parent;
    }
    clip
}

pub(super) fn rect(rect: Rect) -> [f32; 4] {
    [
        rect.origin.x,
        rect.origin.y,
        rect.size.width,
        rect.size.height,
    ]
}

fn radii(shape: RoundedRect) -> [[f32; 4]; 2] {
    let [tl, tr, br, bl] = shape.radii;
    [
        [tl.width, tl.height, tr.width, tr.height],
        [br.width, br.height, bl.width, bl.height],
    ]
}

pub(super) fn inflate(rect: Rect, padding: f32) -> Rect {
    Rect::new(
        rect.origin.x - padding,
        rect.origin.y - padding,
        rect.size.width + 2.0 * padding,
        rect.size.height + 2.0 * padding,
    )
}

fn is_pure_translation(world: Matrix) -> bool {
    world[0] == [1.0, 0.0, 0.0, 0.0]
        && world[1] == [0.0, 1.0, 0.0, 0.0]
        && world[3][3] == 1.0
}

fn snap_clip_rect(rect: Rect, world: Matrix, scale: f32) -> Rect {
    if !is_pure_translation(world) {
        return rect;
    }
    let s = f64::from(scale);
    let tx = f64::from(world[3][0]);
    let ty = f64::from(world[3][1]);
    let snap = |v: f32, t: f64| ((((f64::from(v) + t) * s + 0.5).floor() / s) - t) as f32;
    let x0 = snap(rect.origin.x, tx);
    let y0 = snap(rect.origin.y, ty);
    let x1 = snap(rect.max_x(), tx);
    let y1 = snap(rect.max_y(), ty);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn pixel_aligned(world: Matrix, scale: f32) -> bool {
    is_pure_translation(world)
        && (world[3][0] * scale).fract() == 0.0
        && (world[3][1] * scale).fract() == 0.0
}

fn snap_rect(rect: Rect, scale: f32) -> Rect {
    // Blink rounds each edge independently, with half pixels towards +infinity.
    let px = |value: f32| (f64::from(value) * f64::from(scale) + 0.5).floor() as f32 / scale;
    let x = px(rect.origin.x);
    let y = px(rect.origin.y);
    Rect::new(x, y, px(rect.max_x()) - x, px(rect.max_y()) - y)
}

fn snap_box(rect: Rect, world: Matrix, scale: f32) -> Rect {
    if pixel_aligned(world, scale) {
        snap_rect(rect, scale)
    } else {
        rect
    }
}

fn snap_shape(shape: RoundedRect, world: Matrix, scale: f32) -> RoundedRect {
    let rect = snap_box(shape.rect, world, scale);
    RoundedRect::new(rect, shape.radii)
}

fn scissor_rect_axes(
    current: [u32; 4],
    rect: Rect,
    world: Matrix,
    scale: f32,
    axes: [bool; 2],
) -> [u32; 4] {
    if world[0][1] != 0.0
        || world[1][0] != 0.0
        || world[0][3] != 0.0
        || world[1][3] != 0.0
        || world[3][3] <= 0.0
    {
        return current;
    }
    let [tx, ty, _, w] = world[3];
    let s = f64::from(scale);
    let wf = f64::from(w);
    let [x, y, width, height] = current;
    let min_x = f64::from(x);
    let max_x = f64::from(x.saturating_add(width));
    let min_y = f64::from(y);
    let max_y = f64::from(y.saturating_add(height));
    let (x0, x1) = if axes[0] {
        let a = (f64::from(rect.origin.x) * f64::from(world[0][0]) + f64::from(tx)) * s / wf;
        let b = (f64::from(rect.max_x()) * f64::from(world[0][0]) + f64::from(tx)) * s / wf;
        let lo = snap_near_int(a.min(b)).floor().clamp(min_x, max_x) as u32;
        let hi = snap_near_int(a.max(b)).ceil().clamp(min_x, max_x) as u32;
        (lo, hi)
    } else {
        (x, x.saturating_add(width))
    };
    let (y0, y1) = if axes[1] {
        let a = (f64::from(rect.origin.y) * f64::from(world[1][1]) + f64::from(ty)) * s / wf;
        let b = (f64::from(rect.max_y()) * f64::from(world[1][1]) + f64::from(ty)) * s / wf;
        let lo = snap_near_int(a.min(b)).floor().clamp(min_y, max_y) as u32;
        let hi = snap_near_int(a.max(b)).ceil().clamp(min_y, max_y) as u32;
        (lo, hi)
    } else {
        (y, y.saturating_add(height))
    };
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

fn scissor_rect(current: [u32; 4], rect: Rect, world: Matrix, scale: f32) -> [u32; 4] {
    scissor_rect_axes(current, rect, world, scale, [true, true])
}

/// The colours of the outer and inner halves of the side at `index`, in
/// top, right, bottom, left order. Only groove and ridge sides differ.
fn side_colors(side: oxreact_paint::BorderSide, index: usize) -> [[f32; 4]; 2] {
    let color = srgb(side.color);
    if !side.is_bevel() {
        return [color; 2];
    }
    // Chromium draws a groove or ridge no wider than 1px in its own colour,
    // at every device scale.
    if matches!(side.style, BorderStyle::Groove | BorderStyle::Ridge) && side.width <= 1.0 {
        let plain = if side.current_color {
            bevel(color, true)[1]
        } else {
            color
        };
        return [plain; 2];
    }
    let [dark, light] = bevel(color, side.current_color);
    let top_or_left = index == 0 || index == 3;
    let sunken = matches!(side.style, BorderStyle::Inset | BorderStyle::Groove);
    let outer = if top_or_left == sunken { dark } else { light };
    let inner = match side.style {
        BorderStyle::Groove | BorderStyle::Ridge if outer == dark => light,
        BorderStyle::Groove | BorderStyle::Ridge => dark,
        _ => outer,
    };
    [outer, inner]
}

fn border_style(style: BorderStyle) -> u32 {
    match style {
        BorderStyle::None => 0,
        BorderStyle::Hidden => 1,
        BorderStyle::Solid => 2,
        BorderStyle::Dotted => 3,
        BorderStyle::Dashed => 4,
        BorderStyle::Double => 5,
        BorderStyle::Groove => 6,
        BorderStyle::Ridge => 7,
        BorderStyle::Inset => 8,
        BorderStyle::Outset => 9,
    }
}

fn gradient_geometry(geometry: GradientGeometry) -> (u32, [f32; 4]) {
    match geometry {
        GradientGeometry::Linear { start, end } => (0, [start.x, start.y, end.x, end.y]),
        GradientGeometry::Radial { center, radii } => {
            (1, [center.x, center.y, radii.width, radii.height])
        }
        GradientGeometry::Conic {
            center,
            start_angle,
        } => (2, [center.x, center.y, start_angle, 0.0]),
    }
}

fn mip_level(src: Rect, dst: Rect, world: Matrix, scale: f32, sampling: SamplingMode) -> usize {
    if sampling == SamplingMode::Nearest {
        return 0;
    }
    let project = |p: Point| {
        let w = world[0][3] * p.x + world[1][3] * p.y + world[3][3];
        [
            (world[0][0] * p.x + world[1][0] * p.y + world[3][0]) / w,
            (world[0][1] * p.x + world[1][1] * p.y + world[3][1]) / w,
        ]
    };
    let origin = project(dst.origin);
    let x = project(Point {
        x: dst.max_x(),
        y: dst.origin.y,
    });
    let y = project(Point {
        x: dst.origin.x,
        y: dst.max_y(),
    });
    let distance = |p: [f32; 2]| (p[0] - origin[0]).hypot(p[1] - origin[1]) * scale;
    (src.size.width / distance(x))
        .max(src.size.height / distance(y))
        .log2()
        .max(0.0) as usize
}

struct Ramp {
    row: u32,
    range: [f32; 2],
    geometry: GradientGeometry,
    repeating: bool,
    tile: Tile,
}

#[derive(Default)]
pub(super) struct RampCache {
    display_list: Option<Arc<Vec<oxreact_paint::DisplayItem>>>,
    effect_invisible: Vec<bool>,
    ramps: Option<Arc<Ramps>>,
}

impl RampCache {
    pub fn clear(&mut self) {
        self.display_list = None;
        self.effect_invisible.clear();
        self.ramps = None;
    }
}

struct Ramps {
    rows: HashMap<usize, Ramp>,
    view: wgpu::TextureView,
}

impl Ramps {
    #[allow(clippy::too_many_arguments)]
    fn cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        display_list: &Arc<Vec<oxreact_paint::DisplayItem>>,
        placeholder: &wgpu::TextureView,
        matrices: &[Matrix],
        scissor: &[[u32; 4]],
        effect_invisible: &[bool],
        effect_no_early_clip: &[bool],
        scale: f32,
        ramp_cache: Option<&mut RampCache>,
    ) -> Result<Arc<Self>, Error> {
        if let Some(cache) = ramp_cache {
            if cache
                .display_list
                .as_ref()
                .is_some_and(|dl| Arc::ptr_eq(dl, display_list))
                && cache.effect_invisible == effect_invisible
                && let Some(ramps) = &cache.ramps
            {
                return Ok(Arc::clone(ramps));
            }
            let visible_gradients = display_list
                .iter()
                .filter(|item| {
                    !effect_invisible[item.properties.effect.0 as usize]
                        && matches!(
                            &item.primitive,
                            Primitive::BackgroundImage { layer, .. }
                                if matches!(layer.image, BackgroundImage::Gradient(_))
                        )
                })
                .count();
            if visible_gradients <= 256 {
                let ramps = Arc::new(Self::new(
                    device,
                    queue,
                    display_list,
                    placeholder,
                    matrices,
                    scissor,
                    effect_invisible,
                    effect_no_early_clip,
                    scale,
                    false,
                )?);
                cache.display_list = Some(Arc::clone(display_list));
                cache.effect_invisible = effect_invisible.to_vec();
                cache.ramps = Some(Arc::clone(&ramps));
                return Ok(ramps);
            }
        }
        Self::new(
            device,
            queue,
            display_list,
            placeholder,
            matrices,
            scissor,
            effect_invisible,
            effect_no_early_clip,
            scale,
            true,
        )
        .map(Arc::new)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &[oxreact_paint::DisplayItem],
        placeholder: &wgpu::TextureView,
        matrices: &[Matrix],
        scissor: &[[u32; 4]],
        effect_invisible: &[bool],
        effect_no_early_clip: &[bool],
        scale: f32,
        cull: bool,
    ) -> Result<Self, Error> {
        let mut rows = HashMap::new();
        let mut data = Vec::new();
        for (index, item) in list.iter().enumerate() {
            let eff = item.properties.effect.0 as usize;
            if effect_invisible[eff] {
                continue;
            }
            let Primitive::BackgroundImage { layer, origin, .. } = &item.primitive else {
                continue;
            };
            let BackgroundImage::Gradient(value) = &layer.image else {
                continue;
            };
            if cull
                && !effect_no_early_clip[eff]
                && instance_pixel_bounds(
                    rect(item.bounds),
                    matrices[item.properties.transform.0 as usize],
                    scale,
                    scissor[item.properties.clip.0 as usize],
                )
                .is_none()
            {
                continue;
            }
            let Some(tile) = tile(layer, *origin, None) else {
                continue;
            };
            let gradient = resolve_gradient(value, tile.rect);
            let row = (data.len() / (RAMP_WIDTH * 4)) as u32;
            let (range, bytes) = gradient_ramp(&gradient);
            data.extend(bytes);
            rows.insert(
                index,
                Ramp {
                    row,
                    range,
                    geometry: gradient.geometry,
                    repeating: gradient.repeating,
                    tile,
                },
            );
        }

        if rows.is_empty() {
            return Ok(Self {
                rows,
                view: placeholder.clone(),
            });
        }
        let height = (data.len() / (RAMP_WIDTH * 4)) as u32;
        if height > device.limits().max_texture_dimension_2d {
            return Err("frame gradient ramps exceed the atlas extent".into());
        }
        let width = RAMP_WIDTH as u32;
        let texture = texture(device, [width, height], SCENE_FORMAT);
        queue.write_texture(
            texture.as_image_copy(),
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            extent(width, height),
        );
        Ok(Self {
            rows,
            view: texture.create_view(&Default::default()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_matrix() -> Matrix {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn exact_integer_scissor_handles_1_25x_f32_rounding() {
        let scale = 1.25f32;
        let world = identity_matrix();
        for ox in 0..100 {
            for w in 1..100 {
                let x0 = (ox as f32) / scale;
                let x1 = ((ox + w) as f32) / scale;
                let r = Rect::new(x0, 0.0, x1 - x0, 80.0 / scale);
                assert!(
                    exact_integer_scissor_axes(r, world, scale, [true, true]),
                    "expected snapped rect ox={ox} w={w} ({x0}..{}) to be exact at 1.25x",
                    r.max_x()
                );
            }
        }
    }

    #[test]
    fn scissor_rect_axes_clips_single_axis_and_snaps_near_int() {
        let world = identity_matrix();
        let current = [10, 20, 300, 200];
        let x_only = Rect::new(50.0, 100.0, 120.0, 10.0);
        assert_eq!(
            scissor_rect_axes(current, x_only, world, 1.0, [true, false]),
            [50, 20, 120, 200]
        );
        let y_only = Rect::new(100.0, 40.0, 10.0, 90.0);
        assert_eq!(
            scissor_rect_axes(current, y_only, world, 1.0, [false, true]),
            [10, 40, 300, 90]
        );
        let near_int = Rect::new(16.999_999, 20.0, 100.000_002, 50.0);
        assert_eq!(
            scissor_rect_axes([0, 0, 500, 500], near_int, world, 1.0, [true, true]),
            [17, 20, 100, 50]
        );
    }

    #[test]
    fn snap_clip_rect_aligns_fractional_scroll_at_1_25x() {
        let scale = 1.25f32;
        let r = Rect::new(0.0, 540.0, 1536.0, 300.0);
        for scroll_top in [1, 2, 3, 333, 334, 335] {
            let mut world = identity_matrix();
            world[3][1] = -(scroll_top as f32);
            let snapped = snap_clip_rect(r, world, scale);
            assert!(
                exact_integer_scissor_axes(snapped, world, scale, [true, true]),
                "expected snapped clip for scroll_top={scroll_top} ({snapped:?}) to be exact at 1.25x"
            );
        }
    }

    #[test]
    fn glyph_snap_flag_and_bounds_for_fractional_scroll_vs_scaled() {
        if std::env::var("OXREACT_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        use std::sync::Arc;
        use oxreact_paint::{
            DisplayItem, Frame, GlyphRun, ItemId, PaintColor, PropertyTrees, TransformNode,
        };
        use oxreact_types::{
            DocumentId, NodeId,
            render::{
                Bitmap, BitmapFormat, FontInstanceId, FrameId, GlyphKey, ResourceMessage,
                ResourceSeq, ResourceUpdate, Viewport,
            },
        };

        let gpu = pollster::block_on(crate::StaticRenderer::headless()).unwrap();
        let device = gpu.device().clone();
        let queue = gpu.queue().clone();
        let mut resources = Resources::new(&device);
        let placeholder =
            texture(&device, [1, 1], SCENE_FORMAT).create_view(&Default::default());
        let key = GlyphKey::for_position(FontInstanceId(1), 7, Point { x: 10.0, y: 20.0 }, 1.25);
        resources
            .apply(
                &device,
                &queue,
                &super::super::effects::Effects::new(&device),
                &mut oxreact_canvas::Renderer::lazy(&device, &queue),
                [ResourceMessage {
                    document: DocumentId::ROOT,
                    seq: ResourceSeq(1),
                    update: ResourceUpdate::PutGlyph {
                        key,
                        bitmap: Bitmap {
                            size: [8, 12],
                            stride: 8,
                            format: BitmapFormat::R8Coverage,
                            pixels: vec![255; 96].into(),
                        },
                        bearing: [1, 10],
                    },
                }],
                false,
            )
            .unwrap();

        let make_frame = |local: Matrix| {
            let props = PropertyTrees {
                transforms: Arc::from([TransformNode {
                    fragment: None,
                    parent: oxreact_paint::TransformId(0),
                    owner: NodeId::NONE,
                    local,
                    scroll: oxreact_paint::ScrollId(0),
                    sticky: None,
                    preserve_3d: false,
                }]),
                clips: Arc::from([oxreact_paint::ClipNode {
                    parent: ClipId(0),
                    space: oxreact_paint::TransformId(0),
                    shape: None,
                }]),
                effects: Arc::from([oxreact_paint::EffectNode {
                    parent: EffectId(0),
                    bounds: RoundedRect::new(Rect::new(0.0, 0.0, 200.0, 200.0), Default::default()),
                    space: oxreact_paint::TransformId(0),
                    clip: ClipId(0),
                    opacity: 1.0,
                    filters: Box::new([]),
                    backdrop: Box::new([]),
                    blend: oxreact_types::fragment::BlendMode::Normal,
                    isolated: false,
                }]),
                scrolls: Box::from([oxreact_paint::ScrollNode {
                    parent: oxreact_paint::ScrollId(0),
                    owner: DocumentId::ROOT.node(NodeId::NONE),
                    space: oxreact_paint::TransformId(0),
                    scrollport: Rect::new(0.0, 0.0, 200.0, 200.0),
                    overflow: Rect::new(0.0, 0.0, 200.0, 200.0),
                    initial_offset: Point::default(),
                    generation: 0,
                    axes: [false; 2],
                    wheel_axes: [false; 2],
                    overlay_scrollbars: false,
                    scrollbar_interaction: Default::default(),
                    overscroll: [oxreact_types::fragment::OverscrollBehavior::Auto; 2],
                }]),
                animations: Arc::from([]),
            };
            CommittedFrame {
                id: FrameId(1),
                viewport: Viewport {
                    css: Size {
                        width: 200.0,
                        height: 200.0,
                    },
                    device: [250, 250],
                    scale: 1.25,
                    epoch: 1,
                },
                frame: Frame {
                    focus: Default::default(),
                    display_list: Arc::new(vec![DisplayItem {
                        document: DocumentId::ROOT,
                        id: ItemId(FragmentId(0), 0),
                        bounds: Rect::new(0.0, 0.0, 100.0, 100.0),
                        properties: PropertyRefs::default(),
                        primitive: Primitive::GlyphRun(GlyphRun {
                            color: PaintColor {
                                space: oxreact_paint::ColorSpace::Srgb,
                                rgba: [1.0, 1.0, 1.0, 1.0],
                            },
                            glyphs: Box::new([(key, Point { x: 10.0, y: 20.0 })]),
                        }),
                    }]),
                    property_trees: props,
                    hit_test: Default::default(),
                    resource_updates: ResourceSeq(1),
                    damage: oxreact_paint::Damage::Full,
                    ime_area: None,
                    overlay_items: None,
                },
                publication: None,
                drag_overlay: None,
                debug: None,
            }
        };

        let mut scrolled = identity_matrix();
        scrolled[3][1] = -2.0;
        let frame = make_frame(scrolled);
        let paths = Paths {
            view: placeholder.clone(),
            clips: Vec::new(),
            items: Vec::new(),
        };
        let mut warned = HashSet::new();
        let prep = Prepared::new(
            &device,
            &queue,
            &resources,
            &frame,
            (&paths, vec![scrolled]),
            &placeholder,
            &mut warned,
            None,
        )
        .unwrap();
        let inst = prep.instances[0];
        assert_eq!(inst.flags[3], 0);
        // ty_dev = -2.5 -> floor(-2.5 + 0.5) = -2.0 -> delta = +0.5 dev px.
        // anchor_y = 25.0, by = 10 -> (15.0 + 0.5) / 1.25 = 12.4
        let snapped_y_dev = (f64::from(inst.bounds[1]) - 2.0) * 1.25;
        assert!(
            (snapped_y_dev - snapped_y_dev.round()).abs() < 1e-3,
            "expected integer device y after scroll, got {snapped_y_dev}"
        );

        let mut scaled = identity_matrix();
        scaled[0][0] = 1.5;
        let frame_scaled = make_frame(scaled);
        let prep_scaled = Prepared::new(
            &device,
            &queue,
            &resources,
            &frame_scaled,
            (&paths, vec![scaled]),
            &placeholder,
            &mut warned,
            None,
        )
        .unwrap();
        assert_eq!(prep_scaled.instances[0].flags[3], 1);
    }

    #[test]
    fn with_inlined_opacity_scales_alpha_per_primitive_kind() {
        let mut solid = Instance::zeroed();
        solid.flags[2] = 0;
        solid.colors[0] = [0.2, 0.4, 0.6, 0.8];
        let s = solid.with_inlined_opacity(0.5);
        assert_eq!(s.colors[0], [0.2, 0.4, 0.6, 0.4]);

        let mut border = Instance::zeroed();
        border.flags[2] = 1;
        border.colors = [[1.0; 4]; 4];
        border.texels = [0.5; 4];
        border.sample_rect = [0.2; 4];
        border.tile = [0.4; 4];
        border.period = [0.6; 4];
        let b = border.with_inlined_opacity(0.5);
        assert!(b.colors.iter().all(|c| (c[3] - 0.5).abs() < 1e-6));
        assert!((b.texels[3] - 0.25).abs() < 1e-6);
        assert!((b.sample_rect[3] - 0.1).abs() < 1e-6);
        assert!((b.tile[3] - 0.2).abs() < 1e-6);
        assert!((b.period[3] - 0.3).abs() < 1e-6);

        let mut shadow = Instance::zeroed();
        shadow.flags[2] = 2;
        shadow.colors[0] = [0.0, 0.0, 0.0, 1.0];
        assert!((shadow.with_inlined_opacity(0.25).colors[0][3] - 0.25).abs() < 1e-6);

        let mut img = Instance::zeroed();
        img.flags[2] = 4;
        img.colors[0] = [1.0, 1.0, 1.0, 1.0];
        assert!((img.with_inlined_opacity(0.75).colors[0][3] - 0.75).abs() < 1e-6);
    }
}
