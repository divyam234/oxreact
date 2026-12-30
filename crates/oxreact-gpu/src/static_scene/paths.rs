// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use guillotiere::{SimpleAtlasAllocator, size2};
use oxreact_paint::{
    ClipNode, ClipShape, DisplayItem, FillRule, Frame, GradientGeometry, Matrix, PathBrush,
    Primitive,
};
use oxreact_types::Rect;
use vello::{
    kurbo::{Affine, BezPath, PathEl, Shape, Vec2},
    peniko::{Brush, Color, ColorStop, Extend, Fill, Gradient},
};

use super::color::{dynamic, hue, srgb, tag};
use crate::{Error, SCENE_FORMAT, extent};

#[derive(Clone, Debug)]
struct CachedPaths {
    hash: u64,
    bytes: u64,
    view: wgpu::TextureView,
    clips: Vec<Option<Sprite>>,
    items: Vec<Option<Sprite>>,
}

#[derive(Clone, Debug)]
struct FastFramePaths {
    display_list: Arc<Vec<DisplayItem>>,
    clips: Arc<[ClipNode]>,
    scale_bits: u64,
    effect_invisible: Vec<bool>,
    space_grids: Vec<(u32, [u32; 7])>,
    paths: Arc<Paths>,
}

fn matrix_grid_bits(w: Matrix) -> [u32; 7] {
    [
        w[0][0], w[0][1], w[0][3], w[1][0], w[1][1], w[1][3], w[3][3],
    ]
    .map(f32::to_bits)
}

#[derive(Debug, Default)]
pub(super) struct PathCache {
    entries: VecDeque<CachedPaths>,
    total_bytes: u64,
    last_frame: Option<FastFramePaths>,
}

impl PathCache {
    const MAX_ENTRIES: usize = 16;
    const MAX_BYTES: u64 = 16 * 1024 * 1024;

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.last_frame = None;
    }

    fn get(&mut self, hash: u64) -> Option<&CachedPaths> {
        let index = self.entries.iter().position(|entry| entry.hash == hash)?;
        if index != 0 {
            let entry = self.entries.remove(index).unwrap();
            self.entries.push_front(entry);
        }
        self.entries.front()
    }

    fn insert(&mut self, entry: CachedPaths) {
        if entry.bytes > Self::MAX_BYTES {
            return;
        }
        while self.entries.len() >= Self::MAX_ENTRIES
            || self.total_bytes.saturating_add(entry.bytes) > Self::MAX_BYTES
        {
            if let Some(evicted) = self.entries.pop_back() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            } else {
                break;
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(entry.bytes);
        self.entries.push_front(entry);
    }
}

fn hash_bez_path(path: &BezPath, h: &mut DefaultHasher) {
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                0u8.hash(h);
                p.x.to_bits().hash(h);
                p.y.to_bits().hash(h);
            }
            PathEl::LineTo(p) => {
                1u8.hash(h);
                p.x.to_bits().hash(h);
                p.y.to_bits().hash(h);
            }
            PathEl::QuadTo(p1, p2) => {
                2u8.hash(h);
                p1.x.to_bits().hash(h);
                p1.y.to_bits().hash(h);
                p2.x.to_bits().hash(h);
                p2.y.to_bits().hash(h);
            }
            PathEl::CurveTo(p1, p2, p3) => {
                3u8.hash(h);
                p1.x.to_bits().hash(h);
                p1.y.to_bits().hash(h);
                p2.x.to_bits().hash(h);
                p2.y.to_bits().hash(h);
                p3.x.to_bits().hash(h);
                p3.y.to_bits().hash(h);
            }
            PathEl::ClosePath => 4u8.hash(h),
        }
    }
    0xFFu8.hash(h);
}

fn hash_paint_color(c: oxreact_paint::PaintColor, h: &mut DefaultHasher) {
    std::mem::discriminant(&c.space).hash(h);
    for v in c.rgba {
        v.to_bits().hash(h);
    }
}

fn hash_brush(brush: &PathBrush, h: &mut DefaultHasher) {
    match brush {
        PathBrush::Color(c) => {
            0u8.hash(h);
            hash_paint_color(*c, h);
        }
        PathBrush::Gradient(g) => {
            1u8.hash(h);
            match g.geometry {
                GradientGeometry::Linear { start, end } => {
                    0u8.hash(h);
                    start.x.to_bits().hash(h);
                    start.y.to_bits().hash(h);
                    end.x.to_bits().hash(h);
                    end.y.to_bits().hash(h);
                }
                GradientGeometry::Radial { center, radii } => {
                    1u8.hash(h);
                    center.x.to_bits().hash(h);
                    center.y.to_bits().hash(h);
                    radii.width.to_bits().hash(h);
                    radii.height.to_bits().hash(h);
                }
                GradientGeometry::Conic {
                    center,
                    start_angle,
                } => {
                    2u8.hash(h);
                    center.x.to_bits().hash(h);
                    center.y.to_bits().hash(h);
                    start_angle.to_bits().hash(h);
                }
            }
            std::mem::discriminant(&g.interpolation).hash(h);
            std::mem::discriminant(&g.hue).hash(h);
            g.repeating.hash(h);
            g.stops.len().hash(h);
            for (pos, col) in g.stops.iter() {
                pos.to_bits().hash(h);
                hash_paint_color(*col, h);
            }
            g.hints.len().hash(h);
            for hint in g.hints.iter() {
                hint.map(f32::to_bits).hash(h);
            }
        }
    }
}

fn hash_fill_rule(rule: FillRule, h: &mut DefaultHasher) {
    match rule {
        FillRule::NonZero => 0u8.hash(h),
        FillRule::EvenOdd => 1u8.hash(h),
    }
}

fn hash_jobs(
    width: u32,
    height: u32,
    clip_count: usize,
    item_count: usize,
    jobs: &[Job<'_>],
) -> u64 {
    let mut h = DefaultHasher::new();
    width.hash(&mut h);
    height.hash(&mut h);
    clip_count.hash(&mut h);
    item_count.hash(&mut h);
    jobs.len().hash(&mut h);
    for job in jobs {
        job.index.hash(&mut h);
        job.origin.x.to_bits().hash(&mut h);
        job.origin.y.to_bits().hash(&mut h);
        job.size.hash(&mut h);
        job.aligned.hash(&mut h);
        for c in job.pixel_grid.as_coeffs() {
            c.to_bits().hash(&mut h);
        }
        match job.source {
            Source::Clip(path, rule) => {
                0u8.hash(&mut h);
                hash_fill_rule(rule, &mut h);
                hash_bez_path(path, &mut h);
            }
            Source::Item(item) => {
                1u8.hash(&mut h);
                hash_bez_path(item.path.as_ref(), &mut h);
                match &item.fill {
                    None => 0u8.hash(&mut h),
                    Some((brush, rule)) => {
                        1u8.hash(&mut h);
                        hash_fill_rule(*rule, &mut h);
                        hash_brush(brush, &mut h);
                    }
                }
                match &item.stroke {
                    None => 0u8.hash(&mut h),
                    Some((brush, stroke)) => {
                        1u8.hash(&mut h);
                        hash_brush(brush, &mut h);
                        stroke.width.to_bits().hash(&mut h);
                        stroke.miter_limit.to_bits().hash(&mut h);
                        std::mem::discriminant(&stroke.join).hash(&mut h);
                        std::mem::discriminant(&stroke.start_cap).hash(&mut h);
                        std::mem::discriminant(&stroke.end_cap).hash(&mut h);
                        stroke.dash_offset.to_bits().hash(&mut h);
                        stroke.dash_pattern.len().hash(&mut h);
                        for d in stroke.dash_pattern.iter() {
                            d.to_bits().hash(&mut h);
                        }
                    }
                }
            }
        }
    }
    h.finish()
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Sprite {
    pub bounds: Rect,
    pub texels: [u32; 4],
    pub aligned: bool,
}

#[derive(Debug)]
pub(super) struct Paths {
    pub view: wgpu::TextureView,
    pub clips: Vec<Option<Sprite>>,
    pub items: Vec<Option<Sprite>>,
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Clip(&'a BezPath, FillRule),
    Item(&'a oxreact_paint::PathPaint),
}

impl Source<'_> {
    fn bounds(self) -> vello::kurbo::Rect {
        match self {
            Self::Clip(path, _) => path.bounding_box(),
            Self::Item(item) => {
                let bounds = item.path.bounding_box();
                let stroke = item.stroke.as_ref().map_or(0.0, |(_, stroke)| {
                    stroke.width * stroke.miter_limit.max(1.0) * 0.5
                });
                bounds.inflate(stroke, stroke)
            }
        }
    }

    fn draw(self, scene: &mut vello::Scene, matrix: Affine) {
        match self {
            Self::Clip(path, rule) => scene.fill(fill(rule), matrix, Color::WHITE, None, path),
            Self::Item(item) => {
                if let Some((value, rule)) = &item.fill {
                    let (brush, transform) = brush(value);
                    scene.fill(fill(*rule), matrix, &brush, transform, item.path.as_ref());
                }
                if let Some((value, stroke)) = &item.stroke {
                    let (brush, transform) = brush(value);
                    scene.stroke(stroke, matrix, &brush, transform, item.path.as_ref());
                }
            }
        }
    }
}

fn brush(value: &PathBrush) -> (Brush, Option<Affine>) {
    let PathBrush::Gradient(value) = value else {
        let PathBrush::Color(color) = value else {
            unreachable!()
        };
        return (Color::new(srgb(*color)).into(), None);
    };
    let first = value.stops.first().map_or(0.0, |stop| stop.0);
    let last = value.stops.last().map_or(1.0, |stop| stop.0);
    if first >= last {
        let rgba = value.stops.last().map_or([0.0; 4], |stop| srgb(stop.1));
        return (Color::new(rgba).into(), None);
    }
    let point = |p: oxreact_types::Point| (f64::from(p.x), f64::from(p.y));
    let (gradient, transform) = match value.geometry {
        GradientGeometry::Linear { start, end } => {
            let along = |t: f32| {
                (
                    f64::from(start.x + (end.x - start.x) * t),
                    f64::from(start.y + (end.y - start.y) * t),
                )
            };
            (Gradient::new_linear(along(first), along(last)), None)
        }
        GradientGeometry::Radial { center, radii } => {
            let center = point(center);
            let rx = radii.width.max(1e-5);
            let scale = Affine::translate(center)
                * Affine::scale_non_uniform(1.0, f64::from(radii.height.max(1e-5) / rx))
                * Affine::translate((-center.0, -center.1));
            (
                Gradient::new_two_point_radial(
                    center,
                    rx * first.max(0.0),
                    center,
                    rx * last.max(1e-5),
                ),
                Some(scale),
            )
        }
        GradientGeometry::Conic {
            center,
            start_angle,
        } => {
            let start = start_angle - std::f32::consts::FRAC_PI_2;
            let angle = |position| start + position * std::f32::consts::TAU;
            (
                Gradient::new_sweep(point(center), angle(first), angle(last)),
                None,
            )
        }
    };
    let stops: Vec<_> = value
        .stops
        .iter()
        .map(|(position, color)| ColorStop {
            offset: (position - first) / (last - first),
            color: dynamic(*color),
        })
        .collect();
    let spread = if value.repeating {
        Extend::Repeat
    } else {
        Extend::Pad
    };
    let gradient = gradient
        .with_stops(stops.as_slice())
        .with_extend(spread)
        .with_interpolation_cs(tag(value.interpolation))
        .with_hue_direction(hue(value.hue));
    (gradient.into(), transform)
}

fn fill(rule: FillRule) -> Fill {
    match rule {
        FillRule::NonZero => Fill::NonZero,
        FillRule::EvenOdd => Fill::EvenOdd,
    }
}

struct Job<'a> {
    source: Source<'a>,
    index: usize,
    bounds: vello::kurbo::Rect,
    size: [u32; 2],
    pixel_grid: Affine,
    origin: Vec2,
    aligned: bool,
}

impl Paths {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut oxreact_canvas::Renderer,
        placeholder: &wgpu::TextureView,
        frame: &Frame,
        scale: f64,
        viewport: [u32; 2],
        matrices: &[Matrix],
        cache: &mut PathCache,
    ) -> Result<Arc<Self>, Error> {
        let effects = &frame.property_trees.effects;
        let effect_invisible: Vec<bool> = (0..effects.len())
            .map(|i| {
                let mut cur = i;
                for _ in 0..effects.len() {
                    let node = &effects[cur];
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
        if let Some(fast) = &cache.last_frame
            && Arc::ptr_eq(&fast.display_list, &frame.display_list)
            && Arc::ptr_eq(&fast.clips, &frame.property_trees.clips)
            && fast.scale_bits == scale.to_bits()
            && fast.effect_invisible == effect_invisible
            && fast
                .space_grids
                .iter()
                .all(|&(sp, bits)| matrices.get(sp as usize).is_some_and(|&m| matrix_grid_bits(m) == bits))
        {
            return Ok(Arc::clone(&fast.paths));
        }
        let mut paths = Self {
            view: placeholder.clone(),
            clips: vec![None; frame.property_trees.clips.len()],
            items: vec![None; frame.display_list.len()],
        };
        let effect_has_filter: Vec<bool> = (0..effects.len())
            .map(|i| {
                let mut cur = i;
                for _ in 0..effects.len() {
                    let node = &effects[cur];
                    if !node.filters.is_empty() {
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
        let css_w = viewport[0] as f32 / scale as f32;
        let css_h = viewport[1] as f32 / scale as f32;
        let mut used_spaces = Vec::new();
        let mut has_viewport_culled_path = false;
        let mut raw_jobs: Vec<(usize, Source<'_>, u32)> = Vec::new();
        for (index, clip) in frame.property_trees.clips.iter().enumerate() {
            if let Some(ClipShape::Path(path, rule)) = &clip.shape {
                used_spaces.push(clip.space.0);
                raw_jobs.push((index, Source::Clip(path, *rule), clip.space.0));
            }
        }
        for (index, item) in frame.display_list.iter().enumerate() {
            let Primitive::Path(path) = &item.primitive else {
                continue;
            };
            let eff = item.properties.effect.0 as usize;
            if effect_invisible[eff] {
                continue;
            }
            let space = item.properties.transform.0;
            used_spaces.push(space);
            if !effect_has_filter[eff] {
                let sb = Source::Item(path).bounds();
                if sb.is_finite() && sb.width() > 0.0 && sb.height() > 0.0 {
                    let is_small_icon = sb.width() * scale <= 128.0 && sb.height() * scale <= 128.0;
                    if !is_small_icon {
                        has_viewport_culled_path = true;
                        let local_rect = Rect::new(
                            sb.x0 as f32,
                            sb.y0 as f32,
                            sb.width() as f32,
                            sb.height() as f32,
                        );
                        if let Some(p) =
                            oxreact_paint::project_bounds(local_rect, matrices[space as usize])
                            && (p.max_x() < -2.0
                                || p.max_y() < -2.0
                                || p.origin.x > css_w + 2.0
                                || p.origin.y > css_h + 2.0)
                        {
                            continue;
                        }
                    }
                }
            }
            raw_jobs.push((index, Source::Item(path), space));
        }
        let limit = device.limits().max_texture_dimension_2d;
        let mut jobs: Vec<_> = raw_jobs
            .into_iter()
            .filter_map(|(index, source, space)| {
                let bounds = source.bounds();
                if bounds.width() <= 0.0 || bounds.height() <= 0.0 || !bounds.is_finite() {
                    return None;
                }
                let aligned = path_pixel_grid(matrices[space as usize], scale);
                let allowed = f64::from(limit - 4);
                let grid = aligned.filter(|grid| {
                    let device_bounds = grid.transform_rect_bbox(bounds);
                    device_bounds.width().max(device_bounds.height()) <= allowed
                });
                let pixel_grid = grid.unwrap_or_else(|| {
                    let scale = scale.min(allowed / bounds.width().max(bounds.height()));
                    Affine::scale(scale)
                });
                let raster = pixel_grid.transform_rect_bbox(bounds);
                let origin = Vec2::new(raster.x0.floor() - 1.0, raster.y0.floor() - 1.0);
                let size = [
                    (raster.x1.ceil() + 1.0 - origin.x) as u32,
                    (raster.y1.ceil() + 1.0 - origin.y) as u32,
                ];
                let bounds = pixel_grid
                    .inverse()
                    .transform_rect_bbox(vello::kurbo::Rect::new(
                        origin.x,
                        origin.y,
                        origin.x + f64::from(size[0]),
                        origin.y + f64::from(size[1]),
                    ));
                Some(Job {
                    source,
                    index,
                    bounds,
                    size,
                    pixel_grid,
                    origin,
                    aligned: grid.is_some(),
                })
            })
            .collect();
        let mut store_fast = |cache: &mut PathCache, paths: &Arc<Paths>| {
            if has_viewport_culled_path {
                return;
            }
            used_spaces.sort_unstable();
            used_spaces.dedup();
            let space_grids = used_spaces
                .iter()
                .filter_map(|&sp| matrices.get(sp as usize).map(|&m| (sp, matrix_grid_bits(m))))
                .collect();
            cache.last_frame = Some(FastFramePaths {
                display_list: Arc::clone(&frame.display_list),
                clips: Arc::clone(&frame.property_trees.clips),
                scale_bits: scale.to_bits(),
                effect_invisible: effect_invisible.clone(),
                space_grids,
                paths: Arc::clone(paths),
            });
        };
        if jobs.is_empty() {
            let paths = Arc::new(paths);
            store_fast(cache, &paths);
            return Ok(paths);
        }
        jobs.sort_by_key(|job| std::cmp::Reverse(job.size[0].max(job.size[1])));

        let mut side = jobs[0].size[0]
            .max(jobs[0].size[1])
            .max(32)
            .next_power_of_two()
            .min(limit);
        let placements = loop {
            let mut allocator = SimpleAtlasAllocator::new(size2(side as i32, side as i32));
            let placements: Option<Vec<_>> = jobs
                .iter()
                .map(|job| allocator.allocate(size2(job.size[0] as i32, job.size[1] as i32)))
                .collect();
            if let Some(placements) = placements {
                break placements;
            }
            if side == limit {
                return Err("frame paths exceed the Vello atlas extent".into());
            }
            side = (side * 2).min(limit);
        };
        let width = placements
            .iter()
            .map(|rect| rect.max.x as u32)
            .max()
            .unwrap();
        let height = placements
            .iter()
            .map(|rect| rect.max.y as u32)
            .max()
            .unwrap();
        if super::gpu_trace_enabled() {
            eprintln!(
                "oxreact-gpu-trace paths jobs={} atlas={}x{}",
                jobs.len(),
                width,
                height
            );
        }
        let hash = hash_jobs(
            width,
            height,
            paths.clips.len(),
            paths.items.len(),
            &jobs,
        );
        if let Some(cached) = cache.get(hash) {
            if super::gpu_trace_enabled() {
                eprintln!("oxreact-gpu-trace paths.cache_hit hash=0x{hash:x}");
            }
            let hit = Arc::new(Self {
                view: cached.view.clone(),
                clips: cached.clips.clone(),
                items: cached.items.clone(),
            });
            store_fast(cache, &hit);
            return Ok(hit);
        }
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oxreact Vello path atlas"),
            size: extent(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        paths.view = atlas.create_view(&Default::default());
        let mut scene = vello::Scene::new();
        for (job, placement) in jobs.into_iter().zip(placements) {
            let origin = placement.min;
            let bounds = job.bounds;
            let matrix = Affine::translate((
                f64::from(origin.x) - job.origin.x,
                f64::from(origin.y) - job.origin.y,
            )) * job.pixel_grid;
            job.source.draw(&mut scene, matrix);
            let sprite = Some(Sprite {
                bounds: Rect::new(
                    bounds.x0 as f32,
                    bounds.y0 as f32,
                    bounds.width() as f32,
                    bounds.height() as f32,
                ),
                texels: [origin.x as u32, origin.y as u32, job.size[0], job.size[1]],
                aligned: job.aligned,
            });
            match job.source {
                Source::Clip(..) => paths.clips[job.index] = sprite,
                Source::Item(..) => paths.items[job.index] = sprite,
            }
        }
        if !renderer.has_vello() {
            let _pipelines = crate::StartupSpan::new("vello-paths-pipelines");
            renderer.vello_mut()?;
        }
        renderer.vello_mut()?.render_to_texture(
            device,
            queue,
            &scene,
            &paths.view,
            &vello::RenderParams {
                base_color: Color::TRANSPARENT,
                width,
                height,
                antialiasing_method: vello::AaConfig::Area,
            },
        )?;
        if super::gpu_trace_enabled() {
            let t = std::time::Instant::now();
            device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(10)),
            })?;
            eprintln!(
                "oxreact-gpu-trace paths.gpu_done elapsed_ms={:.2}",
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        cache.insert(CachedPaths {
            hash,
            bytes: u64::from(width) * u64::from(height) * 4,
            view: paths.view.clone(),
            clips: paths.clips.clone(),
            items: paths.items.clone(),
        });
        let paths = Arc::new(paths);
        store_fast(cache, &paths);
        Ok(paths)
    }
}

/// Rasterize axis-aligned paths on the root device grid. Integer world
/// translations affect only placement, so the atlas needs the phase alone.
fn path_pixel_grid(world: Matrix, scale: f64) -> Option<Affine> {
    let w = f64::from(world[3][3]);
    if world[0][1] != 0.0
        || world[1][0] != 0.0
        || world[0][3] != 0.0
        || world[1][3] != 0.0
        || w <= 0.0
        || world[0][0] <= 0.0
        || world[1][1] <= 0.0
    {
        return None;
    }
    let scale = scale / w;
    let grid = Affine::scale_non_uniform(
        f64::from(world[0][0]) * scale,
        f64::from(world[1][1]) * scale,
    );
    grid.is_finite().then_some(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_grid_bits_ignores_translation_and_detects_scale_or_rotation() {
        let base: Matrix = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut translated = base;
        translated[3][0] = 42.5;
        translated[3][1] = -318.25;
        assert_eq!(matrix_grid_bits(base), matrix_grid_bits(translated));

        let mut scaled = base;
        scaled[0][0] = 1.25;
        assert_ne!(matrix_grid_bits(base), matrix_grid_bits(scaled));

        let mut rotated = base;
        rotated[0][1] = 0.5;
        assert_ne!(matrix_grid_bits(base), matrix_grid_bits(rotated));
    }
}
