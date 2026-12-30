// SPDX-License-Identifier: MIT

mod atlas;
mod background;
mod color;
mod debug;
mod depth;
mod effects;
mod instances;
mod overdraw;
mod paths;
mod resources;
mod tiles;

use std::{
    collections::HashSet,
    fmt,
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

pub(super) fn gpu_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OXREACT_GPU_TRACE").as_deref() == Ok("1"))
}

use oxreact_paint::{
    ClipId, ClipNode, ClipShape, CommittedFrame, DRAG_IMAGE_ALPHA, DragOverlay, EffectId,
    EffectNode, ImageSource, Matrix, Primitive, world_transforms,
};
use oxreact_types::{
    NodeId,
    fragment::{BlendMode, FragmentId},
    render::{DebugOverlays, FrameId, ResourceMessage, ResourceSeq, Viewport},
};
use wgpu::util::DeviceExt;

use self::{
    effects::{Effects, Params, TargetPool},
    instances::{
        Batch, ClipPrep, Instance, Masks, PipelineKind, Prepared, RasterTransform, inflate,
        instance_pixel_bounds, item_inlined_opacity_eligible, needs_isolation, prepare_clips, rect,
    },
    paths::Paths,
    resources::Resources,
    tiles::{PixelRect, TEXTURE_BUDGET, TileCache, Update, intersection},
};
use crate::{
    AdapterPreference, BackendKind, Error, FailureStage, GpuSelectionConfig, GraphicsError,
    SCENE_FORMAT, connect, extent, readback_region, readback_rgba, select_headless_renderer,
    validate_extent,
};

/// GPU renderer for a committed static document and its ordered resources.
pub struct StaticRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    supports_view_formats: bool,
    raster: Raster,
    effects: Effects,
    resources: Resources,
    placeholder: wgpu::TextureView,
    canvas: oxreact_canvas::Renderer,
    warned_3d: HashSet<FragmentId>,
    tiles: Option<TileCache>,
    tile_stats: TileStats,
    drag_cache: Option<CachedDragImage>,
    /// The tiles the last cached render re-rastered or shifted.
    debug_tiles: Vec<(PixelRect, debug::TileMark)>,
    /// Built on first use by the overdraw overlay and dropped when it is off.
    overdraw: Option<overdraw::Overdraw>,
    atlas_view: Option<atlas::AtlasView>,
    in_flight: Option<wgpu::SubmissionIndex>,
    cached_paths: paths::PathCache,
    cached_ramps: instances::RampCache,
    frame_buffers: [Option<RasterFrameBuffers>; 2],
    scene_targets: [Option<([u32; 2], Target)>; 2],
    target_pools: [TargetPool; 2],
    scene_slot: usize,
    video_blit: VideoBlit,
    last_full: Option<LastFullRender>,
    opacity_patch: Option<OpacityPatchCache>,
}

struct LastFullRender {
    frame: CommittedFrame,
    video_epoch: u64,
}

struct OpacityPatchCache {
    video_epoch: u64,
    base_frame: CommittedFrame,
    patched_effects: Vec<EffectId>,
    dirty_rect: PixelRect,
    scene: Target,
    bg_patch: Target,
    patch_work: Target,
    base_instances: Vec<Instance>,
    instance_effect_slots: Vec<usize>,
    batches: Vec<Batch>,
    instances_buf: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    textures: Vec<wgpu::BindGroup>,
    last_quantized: Vec<u16>,
}

struct PatchBinding {
    instances_buf: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    textures: Vec<wgpu::BindGroup>,
}

struct RasterFrameBuffers {
    uniform_buf: wgpu::Buffer,
    transforms_buf: wgpu::Buffer,
    clips_buf: wgpu::Buffer,
    instances_buf: wgpu::Buffer,
    path_view: wgpu::TextureView,
    bindings: wgpu::BindGroup,
}

fn quantize_opacity(opacity: f32) -> u16 {
    (opacity.clamp(0.0, 1.0) * 255.0).round() as u16
}

fn same_non_effect_state(prev: &CommittedFrame, next: &CommittedFrame) -> bool {
    prev.frame.resource_updates == next.frame.resource_updates
        && prev.viewport == next.viewport
        && prev.drag_overlay.is_none()
        && next.drag_overlay.is_none()
        && prev.debug.is_none()
        && next.debug.is_none()
        && prev.frame.overlay_items.as_ref().is_none_or(|v| v.is_empty())
        && next.frame.overlay_items.as_ref().is_none_or(|v| v.is_empty())
        && Arc::ptr_eq(&prev.frame.display_list, &next.frame.display_list)
        && Arc::ptr_eq(
            &prev.frame.property_trees.transforms,
            &next.frame.property_trees.transforms,
        )
        && Arc::ptr_eq(&prev.frame.property_trees.clips, &next.frame.property_trees.clips)
        && prev.frame.property_trees.scrolls == next.frame.property_trees.scrolls
        && prev.frame.property_trees.effects.len() == next.frame.property_trees.effects.len()
}

fn effect_differs_only_in_opacity(a: &EffectNode, b: &EffectNode) -> bool {
    a.parent == b.parent
        && a.bounds == b.bounds
        && a.space == b.space
        && a.clip == b.clip
        && a.filters == b.filters
        && a.backdrop == b.backdrop
        && a.blend == b.blend
        && a.isolated == b.isolated
        && a.opacity.to_bits() != b.opacity.to_bits()
}

fn diff_opacity_only_effects(prev: &CommittedFrame, next: &CommittedFrame) -> Option<Vec<EffectId>> {
    if !same_non_effect_state(prev, next) {
        return None;
    }
    let mut patched = Vec::new();
    for (i, (a, b)) in prev
        .frame
        .property_trees
        .effects
        .iter()
        .zip(next.frame.property_trees.effects.iter())
        .enumerate()
    {
        if a == b {
            continue;
        }
        if i == 0 || !effect_differs_only_in_opacity(a, b) {
            return None;
        }
        patched.push(EffectId(i as u32));
    }
    (!patched.is_empty()).then_some(patched)
}

fn clone_frame_with_opacities(
    frame: &CommittedFrame,
    patched: &[EffectId],
    opacities: &[f32],
) -> CommittedFrame {
    let mut cloned = frame.clone();
    let mut effects: Vec<EffectNode> = cloned.frame.property_trees.effects.to_vec();
    for (&eff, &op) in patched.iter().zip(opacities) {
        effects[eff.0 as usize].opacity = op;
    }
    cloned.frame.property_trees.effects = Arc::from(effects);
    cloned
}

struct VideoBlit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params_buf: wgpu::Buffer,
    cached_bind_groups: [Option<(wgpu::Texture, wgpu::BindGroup)>; 2],
    next_cache_slot: usize,
}

impl VideoBlit {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oxreact video blit bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oxreact video blit pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oxreact video blit shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/video_blit.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oxreact video blit pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oxreact video blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oxreact video blit params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            sampler,
            params_buf,
            cached_bind_groups: [None, None],
            next_cache_slot: 0,
        }
    }

    fn clear_cache(&mut self) {
        self.cached_bind_groups = [None, None];
        self.next_cache_slot = 0;
    }

    fn bind_group_for(
        &mut self,
        device: &wgpu::Device,
        texture: &wgpu::Texture,
        view: &wgpu::TextureView,
    ) -> &wgpu::BindGroup {
        if let Some(pos) = self
            .cached_bind_groups
            .iter()
            .position(|entry| entry.as_ref().is_some_and(|(tex, _)| tex == texture))
        {
            return &self.cached_bind_groups[pos].as_ref().unwrap().1;
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oxreact video blit bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let slot = self.next_cache_slot;
        self.next_cache_slot ^= 1;
        self.cached_bind_groups[slot] = Some((texture.clone(), bg));
        &self.cached_bind_groups[slot].as_ref().unwrap().1
    }
}

fn is_pure_translation_2d_mat(world: Matrix) -> bool {
    world[0] == [1.0, 0.0, 0.0, 0.0]
        && world[1] == [0.0, 1.0, 0.0, 0.0]
        && world[3][3] == 1.0
}

fn clip_covers_viewport(
    clips: &[ClipNode],
    matrices: &[Matrix],
    mut clip_id: ClipId,
    scale: f64,
    width: u32,
    height: u32,
) -> bool {
    let fw = f64::from(width);
    let fh = f64::from(height);
    let mut visited = 0usize;
    while clip_id.0 != 0 && visited < clips.len() {
        visited += 1;
        let Some(node) = clips.get(clip_id.0 as usize) else {
            return false;
        };
        if let Some(shape) = &node.shape {
            let Some(&world) = matrices.get(node.space.0 as usize) else {
                return false;
            };
            if !is_pure_translation_2d_mat(world) {
                return false;
            }
            let tx = f64::from(world[3][0]);
            let ty = f64::from(world[3][1]);
            let snap = |v: f32, t: f64| ((f64::from(v) + t) * scale + 0.5).floor();
            match shape {
                ClipShape::Rect(r) => {
                    if snap(r.origin.x, tx) > 0.0
                        || snap(r.origin.y, ty) > 0.0
                        || snap(r.max_x(), tx) < fw
                        || snap(r.max_y(), ty) < fh
                    {
                        return false;
                    }
                }
                ClipShape::RoundedRect(rr) => {
                    if rr.radii.iter().any(|rad| rad.width > 0.0 || rad.height > 0.0) {
                        return false;
                    }
                    let r = rr.rect;
                    if snap(r.origin.x, tx) > 0.0
                        || snap(r.origin.y, ty) > 0.0
                        || snap(r.max_x(), tx) < fw
                        || snap(r.max_y(), ty) < fh
                    {
                        return false;
                    }
                }
                ClipShape::AxisAligned { rect, axes } => {
                    if axes[0] && (snap(rect.origin.x, tx) > 0.0 || snap(rect.max_x(), tx) < fw) {
                        return false;
                    }
                    if axes[1] && (snap(rect.origin.y, ty) > 0.0 || snap(rect.max_y(), ty) < fh) {
                        return false;
                    }
                }
                ClipShape::Path(..) => return false,
            }
        }
        clip_id = node.parent;
    }
    true
}

struct CachedDragImage {
    id: u64,
    scale_bits: u64,
    size: [u32; 2],
    target: Target,
}

pub use tiles::TileStats;

/// How much memory [`StaticRenderer::trim`] gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// The retained tile cache and the drag image: each is a viewport of
    /// targets, rebuilt by the next frame that draws.
    Tiles,
    /// The tiles, and also Vello with the buffers it pools, which the next
    /// path or canvas draw builds again (a pipeline compile, so a hitch).
    All,
}

/// A tightly packed top-down snapshot of the canvas's straight RGBA8 bitmap.
#[derive(Debug)]
pub struct CanvasPixels {
    pub size: [u32; 2],
    pub rgba: Vec<u8>,
}

impl fmt::Debug for StaticRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticRenderer")
            .field("adapter", &self.adapter_info.name)
            .field("resource_watermark", &self.resources.watermark())
            .finish_non_exhaustive()
    }
}

impl StaticRenderer {
    pub async fn headless() -> Result<Self, Error> {
        Self::headless_on(AdapterPreference::Auto).await
    }

    pub async fn headless_on(preference: AdapterPreference) -> Result<Self, Error> {
        let config = crate::resolve_selection_config(preference)?;
        Self::headless_with(config).await.map_err(Into::into)
    }

    pub async fn headless_with(config: GpuSelectionConfig) -> Result<Self, GraphicsError> {
        select_headless_renderer(config).await
    }

    /// Use an adapter selected for the eventual surface, or the headless adapter.
    pub async fn new(adapter: &wgpu::Adapter) -> Result<Self, Error> {
        let device_start = crate::StartupSpan::new("device");
        let (device, queue) = connect(adapter).await?;
        drop(device_start);
        Ok(Self::with_device(adapter, device, queue))
    }

    pub(crate) fn with_validated_device(
        adapter: &wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        validate_vello: bool,
    ) -> Result<Self, (FailureStage, String)> {
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let mut renderer = Self::with_device(adapter, device.clone(), queue);
        if validate_vello {
            let _vello_span = crate::StartupSpan::new("vello-validate");
            match vello::Renderer::new(&device, oxreact_canvas::vello_options(&device)) {
                Ok(vello) => renderer.canvas.install_vello(vello),
                Err(error) => {
                    let _ = pollster::block_on(int_scope.pop());
                    let _ = pollster::block_on(val_scope.pop());
                    return Err((
                        FailureStage::Pipeline,
                        format!("Vello renderer initialization failed: {error}"),
                    ));
                }
            }
        }
        if let Some(error) = pollster::block_on(int_scope.pop()) {
            let _ = pollster::block_on(val_scope.pop());
            return Err((
                FailureStage::Pipeline,
                format!("GPU internal error: {error}"),
            ));
        }
        if let Some(error) = pollster::block_on(val_scope.pop()) {
            return Err((
                FailureStage::Pipeline,
                format!("GPU validation error: {error}"),
            ));
        }
        Ok(renderer)
    }

    pub(crate) fn with_device(
        adapter: &wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let placeholder =
            resources::texture(&device, [1, 1], SCENE_FORMAT).create_view(&Default::default());
        let pipelines = crate::StartupSpan::new("static-pipelines");
        let raster = Raster::new(&device);
        let effects = Effects::new(&device);
        drop(pipelines);
        let _atlas = crate::StartupSpan::new("atlas-init");
        let supports_view_formats = crate::adapter_supports_view_formats(adapter);
        let canvas = oxreact_canvas::Renderer::lazy(&device, &queue);
        let video_blit = VideoBlit::new(&device);
        Self {
            raster,
            effects,
            resources: Resources::new(&device),
            device,
            queue,
            adapter_info: adapter.get_info(),
            supports_view_formats,
            placeholder,
            canvas,
            warned_3d: HashSet::new(),
            tiles: None,
            tile_stats: TileStats::default(),
            drag_cache: None,
            debug_tiles: Vec::new(),
            overdraw: None,
            atlas_view: None,
            in_flight: None,
            cached_paths: paths::PathCache::default(),
            cached_ramps: instances::RampCache::default(),
            frame_buffers: [None, None],
            scene_targets: [None, None],
            target_pools: [TargetPool::default(), TargetPool::default()],
            scene_slot: 0,
            video_blit,
            last_full: None,
            opacity_patch: None,
        }
    }

    /// Give memory back while the window shows nothing new. Nothing visible
    /// or retained by the document is lost: bitmaps, atlases and canvas
    /// textures stay, and the next frame redraws what was dropped.
    pub fn trim(&mut self, level: Trim) {
        let before = crate::startup::enabled().then(|| self.allocated_bytes());
        self.tiles = None;
        self.tile_stats = TileStats::default();
        self.drag_cache = None;
        self.scene_targets = [None, None];
        for pool in &mut self.target_pools {
            pool.clear();
        }
        self.scene_slot = 0;
        self.video_blit.clear_cache();
        self.last_full = None;
        self.opacity_patch = None;
        self.cached_ramps.clear();
        self.frame_buffers = [None, None];
        if level == Trim::All {
            self.release_vello();
        }
        // wgpu keeps a dropped resource until it sees the submissions that
        // used it finish, on a later submit or poll, and an idle window makes
        // neither. A failed wait only leaves the memory for that later work.
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(self.submission_timeout()),
        });
        if let Some(before) = before {
            eprintln!(
                "oxreact-trim {level:?} allocator {:?} -> {:?}",
                before,
                self.allocated_bytes()
            );
        }
    }

    fn allocated_bytes(&self) -> Option<(u64, u64)> {
        self.device
            .generate_allocator_report()
            .map(|report| (report.total_allocated_bytes, report.total_reserved_bytes))
    }

    /// Whether the window's Vello renderer, with the working buffers it pools,
    /// currently exists.
    pub fn has_vello(&self) -> bool {
        self.canvas.has_vello()
    }

    /// Drop the window's Vello renderer and its buffers. The next vector path
    /// or canvas draw builds a new one; resource bitmaps are untouched.
    pub fn release_vello(&mut self) {
        self.cached_paths.clear();
        self.canvas.release_vello();
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_info.name
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    pub fn backend(&self) -> Option<BackendKind> {
        BackendKind::from_wgpu(self.adapter_info.backend)
    }

    /// Maximum wait for a GPU submission on the selected adapter.
    pub fn submission_timeout(&self) -> Duration {
        crate::submission_timeout(self.adapter_info.device_type)
    }

    /// Live RGBA canvas backing textures, excluding host copies and temporary render targets.
    pub fn canvas_texture_bytes(&self) -> u64 {
        self.resources.canvas_bytes
    }

    pub fn applied_resources(&self) -> ResourceSeq {
        self.resources.watermark()
    }

    /// Upload the available ordered queue prefix independently of frame delivery.
    pub fn drain_resources(
        &mut self,
        receiver: &mpsc::Receiver<ResourceMessage>,
    ) -> Result<ResourceSeq, Error> {
        self.resources.drain(
            &self.device,
            &self.queue,
            &self.effects,
            &mut self.canvas,
            receiver,
        )
    }

    pub fn apply_resources(
        &mut self,
        messages: impl IntoIterator<Item = ResourceMessage>,
    ) -> Result<ResourceSeq, Error> {
        self.resources.apply(
            &self.device,
            &self.queue,
            &self.effects,
            &mut self.canvas,
            messages,
            false,
        )
    }

    /// Apply a complete frame prefix. Adjacent writes to one canvas can
    /// share playback because no readback or frame needs an interior prefix.
    pub fn apply_frame_resources(
        &mut self,
        messages: impl IntoIterator<Item = ResourceMessage>,
    ) -> Result<ResourceSeq, Error> {
        self.resources.apply(
            &self.device,
            &self.queue,
            &self.effects,
            &mut self.canvas,
            messages,
            true,
        )
    }

    /// Canvas contexts lost since the last delivery to this window.
    pub fn take_lost_canvases(&mut self) -> Vec<oxreact_types::DocumentNode> {
        self.resources.lost_canvases.take().into_iter().collect()
    }

    /// Read a canvas at an already applied resource prefix. A rectangle may
    /// extend outside the bitmap, where its pixels are transparent black.
    pub fn read_canvas(
        &self,
        id: NodeId,
        prefix: ResourceSeq,
        region: Option<([i32; 2], [u32; 2])>,
    ) -> Result<CanvasPixels, Error> {
        self.read_document_canvas(oxreact_types::DocumentId::ROOT, id, prefix, region)
    }

    pub fn read_document_canvas(
        &self,
        document: oxreact_types::DocumentId,
        id: NodeId,
        prefix: ResourceSeq,
        region: Option<([i32; 2], [u32; 2])>,
    ) -> Result<CanvasPixels, Error> {
        self.resources.verify_prefix(prefix)?;
        use oxreact_canvas::Bitmap;
        let bitmap = self.resources.canvas(document, id, prefix);
        let bounds = bitmap.map_or([0, 0], Bitmap::size);
        let (origin, size) = region.unwrap_or(([0, 0], bounds));
        let clipped = [0, 1].map(|axis| {
            let start = i64::from(origin[axis]);
            let end = start + i64::from(size[axis]);
            let low = start.max(0);
            let high = end.min(i64::from(bounds[axis]));
            (low as u32, (high - low).max(0) as u32)
        });
        let [(x, width), (y, height)] = clipped;
        let mut rgba = match bitmap.filter(|_| width != 0 && height != 0) {
            Some(Bitmap::Resident(texture)) => {
                readback_region(&self.device, &self.queue, texture, [x, y], [width, height])?
            }
            Some(Bitmap::Spilled(image)) => {
                let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
                for row in y..y + height {
                    let start = (row as usize * bounds[0] as usize + x as usize) * 4;
                    pixels.extend_from_slice(&image.data.data()[start..start + width as usize * 4]);
                }
                pixels
            }
            Some(Bitmap::Blank(_)) => vec![0; width as usize * height as usize * 4],
            None => Vec::new(),
        };
        if [width, height] != size {
            let len = (size[0] as usize)
                .checked_mul(size[1] as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or("canvas readback size overflow")?;
            let mut padded = Vec::new();
            padded.try_reserve_exact(len)?;
            padded.resize(len, 0);
            if !rgba.is_empty() {
                let left = (i64::from(x) - i64::from(origin[0])) as usize;
                let top = (i64::from(y) - i64::from(origin[1])) as usize;
                let stride = size[0] as usize * 4;
                for (row, source) in rgba.chunks_exact(width as usize * 4).enumerate() {
                    let offset = (top + row) * stride + left * 4;
                    padded[offset..offset + source.len()].copy_from_slice(source);
                }
            }
            rgba = padded;
        }
        Ok(CanvasPixels { size, rgba })
    }

    /// Drop resources freed by the oldest prefix that can still be presented.
    /// The caller supplies that prefix after retiring earlier frame references.
    pub fn retire_resources(&mut self, oldest_frame: ResourceSeq) -> Result<(), Error> {
        self.resources
            .retire_before(&self.device, oldest_frame, self.in_flight.as_ref())
    }

    /// Render into an sRGB-encoded, premultiplied RGBA8 target.
    pub fn render(&mut self, frame: &CommittedFrame) -> Result<wgpu::Texture, Error> {
        let [width, height] = frame.viewport.device;
        let size = [width, height];
        let slot = self.scene_slot;
        let target = if let Some((cached_size, target)) = &self.scene_targets[slot]
            && *cached_size == size
        {
            target.clone()
        } else {
            let target = Target::scene(&self.device, size, self.supports_view_formats);
            self.scene_targets[slot] = Some((size, target.clone()));
            target
        };
        let mut pool = std::mem::take(&mut self.target_pools[slot]);
        pool.reset();
        let mut frame_bufs = self.frame_buffers[slot].take();
        self.scene_slot ^= 1;
        let res = self.render_into_target(frame, &target, &mut pool, Some(&mut frame_bufs));
        self.frame_buffers[slot] = frame_bufs;
        self.target_pools[slot] = pool;
        res?;
        Ok(target.texture)
    }

    fn render_into_target(
        &mut self,
        frame: &CommittedFrame,
        target: &Target,
        pool: &mut TargetPool,
        frame_bufs: Option<&mut Option<RasterFrameBuffers>>,
    ) -> Result<(), Error> {
        let trace = gpu_trace_enabled();
        let [width, height] = frame.viewport.device;
        let scale = frame.viewport.scale as f32;
        if trace {
            let effects = &frame.frame.property_trees.effects;
            let backdrops = effects.iter().filter(|e| !e.backdrop.is_empty()).count();
            let filters = effects.iter().filter(|e| !e.filters.is_empty()).count();
            eprintln!(
                "oxreact-gpu-trace render start frame={} size={}x{} scale={} items={} effects={} backdrops={} filters={}",
                frame.id.0,
                width,
                height,
                scale,
                frame.frame.display_list.len(),
                effects.len(),
                backdrops,
                filters
            );
        }
        let data = self.prepare(frame)?;
        let overlay = self.prepare_drag_overlay(frame)?;
        let size = [width, height];
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if data.instances.is_empty() || data.batches.is_empty() {
            drop(target.pass(&mut encoder, wgpu::LoadOp::Clear(wgpu::Color::WHITE)));
        } else {
            let raster = if let Some(slot_cache) = frame_bufs {
                self.wait_in_flight()?;
                self.raster.bind_reused(
                    &self.device,
                    &self.queue,
                    slot_cache,
                    &data,
                    [0, 0, width, height],
                    scale,
                )?
            } else {
                self.raster
                    .bind(&self.device, &data, &[[0, 0, width, height]], scale)?
            };
            let mut passes = Passes {
                device: &self.device,
                encoder: &mut encoder,
                pool,
                raster,
                effects: &self.effects,
                nodes: &frame.frame.property_trees.effects,
                masks: &data.masks,
                size,
                scale,
                main_passes: 0,
            };
            let t_group = trace.then(Instant::now);
            if trace {
                eprintln!(
                    "oxreact-gpu-trace passes.group start frame={} instances={} batches={}",
                    frame.id.0,
                    data.instances.len(),
                    data.batches.len()
                );
            }
            passes.group_with_load(
                EffectId(0),
                target,
                &data.batches,
                wgpu::LoadOp::Clear(wgpu::Color::WHITE),
            );
            if let Some(t) = t_group {
                eprintln!(
                    "oxreact-gpu-trace passes.group end frame={} elapsed_ms={:.2}",
                    frame.id.0,
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
            if trace {
                let mut counts = [(0usize, 0usize); 17];
                for batch in &data.batches {
                    let idx = pipeline_index(batch.pipeline);
                    counts[idx].0 += 1;
                    counts[idx].1 += batch.indices.len();
                }
                let summary: Vec<String> = counts
                    .iter()
                    .enumerate()
                    .filter(|(_, (b, _))| *b > 0)
                    .map(|(i, (b, inst))| format!("{}:{b}/{inst}", PIPELINE_NAMES[i]))
                    .collect();
                eprintln!(
                    "oxreact-gpu-trace frame_stats frame={} main_passes={} pipelines={{{}}}",
                    frame.id.0,
                    passes.main_passes,
                    summary.join(", ")
                );
            }
        }
        if let Some((drag_target, origin, area)) = overlay {
            self.composite_drag_overlay(&mut encoder, target, &drag_target, origin, area);
        }
        self.draw_debug_overlays(&mut encoder, target, frame)?;
        let t_submit = trace.then(Instant::now);
        if trace {
            eprintln!("oxreact-gpu-trace submit_frame start frame={}", frame.id.0);
        }
        self.submit_frame(encoder)?;
        if let Some(t) = t_submit {
            eprintln!(
                "oxreact-gpu-trace submit_frame end frame={} elapsed_ms={:.2}",
                frame.id.0,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    /// Draws the developer overlays over `target`, which the caller then
    /// presents. Nothing is created when none is on.
    fn draw_debug_overlays(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &Target,
        frame: &CommittedFrame,
    ) -> Result<(), Error> {
        // The tile marks belong to one frame.
        let tiles = std::mem::take(&mut self.debug_tiles);
        let atlas_on = frame
            .debug
            .as_deref()
            .is_some_and(|view| view.mask.contains(DebugOverlays::ATLAS));
        let pages = if atlas_on {
            self.resources.atlas_pages()
        } else {
            self.atlas_view = None;
            Vec::new()
        };
        let panels = atlas::layout(&pages, frame.viewport.device, frame.viewport.scale as f32);
        let lists = debug::lists(frame, &tiles, &panels);
        let overdraw = frame
            .debug
            .as_deref()
            .is_some_and(|view| view.mask.contains(DebugOverlays::OVERDRAW));
        if !overdraw {
            self.overdraw = None;
        }
        if lists.is_empty() && !overdraw && panels.is_empty() {
            return Ok(());
        }
        let size = frame.viewport.device;
        let scale = frame.viewport.scale as f32;
        if !panels.is_empty() {
            let view = self
                .atlas_view
                .get_or_insert_with(|| atlas::AtlasView::new(&self.device));
            let thumbnails = Target::new(&self.device, size);
            drop(thumbnails.pass(encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)));
            view.draw(&self.device, encoder, &thumbnails, size, &pages, &panels);
            self.effects.draw_in(
                &self.device,
                encoder,
                target,
                [&thumbnails.view, &self.placeholder, &self.placeholder],
                Params::overlay(1.0, [0, 0]),
                true,
                None,
            );
        }
        if overdraw {
            let data = self.prepare(frame)?;
            if !data.instances.is_empty() {
                let overdraw = self
                    .overdraw
                    .get_or_insert_with(|| overdraw::Overdraw::new(&self.device, &self.raster));
                let raster =
                    self.raster
                        .bind(&self.device, &data, &[[0, 0, size[0], size[1]]], scale)?;
                let heat = overdraw.heat_map(&self.device, encoder, &raster, &data.batches, size);
                self.effects.draw_in(
                    &self.device,
                    encoder,
                    target,
                    [&heat.view, &self.placeholder, &self.placeholder],
                    Params::overlay(1.0, [0, 0]),
                    true,
                    None,
                );
            }
        }
        for list in &lists {
            let overlay = Target::new(&self.device, size);
            drop(overlay.pass(encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)));
            let data = self.prepare(list)?;
            if !data.instances.is_empty() {
                let mut pool = TargetPool::default();
                let raster =
                    self.raster
                        .bind(&self.device, &data, &[[0, 0, size[0], size[1]]], scale)?;
                let mut passes = Passes {
                    device: &self.device,
                    encoder,
                    pool: &mut pool,
                    raster,
                    effects: &self.effects,
                    nodes: &list.frame.property_trees.effects,
                    masks: &data.masks,
                    size,
                    scale,
                    main_passes: 0,
                };
                passes.group(EffectId(0), &overlay, &data.batches);
            }
            self.effects.draw_in(
                &self.device,
                encoder,
                target,
                [&overlay.view, &self.placeholder, &self.placeholder],
                Params::overlay(1.0, [0, 0]),
                true,
                None,
            );
        }
        Ok(())
    }

    fn prepare_drag_overlay(
        &mut self,
        frame: &CommittedFrame,
    ) -> Result<Option<(Target, [i32; 2], PixelRect)>, Error> {
        let Some(overlay) = &frame.drag_overlay else {
            self.drag_cache = None;
            return Ok(None);
        };
        let scale = frame.viewport.scale;
        let Some((target, drag_size)) = self.drag_image_target(overlay, scale)? else {
            return Ok(None);
        };
        let origin_css = overlay.origin();
        let origin = [
            (f64::from(origin_css.x) * scale).round() as i32,
            (f64::from(origin_css.y) * scale).round() as i32,
        ];
        let [vw, vh] = frame.viewport.device;
        let x0 = origin[0].clamp(0, vw as i32);
        let y0 = origin[1].clamp(0, vh as i32);
        let x1 = origin[0]
            .saturating_add(drag_size[0] as i32)
            .clamp(0, vw as i32);
        let y1 = origin[1]
            .saturating_add(drag_size[1] as i32)
            .clamp(0, vh as i32);
        if x1 <= x0 || y1 <= y0 {
            return Ok(None);
        }
        let area = [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32];
        Ok(Some((target, origin, area)))
    }

    fn drag_image_target(
        &mut self,
        overlay: &DragOverlay,
        scale: f64,
    ) -> Result<Option<(Target, [u32; 2])>, Error> {
        let width = (f64::from(overlay.image.size.width) * scale).ceil() as u32;
        let height = (f64::from(overlay.image.size.height) * scale).ceil() as u32;
        if width == 0 || height == 0 {
            return Ok(None);
        }
        let max = self.device.limits().max_texture_dimension_2d;
        let size = [width.min(max), height.min(max)];
        let scale_bits = scale.to_bits();
        if let Some(cached) = &self.drag_cache
            && cached.id == overlay.image.id
            && cached.scale_bits == scale_bits
            && cached.size == size
        {
            return Ok(Some((cached.target.clone(), cached.size)));
        }
        let drag_frame = CommittedFrame {
            id: FrameId(0),
            viewport: Viewport {
                css: overlay.image.size,
                device: size,
                scale,
                epoch: 0,
            },
            frame: overlay.image.frame.clone(),
            publication: None,
            drag_overlay: None,
            debug: None,
        };
        let data = self.prepare(&drag_frame)?;
        let target = Target::new(&self.device, size);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        drop(target.pass(&mut encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)));
        if !data.instances.is_empty() {
            let mut pool = TargetPool::default();
            let raster = self.raster.bind(
                &self.device,
                &data,
                &[[0, 0, size[0], size[1]]],
                scale as f32,
            )?;
            let mut passes = Passes {
                device: &self.device,
                encoder: &mut encoder,
                pool: &mut pool,
                raster,
                effects: &self.effects,
                nodes: &drag_frame.frame.property_trees.effects,
                masks: &data.masks,
                size,
                scale: scale as f32,
                main_passes: 0,
            };
            passes.group(EffectId(0), &target, &data.batches);
        }
        self.submit_frame(encoder)?;
        self.drag_cache = Some(CachedDragImage {
            id: overlay.image.id,
            scale_bits,
            size,
            target: target.clone(),
        });
        Ok(Some((target, size)))
    }

    fn composite_drag_overlay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &Target,
        drag_target: &Target,
        origin: [i32; 2],
        area: PixelRect,
    ) {
        self.effects.draw_in(
            &self.device,
            encoder,
            target,
            [&drag_target.view, &self.placeholder, &self.placeholder],
            Params::overlay(DRAG_IMAGE_ALPHA, origin),
            true,
            Some(area),
        );
    }

    fn wait_in_flight(&mut self) -> Result<(), Error> {
        if let Some(previous) = &self.in_flight {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(previous.clone()),
                timeout: Some(self.submission_timeout()),
            })?;
            self.in_flight = None;
        }
        Ok(())
    }

    /// Submit a frame once the previous frame's GPU work has finished, so at
    /// most one frame waits behind the one being encoded. Without this limit
    /// an adapter slower than the host's frame loop (WARP runs on the CPU)
    /// queues frame after frame, each holding its effect targets, until the
    /// device runs out of memory. If the wait fails, the previous frame stays
    /// in flight, so the next frame waits for it again.
    fn submit_frame(&mut self, encoder: wgpu::CommandEncoder) -> Result<(), Error> {
        if gpu_trace_enabled() {
            let t_prev = Instant::now();
            if let Some(previous) = &self.in_flight {
                self.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(previous.clone()),
                    timeout: Some(self.submission_timeout()),
                })?;
            }
            let poll_prev_ms = t_prev.elapsed().as_secs_f64() * 1000.0;
            let t_sub = Instant::now();
            let idx = self.queue.submit([encoder.finish()]);
            let submit_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
            let t_cur = Instant::now();
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(idx.clone()),
                timeout: Some(self.submission_timeout()),
            })?;
            let poll_cur_ms = t_cur.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "oxreact-gpu-trace submit_frame detail poll_prev_ms={poll_prev_ms:.2} submit_ms={submit_ms:.2} poll_cur_ms={poll_cur_ms:.2}"
            );
            self.in_flight = Some(idx);
            return Ok(());
        }
        if let Some(previous) = &self.in_flight {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(previous.clone()),
                timeout: Some(self.submission_timeout()),
            })?;
        }
        self.in_flight = Some(self.queue.submit([encoder.finish()]));
        Ok(())
    }

    fn validate_frame(&self, frame: &CommittedFrame) -> Result<(), Error> {
        let size = frame.viewport.device;
        let scale = frame.viewport.scale;
        validate_extent(&self.device, size)?;
        if !(scale as f32).is_finite() || (scale as f32) <= 0.0 {
            return Err("invalid device pixel ratio".into());
        }
        self.resources.verify_prefix(frame.frame.resource_updates)
    }

    pub fn tile_stats(&self) -> TileStats {
        self.tile_stats
    }

    pub fn set_video_registry(
        &mut self,
        registry: std::sync::Arc<oxreact_video::VideoSurfaceRegistry>,
    ) {
        #[cfg(target_os = "linux")]
        {
            let enable_dmabuf = self
                .device
                .features()
                .contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF)
                && std::env::var("OXREACT_VIDEO_NO_DMABUF").as_deref() != Ok("1");
            registry.set_dmabuf_enabled(enable_dmabuf);
        }
        self.video_blit.clear_cache();
        self.resources.set_video_registry(registry);
    }

    fn try_render_fullscreen_video(
        &mut self,
        frame: &CommittedFrame,
    ) -> Result<Option<wgpu::Texture>, Error> {
        if frame.drag_overlay.is_some()
            || frame.debug.is_some()
            || frame
                .frame
                .overlay_items
                .as_ref()
                .is_some_and(|items| !items.is_empty())
        {
            return Ok(None);
        }
        let [width, height] = frame.viewport.device;
        if width < 2 || height < 2 {
            return Ok(None);
        }
        let scale = frame.viewport.scale;
        let props = &frame.frame.property_trees;
        let effects = &props.effects;
        let clips = &props.clips;

        // Find the topmost visible display item; skip items inside opacity<=0 effect chains.
        let top = frame.frame.display_list.iter().rev().find(|item| {
            let mut cur = item.properties.effect;
            let mut visited = 0usize;
            while visited < effects.len() {
                visited += 1;
                let Some(node) = effects.get(cur.0 as usize) else {
                    return true;
                };
                if node.opacity <= 0.0 {
                    return false;
                }
                if cur.0 == 0 {
                    break;
                }
                cur = node.parent;
            }
            true
        });
        let Some(item) = top else {
            return Ok(None);
        };
        let Primitive::Image(image) = &item.primitive else {
            return Ok(None);
        };
        let ImageSource::Video { id } = image.source else {
            return Ok(None);
        };

        // Every effect node above the video must be an identity opaque pass.
        let mut cur = item.properties.effect;
        let mut visited = 0usize;
        while visited < effects.len() {
            visited += 1;
            let Some(node) = effects.get(cur.0 as usize) else {
                return Ok(None);
            };
            if node.opacity < 1.0
                || node.blend != BlendMode::Normal
                || !node.filters.is_empty()
                || !node.backdrop.is_empty()
            {
                return Ok(None);
            }
            if cur.0 == 0 {
                break;
            }
            cur = node.parent;
        }

        let matrices = world_transforms(props);
        let Some(&world) = matrices.get(item.properties.transform.0 as usize) else {
            return Ok(None);
        };
        if !is_pure_translation_2d_mat(world) {
            return Ok(None);
        }
        let tx = f64::from(world[3][0]);
        let ty = f64::from(world[3][1]);
        let x0 = ((f64::from(image.dst.origin.x) + tx) * scale + 0.5).floor();
        let y0 = ((f64::from(image.dst.origin.y) + ty) * scale + 0.5).floor();
        let x1 = ((f64::from(image.dst.max_x()) + tx) * scale + 0.5).floor();
        let y1 = ((f64::from(image.dst.max_y()) + ty) * scale + 0.5).floor();
        if x0 > 0.0 || y0 > 0.0 || x1 < f64::from(width) || y1 < f64::from(height) {
            return Ok(None);
        }
        if !clip_covers_viewport(clips, &matrices, item.properties.clip, scale, width, height) {
            return Ok(None);
        }
        let mut cur = item.properties.effect;
        let mut visited = 0usize;
        while visited < effects.len() {
            visited += 1;
            let Some(node) = effects.get(cur.0 as usize) else {
                return Ok(None);
            };
            if !clip_covers_viewport(clips, &matrices, node.clip, scale, width, height) {
                return Ok(None);
            }
            if cur.0 == 0 {
                break;
            }
            cur = node.parent;
        }

        self.resources
            .sync_video_target_size(item.document, id, [width, height]);
        let Some(placed) =
            self.resources
                .video_placement(&self.device, &self.queue, item.document, id)
        else {
            return Ok(None);
        };
        let size = [width, height];
        let slot = self.scene_slot;
        let target = if let Some((cached_size, target)) = &self.scene_targets[slot]
            && *cached_size == size
        {
            target.clone()
        } else {
            let target = Target::scene(&self.device, size, self.supports_view_formats);
            self.scene_targets[slot] = Some((size, target.clone()));
            target
        };
        self.scene_slot ^= 1;
        let exact = if placed.rect == [0, 0, width, height] {
            1.0f32
        } else {
            0.0f32
        };
        let params = [placed.rect[2] as f32, placed.rect[3] as f32, exact, 0.0f32];
        let bytes: [u8; 16] = [
            params[0].to_ne_bytes(),
            params[1].to_ne_bytes(),
            params[2].to_ne_bytes(),
            params[3].to_ne_bytes(),
        ]
        .concat()
        .try_into()
        .unwrap();
        self.queue.write_buffer(&self.video_blit.params_buf, 0, &bytes);
        let bg = self
            .video_blit
            .bind_group_for(&self.device, &placed.texture, &placed.view)
            .clone();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("oxreact video blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.video_blit.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.submit_frame(encoder)?;
        self.tile_stats = TileStats::default();
        Ok(Some(target.texture))
    }

    /// Update the retained 512-pixel tiles and the assembled scene. Effects that
    /// sample across tile edges use the full scene pass.
    pub fn render_cached(&mut self, frame: &CommittedFrame) -> Result<wgpu::Texture, Error> {
        self.render_cached_changed(frame).map(|(tex, _)| tex)
    }

    fn try_opacity_patch(
        &mut self,
        frame: &CommittedFrame,
        video_epoch: u64,
    ) -> Result<Option<(wgpu::Texture, bool)>, Error> {
        // Fast Hit Path: reuse existing OpacityPatchCache when only patched effect opacities vary.
        let hit_opacities = self.opacity_patch.as_ref().and_then(|cache| {
            if cache.video_epoch != video_epoch || !same_non_effect_state(&cache.base_frame, frame)
            {
                return None;
            }
            let base_effects = &cache.base_frame.frame.property_trees.effects;
            let next_effects = &frame.frame.property_trees.effects;
            for (i, (a, b)) in base_effects.iter().zip(next_effects.iter()).enumerate() {
                if a == b {
                    continue;
                }
                if !cache.patched_effects.contains(&EffectId(i as u32))
                    || !effect_differs_only_in_opacity(a, b)
                {
                    return None;
                }
            }
            Some(
                cache
                    .patched_effects
                    .iter()
                    .map(|eff| next_effects[eff.0 as usize].opacity)
                    .collect::<Vec<_>>(),
            )
        });
        if let Some(new_opacities) = hit_opacities {
            let quantized: Vec<u16> = new_opacities.iter().copied().map(quantize_opacity).collect();
            let same_quantized = self
                .opacity_patch
                .as_ref()
                .is_some_and(|c| c.last_quantized == quantized);
            if same_quantized {
                if gpu_trace_enabled() {
                    eprintln!("oxreact-gpu-trace opacity_patch skip frame={}", frame.id.0);
                }
                let tex = self.opacity_patch.as_ref().unwrap().scene.texture.clone();
                return Ok(Some((tex, false)));
            }
            let any_visible = new_opacities.iter().any(|&op| op > 0.0);
            if any_visible {
                self.wait_in_flight()?;
            }
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let tex = {
                let cache = self.opacity_patch.as_mut().unwrap();
                let [dx, dy, dw, dh] = cache.dirty_rect;
                if !any_visible {
                    encoder.copy_texture_to_texture(
                        cache.bg_patch.texture.as_image_copy(),
                        wgpu::TexelCopyTextureInfo {
                            texture: &cache.scene.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        extent(dw, dh),
                    );
                } else {
                    let updated: Vec<Instance> = cache
                        .base_instances
                        .iter()
                        .zip(&cache.instance_effect_slots)
                        .map(|(&inst, &slot)| inst.with_inlined_opacity(new_opacities[slot]))
                        .collect();
                    self.queue
                        .write_buffer(&cache.instances_buf, 0, bytemuck::cast_slice(&updated));
                    encoder.copy_texture_to_texture(
                        cache.bg_patch.texture.as_image_copy(),
                        cache.patch_work.texture.as_image_copy(),
                        extent(dw, dh),
                    );
                    {
                        let mut pass = cache.patch_work.pass(&mut encoder, wgpu::LoadOp::Load);
                        self.raster.draw_patch(
                            &mut pass,
                            &cache.bindings,
                            &cache.textures,
                            &cache.batches,
                            cache.dirty_rect,
                        );
                    }
                    encoder.copy_texture_to_texture(
                        cache.patch_work.texture.as_image_copy(),
                        wgpu::TexelCopyTextureInfo {
                            texture: &cache.scene.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        extent(dw, dh),
                    );
                }
                cache.last_quantized = quantized;
                cache.scene.texture.clone()
            };
            self.submit_frame(encoder)?;
            if gpu_trace_enabled() {
                eprintln!(
                    "oxreact-gpu-trace opacity_patch update frame={} visible={any_visible}",
                    frame.id.0
                );
            }
            return Ok(Some((tex, true)));
        }

        // Build Path: validate if this frame differs from `last_full` only in eligible leaf opacities.
        let patched = match &self.last_full {
            Some(last) if last.video_epoch == video_epoch => {
                diff_opacity_only_effects(&last.frame, frame)
            }
            _ => None,
        };
        let Some(patched) = patched else {
            return Ok(None);
        };
        let props = &frame.frame.property_trees;
        let list = &frame.frame.display_list;
        let [width, height] = frame.viewport.device;
        let scale = frame.viewport.scale;
        let scale_f = scale as f32;
        let effect_count = props.effects.len();

        let mut patched_set = vec![false; effect_count];
        let mut has_child = vec![false; effect_count];
        for (i, eff) in props.effects.iter().enumerate().skip(1) {
            let p = eff.parent.0 as usize;
            if p < effect_count {
                has_child[p] = true;
            }
            let _ = i;
        }
        let mut ancestors_of_patched = vec![false; effect_count];
        for &eff in &patched {
            let idx = eff.0 as usize;
            let node = &props.effects[idx];
            if has_child[idx]
                || !node.filters.is_empty()
                || !node.backdrop.is_empty()
                || node.blend != BlendMode::Normal
            {
                return Ok(None);
            }
            patched_set[idx] = true;
            let mut cur = node.parent;
            let mut visited = 0usize;
            while visited < effect_count {
                visited += 1;
                let ci = cur.0 as usize;
                let anc = &props.effects[ci];
                if anc.opacity < 1.0 || !anc.filters.is_empty() || anc.blend != BlendMode::Normal {
                    return Ok(None);
                }
                ancestors_of_patched[ci] = true;
                if cur == EffectId(0) {
                    break;
                }
                cur = anc.parent;
            }
        }

        let matrices = world_transforms(props);
        let ClipPrep {
            scissor,
            exact_scissor,
            single_rclip,
            ..
        } = prepare_clips(props, frame.viewport, &matrices, None);
        let isolated_clip: Vec<ClipId> = (0..effect_count)
            .map(|i| {
                let mut cur = EffectId(i as u32);
                while cur != EffectId(0) && !needs_isolation(&props.effects[cur.0 as usize]) {
                    cur = props.effects[cur.0 as usize].parent;
                }
                props.effects[cur.0 as usize].clip
            })
            .collect();
        let effect_invisible: Vec<bool> = (0..effect_count)
            .map(|i| {
                let mut cur = i;
                for _ in 0..effect_count {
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
        let effect_no_early_clip: Vec<bool> = (0..effect_count)
            .map(|i| {
                let mut cur = i;
                for _ in 0..effect_count {
                    let node = &props.effects[cur];
                    if !node.filters.is_empty() || node.blend != BlendMode::Normal {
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

        let mut effect_item_count = vec![0usize; effect_count];
        let mut effect_single_item = vec![None; effect_count];
        for (i, item) in list.iter().enumerate() {
            let e = item.properties.effect.0 as usize;
            effect_item_count[e] += 1;
            if effect_item_count[e] == 1 {
                effect_single_item[e] = Some(i);
            }
        }
        for &eff in &patched {
            let idx = eff.0 as usize;
            if effect_item_count[idx] != 1 {
                return Ok(None);
            }
            let item = &list[effect_single_item[idx].unwrap()];
            if !item_inlined_opacity_eligible(
                item,
                props,
                &props.effects[idx],
                &matrices,
                &exact_scissor,
                &single_rclip,
                &isolated_clip,
                false,
            ) {
                return Ok(None);
            }
        }

        let order = depth::paint_order(list, props, &matrices, &mut self.warned_3d);
        let mut dirty_union: Option<[u32; 4]> = None;
        let mut first_pos: Option<usize> = None;
        for (pos, &item_idx) in order.iter().enumerate() {
            let item = &list[item_idx];
            if !patched_set[item.properties.effect.0 as usize] {
                continue;
            }
            if first_pos.is_none() {
                first_pos = Some(pos);
            }
            let bounds = instance_pixel_bounds(
                rect(inflate(item.bounds, 1.0 / scale_f)),
                matrices[item.properties.transform.0 as usize],
                scale_f,
                scissor[item.properties.clip.0 as usize],
            );
            if let Some(b) = bounds {
                dirty_union = Some(dirty_union.map_or(b, |prev| {
                    let x0 = prev[0].min(b[0]);
                    let y0 = prev[1].min(b[1]);
                    let x1 = (prev[0] + prev[2]).max(b[0] + b[2]);
                    let y1 = (prev[1] + prev[3]).max(b[1] + b[3]);
                    [x0, y0, x1 - x0, y1 - y0]
                }));
            }
        }
        let Some(dirty_rect) = dirty_union else {
            return Ok(None);
        };
        if dirty_rect[2] == 0
            || dirty_rect[3] == 0
            || u64::from(dirty_rect[2]) * u64::from(dirty_rect[3])
                > (u64::from(width) * u64::from(height)) / 4
        {
            return Ok(None);
        }
        let first_pos = first_pos.unwrap();
        for &item_idx in &order[(first_pos + 1)..] {
            let other = &list[item_idx];
            let eff_idx = other.properties.effect.0 as usize;
            if patched_set[eff_idx] || effect_invisible[eff_idx] {
                continue;
            }
            if effect_no_early_clip[eff_idx] {
                return Ok(None);
            }
            if let Some(other_bounds) = instance_pixel_bounds(
                rect(inflate(other.bounds, 1.0 / scale_f)),
                matrices[other.properties.transform.0 as usize],
                scale_f,
                scissor[other.properties.clip.0 as usize],
            ) && intersection(other_bounds, dirty_rect).is_some()
            {
                return Ok(None);
            }
            let mut cur = other.properties.effect;
            let mut visited = 0usize;
            while cur != EffectId(0) && visited < effect_count {
                visited += 1;
                let ci = cur.0 as usize;
                let node = &props.effects[ci];
                if !ancestors_of_patched[ci] && !node.backdrop.is_empty() {
                    let Some(projected) = oxreact_paint::project_bounds(
                        inflate(node.bounds.rect, 1.0 / scale_f),
                        matrices[node.space.0 as usize],
                    ) else {
                        return Ok(None);
                    };
                    let x0 = (f64::from(projected.origin.x) * scale)
                        .floor()
                        .clamp(0.0, f64::from(width)) as u32;
                    let y0 = (f64::from(projected.origin.y) * scale)
                        .floor()
                        .clamp(0.0, f64::from(height)) as u32;
                    let x1 = (f64::from(projected.max_x()) * scale)
                        .ceil()
                        .clamp(0.0, f64::from(width)) as u32;
                    let y1 = (f64::from(projected.max_y()) * scale)
                        .ceil()
                        .clamp(0.0, f64::from(height)) as u32;
                    if x1 > x0
                        && y1 > y0
                        && intersection([x0, y0, x1 - x0, y1 - y0], dirty_rect).is_some()
                    {
                        return Ok(None);
                    }
                }
                cur = node.parent;
            }
        }

        let current_opacities: Vec<f32> = patched
            .iter()
            .map(|eff| props.effects[eff.0 as usize].opacity)
            .collect();
        let zeros = vec![0.0f32; patched.len()];
        let ones = vec![1.0f32; patched.len()];
        let hidden_frame = clone_frame_with_opacities(frame, &patched, &zeros);
        let opaque_frame = clone_frame_with_opacities(frame, &patched, &ones);

        let paths = Paths::prepare(
            &self.device,
            &self.queue,
            &mut self.canvas,
            &self.placeholder,
            &opaque_frame.frame,
            scale,
            opaque_frame.viewport.device,
            &matrices,
            &mut self.cached_paths,
        )?;
        let (patch_prep, instance_effect_slots) = Prepared::new_filtered(
            &self.device,
            &self.queue,
            &self.resources,
            &opaque_frame,
            (&paths, matrices),
            &self.placeholder,
            &mut self.warned_3d,
            Some(&patched),
            None,
        )?;
        if patch_prep.instances.is_empty() || patch_prep.batches.is_empty() {
            return Ok(None);
        }
        let initial_instances: Vec<Instance> = patch_prep
            .instances
            .iter()
            .zip(&instance_effect_slots)
            .map(|(&inst, &slot)| inst.with_inlined_opacity(current_opacities[slot]))
            .collect();
        let binding = self.raster.bind_patch(
            &self.device,
            &patch_prep,
            &initial_instances,
            dirty_rect,
            scale_f,
        )?;

        let [dx, dy, dw, dh] = dirty_rect;
        let scene = Target::scene(&self.device, [width, height], self.supports_view_formats);
        let bg_patch = Target::new(&self.device, [dw, dh]);
        let patch_work = Target::new(&self.device, [dw, dh]);
        let mut pool = TargetPool::default();
        self.render_into_target(&hidden_frame, &scene, &mut pool, None)?;

        let any_visible = current_opacities.iter().any(|&op| op > 0.0);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &scene.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            bg_patch.texture.as_image_copy(),
            extent(dw, dh),
        );
        if any_visible {
            encoder.copy_texture_to_texture(
                bg_patch.texture.as_image_copy(),
                patch_work.texture.as_image_copy(),
                extent(dw, dh),
            );
            {
                let mut pass = patch_work.pass(&mut encoder, wgpu::LoadOp::Load);
                self.raster.draw_patch(
                    &mut pass,
                    &binding.bindings,
                    &binding.textures,
                    &patch_prep.batches,
                    dirty_rect,
                );
            }
            encoder.copy_texture_to_texture(
                patch_work.texture.as_image_copy(),
                wgpu::TexelCopyTextureInfo {
                    texture: &scene.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                extent(dw, dh),
            );
        }
        self.submit_frame(encoder)?;
        let last_quantized: Vec<u16> = current_opacities
            .iter()
            .copied()
            .map(quantize_opacity)
            .collect();
        let tex = scene.texture.clone();
        self.opacity_patch = Some(OpacityPatchCache {
            video_epoch,
            base_frame: frame.clone(),
            patched_effects: patched,
            dirty_rect,
            scene,
            bg_patch,
            patch_work,
            base_instances: patch_prep.instances,
            instance_effect_slots,
            batches: patch_prep.batches,
            instances_buf: binding.instances_buf,
            bindings: binding.bindings,
            textures: binding.textures,
            last_quantized,
        });
        if gpu_trace_enabled() {
            eprintln!(
                "oxreact-gpu-trace opacity_patch build frame={} dirty={dirty_rect:?}",
                frame.id.0
            );
        }
        Ok(Some((tex, true)))
    }

    /// Update the retained 512-pixel tiles and the assembled scene, reporting
    /// whether any rendered pixels changed (false when an opacity-only patch
    /// quantized to the same 8-bit values already displayed).
    pub fn render_cached_changed(
        &mut self,
        frame: &CommittedFrame,
    ) -> Result<(wgpu::Texture, bool), Error> {
        let viewport = frame.viewport;
        self.validate_frame(frame)?;
        if let Some(texture) = self.try_render_fullscreen_video(frame)? {
            self.last_full = None;
            self.opacity_patch = None;
            return Ok((texture, true));
        }
        let [width, height] = viewport.device.map(u64::from);
        let cache_bytes = width * height * 8;
        if frame.frame.property_trees.effects.len() != 1
            || cache_bytes > TEXTURE_BUDGET.saturating_sub(self.resources.texture_bytes())
        {
            self.tiles = None;
            self.tile_stats = TileStats::default();
            let video_epoch = self.resources.video_epoch();
            if let Some(result) = self.try_opacity_patch(frame, video_epoch)? {
                return Ok(result);
            }
            self.opacity_patch = None;
            let texture = self.render(frame)?;
            self.last_full = Some(LastFullRender {
                frame: frame.clone(),
                video_epoch,
            });
            return Ok((texture, true));
        }
        self.last_full = None;
        self.opacity_patch = None;
        let mut cache = self
            .tiles
            .take()
            .filter(|cache| cache.viewport == viewport)
            .unwrap_or_else(|| TileCache::new(&self.device, viewport, self.supports_view_formats));
        let current_video_epoch = self.resources.video_epoch();
        let has_video = frame.frame.display_list.iter().any(|item| {
            matches!(
                &item.primitive,
                oxreact_paint::Primitive::Image(img)
                    if matches!(img.source, oxreact_paint::ImageSource::Video { .. })
            )
        });
        let video_changed = has_video && cache.video_epoch != current_video_epoch;
        let updates = cache.updates_with_video(frame, video_changed);
        self.debug_tiles = if frame
            .debug
            .as_deref()
            .is_some_and(|view| view.mask.contains(DebugOverlays::TILES))
        {
            cache
                .tiles
                .iter()
                .zip(&updates)
                .filter_map(|(tile, update)| match update {
                    Update::Keep => None,
                    Update::Rasterize => Some((tile.area, debug::TileMark::Rasterized)),
                    Update::Shift { .. } => Some((tile.area, debug::TileMark::Shifted)),
                })
                .collect()
        } else {
            Vec::new()
        };
        let areas: Vec<_> = cache
            .tiles
            .iter()
            .zip(&updates)
            .filter_map(|(tile, update)| (*update == Update::Rasterize).then_some(tile.area))
            .collect();
        let mut stats = TileStats {
            rasterized: areas.len(),
            ..TileStats::default()
        };
        if updates.iter().any(|update| *update != Update::Keep) {
            if areas.len() > cache.tiles.len() / 2 {
                for update in &updates {
                    match *update {
                        Update::Keep => stats.reused += 1,
                        Update::Shift { .. } => stats.shifted += 1,
                        Update::Rasterize => {}
                    }
                }
                let data = self.prepare(frame)?;
                let full = [0, 0, viewport.device[0], viewport.device[1]];
                let raster = (!data.instances.is_empty())
                    .then(|| {
                        self.raster
                            .bind(&self.device, &data, &[full], viewport.scale as f32)
                    })
                    .transpose()?;
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = cache
                        .scene
                        .pass(&mut encoder, wgpu::LoadOp::Clear(wgpu::Color::WHITE));
                    if let Some(raster) = &raster {
                        raster.draw(&mut pass, &data.batches, full, 0);
                    }
                }
                self.submit_frame(encoder)?;
            } else {
                let data = (!areas.is_empty())
                    .then(|| self.prepare(frame))
                    .transpose()?;
                let raster = data
                    .as_ref()
                    .filter(|data| !data.instances.is_empty())
                    .map(|data| {
                        self.raster
                            .bind(&self.device, data, &areas, viewport.scale as f32)
                    })
                    .transpose()?;
                let mut encoder = self.device.create_command_encoder(&Default::default());
                let mut view = 0;
                // Copies from the old scene complete before any changed tile is
                // composited back into it, including when the scroll shift overlaps.
                for (tile, update) in cache.tiles.iter().zip(&updates) {
                    match *update {
                        Update::Keep => stats.reused += 1,
                        Update::Rasterize => {
                            let mut pass = tile
                                .target
                                .pass(&mut encoder, wgpu::LoadOp::Clear(wgpu::Color::WHITE));
                            if let (Some(raster), Some(data)) = (&raster, &data) {
                                raster.draw(&mut pass, &data.batches, tile.area, view);
                            }
                            view += 1;
                        }
                        Update::Shift {
                            source,
                            mut destination,
                        } => {
                            stats.shifted += 1;
                            destination[0] -= tile.area[0];
                            destination[1] -= tile.area[1];
                            tiles::copy(
                                &mut encoder,
                                &cache.scene,
                                source,
                                &tile.target,
                                destination,
                            );
                        }
                    }
                }
                for (tile, update) in cache.tiles.iter().zip(updates) {
                    if update != Update::Keep {
                        tiles::copy(&mut encoder, &tile.target, [0, 0], &cache.scene, tile.area);
                    }
                }
                self.submit_frame(encoder)?;
            }
        } else {
            stats.reused = updates.len();
        }
        cache.previous = Some(frame.clone());
        if has_video {
            cache.video_epoch = current_video_epoch;
        }
        let cached_scene = cache.scene.clone();
        self.tile_stats = stats;
        self.tiles = Some(cache);
        let drag = self.prepare_drag_overlay(frame)?;
        let debug = frame
            .frame
            .overlay_items
            .as_ref()
            .is_some_and(|items| !items.is_empty())
            || frame.debug.is_some();
        if drag.is_none() && !debug {
            self.debug_tiles.clear();
            return Ok((cached_scene.texture, true));
        }
        // The retained scene stays free of overlay pixels: draw on a copy.
        let output = Target::scene(&self.device, viewport.device, self.supports_view_formats);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        tiles::copy(
            &mut encoder,
            &cached_scene,
            [0, 0],
            &output,
            [0, 0, viewport.device[0], viewport.device[1]],
        );
        if let Some((drag_target, origin, area)) = drag {
            self.composite_drag_overlay(&mut encoder, &output, &drag_target, origin, area);
        }
        self.draw_debug_overlays(&mut encoder, &output, frame)?;
        self.submit_frame(encoder)?;
        Ok((output.texture, true))
    }

    fn prepare(&mut self, frame: &CommittedFrame) -> Result<Prepared, Error> {
        let trace = gpu_trace_enabled();
        self.validate_frame(frame)?;
        let scale = frame.viewport.scale;
        let matrices = world_transforms(&frame.frame.property_trees);
        let t_paths = trace.then(Instant::now);
        if trace {
            eprintln!("oxreact-gpu-trace paths.prepare start frame={}", frame.id.0);
        }
        let paths = Paths::prepare(
            &self.device,
            &self.queue,
            &mut self.canvas,
            &self.placeholder,
            &frame.frame,
            scale,
            frame.viewport.device,
            &matrices,
            &mut self.cached_paths,
        )?;
        if let Some(t) = t_paths {
            eprintln!(
                "oxreact-gpu-trace paths.prepare end frame={} elapsed_ms={:.2}",
                frame.id.0,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        let t_prep = trace.then(Instant::now);
        let prepared = Prepared::new(
            &self.device,
            &self.queue,
            &self.resources,
            frame,
            (&paths, matrices),
            &self.placeholder,
            &mut self.warned_3d,
            Some(&mut self.cached_ramps),
        )?;
        if let Some(t) = t_prep {
            eprintln!(
                "oxreact-gpu-trace prepared.new end frame={} instances={} batches={} masks={} elapsed_ms={:.2}",
                frame.id.0,
                prepared.instances.len(),
                prepared.batches.len(),
                prepared.masks.len(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(prepared)
    }

    /// Return top-down RGBA8 with straight alpha and no row padding.
    pub fn render_rgba(&mut self, frame: &CommittedFrame) -> Result<Vec<u8>, Error> {
        let scene = self.render(frame)?;
        self.read_scene_rgba(&scene)
    }

    pub fn render_cached_rgba(&mut self, frame: &CommittedFrame) -> Result<Vec<u8>, Error> {
        let scene = self.render_cached(frame)?;
        self.read_scene_rgba(&scene)
    }

    pub fn read_scene_rgba(&self, scene: &wgpu::Texture) -> Result<Vec<u8>, Error> {
        let mut pixels = readback_rgba(&self.device, &self.queue, scene)?;
        for pixel in pixels.as_chunks_mut::<4>().0 {
            let alpha = u32::from(pixel[3]);
            if alpha != 0 && alpha != 255 {
                for component in &mut pixel[..3] {
                    *component = ((u32::from(*component) * 255 + alpha / 2) / alpha).min(255) as u8;
                }
            }
        }
        Ok(pixels)
    }
}

#[derive(Clone, Debug)]
struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Target {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        Self::with_view_formats(device, size, &[])
    }

    fn scene(device: &wgpu::Device, size: [u32; 2], supports_view_formats: bool) -> Self {
        Self::with_view_formats(
            device,
            size,
            crate::scene_view_formats(supports_view_formats),
        )
    }

    fn with_view_formats(
        device: &wgpu::Device,
        [width, height]: [u32; 2],
        view_formats: &[wgpu::TextureFormat],
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oxreact static render target"),
            size: extent(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats,
        });
        Self {
            view: texture.create_view(&Default::default()),
            texture,
        }
    }

    fn pass<'a>(
        &self,
        encoder: &'a mut wgpu::CommandEncoder,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> wgpu::RenderPass<'a> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("oxreact static render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        })
    }

    fn copy(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        size: [u32; 2],
    ) -> Self {
        let target = Self::new(device, size);
        encoder.copy_texture_to_texture(
            self.texture.as_image_copy(),
            target.texture.as_image_copy(),
            self.texture.size(),
        );
        target
    }

    fn copy_region_pooled(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut TargetPool,
        region: PixelRect,
    ) -> Self {
        let size = [region[2], region[3]];
        let target = pool.acquire(device, size);
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: region[0],
                    y: region[1],
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            target.texture.as_image_copy(),
            extent(region[2], region[3]),
        );
        target
    }
}

pub(super) fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[derive(Debug)]
struct Raster {
    layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    solid_fast: wgpu::RenderPipeline,
    image_fast: wgpu::RenderPipeline,
    text_fast: wgpu::RenderPipeline,
    shadow_fast: wgpu::RenderPipeline,
    border_fast: wgpu::RenderPipeline,
    gradient_fast: wgpu::RenderPipeline,
    path_fast: wgpu::RenderPipeline,
    solid_rclip_fast: wgpu::RenderPipeline,
    image_rclip_fast: wgpu::RenderPipeline,
    text_rclip_fast: wgpu::RenderPipeline,
    shadow_rclip_fast: wgpu::RenderPipeline,
    border_rclip_fast: wgpu::RenderPipeline,
    gradient_rclip_fast: wgpu::RenderPipeline,
    solid: wgpu::RenderPipeline,
    image: wgpu::RenderPipeline,
    text: wgpu::RenderPipeline,
    complex: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Raster {
    fn shader(device: &wgpu::Device) -> wgpu::ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oxreact static draw shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    crate::TEXT_COVERAGE_WGSL,
                    include_str!("../../shaders/static.wgsl")
                )
                .into(),
            ),
        })
    }

    fn make_pipeline(
        device: &wgpu::Device,
        pipeline_layout: &wgpu::PipelineLayout,
        label: &str,
        wgsl: &str,
        fragment_entry: &str,
    ) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fragment_entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    fn new(device: &wgpu::Device) -> Self {
        let buffer = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oxreact static draw bindings"),
            entries: &[
                buffer(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                buffer(1, wgpu::ShaderStages::VERTEX_FRAGMENT, storage),
                buffer(2, wgpu::ShaderStages::VERTEX_FRAGMENT, storage),
                buffer(3, wgpu::ShaderStages::VERTEX_FRAGMENT, storage),
                texture_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oxreact static draw textures"),
            entries: &[texture_entry(0)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oxreact static draw layout"),
            bind_group_layouts: &[Some(&layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let solid_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static solid fast pipeline",
            include_str!("../../shaders/static_solid_fast.wgsl"),
            "draw_solid_fast",
        );
        let image_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static image fast pipeline",
            include_str!("../../shaders/static_image_fast.wgsl"),
            "draw_image_fast",
        );
        let text_fast_wgsl = format!(
            "{}\n{}",
            crate::TEXT_COVERAGE_WGSL,
            include_str!("../../shaders/static_text_fast.wgsl")
        );
        let text_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static text fast pipeline",
            &text_fast_wgsl,
            "draw_text_fast",
        );
        let shadow_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static shadow fast pipeline",
            include_str!("../../shaders/static_shadow_fast.wgsl"),
            "draw_shadow_fast",
        );
        let border_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static border fast pipeline",
            include_str!("../../shaders/static_border_fast.wgsl"),
            "draw_border_fast",
        );
        let gradient_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static gradient fast pipeline",
            include_str!("../../shaders/static_gradient_fast.wgsl"),
            "draw_gradient_fast",
        );
        let path_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static path fast pipeline",
            include_str!("../../shaders/static_path_fast.wgsl"),
            "draw_path_fast",
        );
        let solid_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static solid rclip fast pipeline",
            include_str!("../../shaders/static_solid_rclip_fast.wgsl"),
            "draw_solid_rclip_fast",
        );
        let image_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static image rclip fast pipeline",
            include_str!("../../shaders/static_image_rclip_fast.wgsl"),
            "draw_image_rclip_fast",
        );
        let text_rclip_fast_wgsl = format!(
            "{}\n{}",
            crate::TEXT_COVERAGE_WGSL,
            include_str!("../../shaders/static_text_rclip_fast.wgsl")
        );
        let text_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static text rclip fast pipeline",
            &text_rclip_fast_wgsl,
            "draw_text_rclip_fast",
        );
        let shadow_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static shadow rclip fast pipeline",
            include_str!("../../shaders/static_shadow_rclip_fast.wgsl"),
            "draw_shadow_rclip_fast",
        );
        let border_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static border rclip fast pipeline",
            include_str!("../../shaders/static_border_rclip_fast.wgsl"),
            "draw_border_rclip_fast",
        );
        let gradient_rclip_fast = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static gradient rclip fast pipeline",
            include_str!("../../shaders/static_gradient_rclip_fast.wgsl"),
            "draw_gradient_rclip_fast",
        );
        let solid = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static solid pipeline",
            include_str!("../../shaders/static_solid.wgsl"),
            "draw_solid",
        );
        let image = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static image pipeline",
            include_str!("../../shaders/static_image.wgsl"),
            "draw_image",
        );
        let text_wgsl = format!(
            "{}\n{}",
            crate::TEXT_COVERAGE_WGSL,
            include_str!("../../shaders/static_text.wgsl")
        );
        let text = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static text pipeline",
            &text_wgsl,
            "draw_text",
        );
        let complex_wgsl = format!(
            "{}\n{}",
            crate::TEXT_COVERAGE_WGSL,
            include_str!("../../shaders/static.wgsl")
        );
        let complex = Self::make_pipeline(
            device,
            &pipeline_layout,
            "oxreact static complex pipeline",
            &complex_wgsl,
            "draw",
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oxreact atlas sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout,
            texture_layout,
            solid_fast,
            image_fast,
            text_fast,
            shadow_fast,
            border_fast,
            gradient_fast,
            path_fast,
            solid_rclip_fast,
            image_rclip_fast,
            text_rclip_fast,
            shadow_rclip_fast,
            border_rclip_fast,
            gradient_rclip_fast,
            solid,
            image,
            text,
            complex,
            sampler,
        }
    }

    fn bind<'a>(
        &'a self,
        device: &wgpu::Device,
        data: &Prepared,
        viewports: &[PixelRect],
        scale: f32,
    ) -> Result<BoundRaster<'a>, Error> {
        const VIEWPORT_BYTES: u64 = 32;
        let stride = (device.limits().min_uniform_buffer_offset_alignment as usize)
            .max(VIEWPORT_BYTES as usize);
        let mut viewport = vec![0; viewports.len() * stride];
        for (&[x, y, width, height], bytes) in
            viewports.iter().zip(viewport.chunks_exact_mut(stride))
        {
            let uniform = [
                width as f32 / scale,
                height as f32 / scale,
                scale,
                0.0,
                x as f32,
                y as f32,
                0.0,
                0.0,
            ];
            bytes[..VIEWPORT_BYTES as usize].copy_from_slice(bytemuck::bytes_of(&uniform));
        }
        let upload = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let storage = |label, contents: &[u8]| {
            if contents.len() > device.limits().max_storage_buffer_binding_size as usize {
                return Err(format!("{label} exceeds the GPU storage binding limit"));
            }
            Ok(upload(label, contents, wgpu::BufferUsages::STORAGE))
        };
        let uniform = upload("oxreact viewport", &viewport, wgpu::BufferUsages::UNIFORM);
        let transforms: Vec<_> = data
            .matrices
            .iter()
            .copied()
            .map(RasterTransform::new)
            .collect();
        let matrices = storage("oxreact transforms", bytemuck::cast_slice(&transforms))?;
        let clips = storage("oxreact clips", bytemuck::cast_slice(&data.clips))?;
        let instances = storage("oxreact instances", bytemuck::cast_slice(&data.instances))?;
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oxreact static draw state"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform,
                        offset: 0,
                        size: wgpu::BufferSize::new(VIEWPORT_BYTES),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: matrices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: clips.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&data.textures[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let textures = data
            .textures
            .iter()
            .map(|view| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("oxreact static draw texture"),
                    layout: &self.texture_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    }],
                })
            })
            .collect();
        Ok(BoundRaster {
            solid_fast: &self.solid_fast,
            image_fast: &self.image_fast,
            text_fast: &self.text_fast,
            shadow_fast: &self.shadow_fast,
            border_fast: &self.border_fast,
            gradient_fast: &self.gradient_fast,
            path_fast: &self.path_fast,
            solid_rclip_fast: &self.solid_rclip_fast,
            image_rclip_fast: &self.image_rclip_fast,
            text_rclip_fast: &self.text_rclip_fast,
            shadow_rclip_fast: &self.shadow_rclip_fast,
            border_rclip_fast: &self.border_rclip_fast,
            gradient_rclip_fast: &self.gradient_rclip_fast,
            solid: &self.solid,
            image: &self.image,
            text: &self.text,
            complex: &self.complex,
            layout: &self.layout,
            transforms: matrices,
            clips,
            instances,
            path_view: data.textures[1].clone(),
            sampler: &self.sampler,
            scale,
            bindings,
            textures,
            stride: stride as u32,
        })
    }

    fn bind_reused<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_cache: &mut Option<RasterFrameBuffers>,
        data: &Prepared,
        [x, y, width, height]: PixelRect,
        scale: f32,
    ) -> Result<BoundRaster<'a>, Error> {
        const VIEWPORT_BYTES: u64 = 32;
        let stride = (device.limits().min_uniform_buffer_offset_alignment as usize)
            .max(VIEWPORT_BYTES as usize);
        let uniform = [
            width as f32 / scale,
            height as f32 / scale,
            scale,
            0.0,
            x as f32,
            y as f32,
            0.0,
            0.0,
        ];
        let transforms: Vec<_> = data
            .matrices
            .iter()
            .copied()
            .map(RasterTransform::new)
            .collect();
        let transforms_bytes = bytemuck::cast_slice(&transforms);
        let clips_bytes = bytemuck::cast_slice(&data.clips);
        let instances_bytes = bytemuck::cast_slice(&data.instances);
        let max_storage = device.limits().max_storage_buffer_binding_size as usize;
        for (label, len) in [
            ("oxreact transforms", transforms_bytes.len()),
            ("oxreact clips", clips_bytes.len()),
            ("oxreact instances", instances_bytes.len()),
        ] {
            if len > max_storage {
                return Err(format!("{label} exceeds the GPU storage binding limit").into());
            }
        }
        let grow_buf = |label, needed: usize, usage: wgpu::BufferUsages| {
            let cap = needed.max(256).next_power_of_two().min(max_storage.max(needed)) as u64;
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform_bytes = bytemuck::bytes_of(&uniform);
        let entry = match slot_cache {
            Some(cached) => {
                let mut rebuild = cached.path_view != data.textures[1];
                if (cached.uniform_buf.size() as usize) < uniform_bytes.len() {
                    cached.uniform_buf =
                        grow_buf("oxreact viewport", uniform_bytes.len(), wgpu::BufferUsages::UNIFORM);
                    rebuild = true;
                }
                if (cached.transforms_buf.size() as usize) < transforms_bytes.len() {
                    cached.transforms_buf =
                        grow_buf("oxreact transforms", transforms_bytes.len(), wgpu::BufferUsages::STORAGE);
                    rebuild = true;
                }
                if (cached.clips_buf.size() as usize) < clips_bytes.len() {
                    cached.clips_buf =
                        grow_buf("oxreact clips", clips_bytes.len(), wgpu::BufferUsages::STORAGE);
                    rebuild = true;
                }
                if (cached.instances_buf.size() as usize) < instances_bytes.len() {
                    cached.instances_buf =
                        grow_buf("oxreact instances", instances_bytes.len(), wgpu::BufferUsages::STORAGE);
                    rebuild = true;
                }
                if rebuild {
                    cached.path_view = data.textures[1].clone();
                    cached.bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("oxreact static draw state"),
                        layout: &self.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &cached.uniform_buf,
                                    offset: 0,
                                    size: wgpu::BufferSize::new(VIEWPORT_BYTES),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cached.transforms_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: cached.clips_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: cached.instances_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&cached.path_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    });
                }
                cached
            }
            None => {
                let uniform_buf =
                    grow_buf("oxreact viewport", uniform_bytes.len(), wgpu::BufferUsages::UNIFORM);
                let transforms_buf =
                    grow_buf("oxreact transforms", transforms_bytes.len(), wgpu::BufferUsages::STORAGE);
                let clips_buf =
                    grow_buf("oxreact clips", clips_bytes.len(), wgpu::BufferUsages::STORAGE);
                let instances_buf =
                    grow_buf("oxreact instances", instances_bytes.len(), wgpu::BufferUsages::STORAGE);
                let path_view = data.textures[1].clone();
                let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("oxreact static draw state"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(VIEWPORT_BYTES),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: transforms_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: clips_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: instances_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&path_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                slot_cache.insert(RasterFrameBuffers {
                    uniform_buf,
                    transforms_buf,
                    clips_buf,
                    instances_buf,
                    path_view,
                    bindings,
                })
            }
        };
        queue.write_buffer(&entry.uniform_buf, 0, uniform_bytes);
        queue.write_buffer(&entry.transforms_buf, 0, transforms_bytes);
        queue.write_buffer(&entry.clips_buf, 0, clips_bytes);
        queue.write_buffer(&entry.instances_buf, 0, instances_bytes);
        let textures = data
            .textures
            .iter()
            .map(|view| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("oxreact static draw texture"),
                    layout: &self.texture_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    }],
                })
            })
            .collect();
        Ok(BoundRaster {
            solid_fast: &self.solid_fast,
            image_fast: &self.image_fast,
            text_fast: &self.text_fast,
            shadow_fast: &self.shadow_fast,
            border_fast: &self.border_fast,
            gradient_fast: &self.gradient_fast,
            path_fast: &self.path_fast,
            solid_rclip_fast: &self.solid_rclip_fast,
            image_rclip_fast: &self.image_rclip_fast,
            text_rclip_fast: &self.text_rclip_fast,
            shadow_rclip_fast: &self.shadow_rclip_fast,
            border_rclip_fast: &self.border_rclip_fast,
            gradient_rclip_fast: &self.gradient_rclip_fast,
            solid: &self.solid,
            image: &self.image,
            text: &self.text,
            complex: &self.complex,
            layout: &self.layout,
            transforms: entry.transforms_buf.clone(),
            clips: entry.clips_buf.clone(),
            instances: entry.instances_buf.clone(),
            path_view: entry.path_view.clone(),
            sampler: &self.sampler,
            scale,
            bindings: entry.bindings.clone(),
            textures,
            stride: stride as u32,
        })
    }

    fn pipeline_for(&self, kind: PipelineKind) -> &wgpu::RenderPipeline {
        match kind {
            PipelineKind::SolidFast => &self.solid_fast,
            PipelineKind::ImageFast => &self.image_fast,
            PipelineKind::TextFast => &self.text_fast,
            PipelineKind::ShadowFast => &self.shadow_fast,
            PipelineKind::BorderFast => &self.border_fast,
            PipelineKind::GradientFast => &self.gradient_fast,
            PipelineKind::PathFast => &self.path_fast,
            PipelineKind::SolidRClipFast => &self.solid_rclip_fast,
            PipelineKind::ImageRClipFast => &self.image_rclip_fast,
            PipelineKind::TextRClipFast => &self.text_rclip_fast,
            PipelineKind::ShadowRClipFast => &self.shadow_rclip_fast,
            PipelineKind::BorderRClipFast => &self.border_rclip_fast,
            PipelineKind::GradientRClipFast => &self.gradient_rclip_fast,
            PipelineKind::Solid => &self.solid,
            PipelineKind::Image => &self.image,
            PipelineKind::Text => &self.text,
            PipelineKind::Complex => &self.complex,
        }
    }

    fn bind_patch(
        &self,
        device: &wgpu::Device,
        data: &Prepared,
        initial_instances: &[Instance],
        area: PixelRect,
        scale: f32,
    ) -> Result<PatchBinding, Error> {
        const VIEWPORT_BYTES: u64 = 32;
        let [x, y, width, height] = area;
        let uniform = [
            width as f32 / scale,
            height as f32 / scale,
            scale,
            0.0,
            x as f32,
            y as f32,
            0.0,
            0.0,
        ];
        let upload = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let storage = |label, contents: &[u8], extra_usage: wgpu::BufferUsages| {
            if contents.len() > device.limits().max_storage_buffer_binding_size as usize {
                return Err(format!("{label} exceeds the GPU storage binding limit"));
            }
            Ok(upload(
                label,
                contents,
                wgpu::BufferUsages::STORAGE | extra_usage,
            ))
        };
        let uniform_buf = upload(
            "oxreact patch viewport",
            bytemuck::bytes_of(&uniform),
            wgpu::BufferUsages::UNIFORM,
        );
        let transforms: Vec<_> = data
            .matrices
            .iter()
            .copied()
            .map(RasterTransform::new)
            .collect();
        let matrices_buf = storage(
            "oxreact patch transforms",
            bytemuck::cast_slice(&transforms),
            wgpu::BufferUsages::empty(),
        )?;
        let clips_buf = storage(
            "oxreact patch clips",
            bytemuck::cast_slice(&data.clips),
            wgpu::BufferUsages::empty(),
        )?;
        let instances_buf = storage(
            "oxreact patch instances",
            bytemuck::cast_slice(initial_instances),
            wgpu::BufferUsages::COPY_DST,
        )?;
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oxreact patch draw state"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(VIEWPORT_BYTES),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: matrices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: clips_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&data.textures[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let textures = data
            .textures
            .iter()
            .map(|view| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("oxreact patch draw texture"),
                    layout: &self.texture_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    }],
                })
            })
            .collect();
        Ok(PatchBinding {
            instances_buf,
            bindings,
            textures,
        })
    }

    fn draw_patch(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        bindings: &wgpu::BindGroup,
        textures: &[wgpu::BindGroup],
        batches: &[Batch],
        area: PixelRect,
    ) {
        pass.set_bind_group(0, bindings, &[0]);
        let mut active: Option<PipelineKind> = None;
        for batch in batches {
            let Some([x, y, w, h]) = intersection(batch.scissor, area) else {
                continue;
            };
            if active != Some(batch.pipeline) {
                pass.set_pipeline(self.pipeline_for(batch.pipeline));
                active = Some(batch.pipeline);
            }
            pass.set_scissor_rect(x - area[0], y - area[1], w, h);
            pass.set_bind_group(1, &textures[batch.texture], &[]);
            pass.draw(0..4, batch.indices.clone());
        }
    }
}

struct BoundRaster<'a> {
    solid_fast: &'a wgpu::RenderPipeline,
    image_fast: &'a wgpu::RenderPipeline,
    text_fast: &'a wgpu::RenderPipeline,
    shadow_fast: &'a wgpu::RenderPipeline,
    border_fast: &'a wgpu::RenderPipeline,
    gradient_fast: &'a wgpu::RenderPipeline,
    path_fast: &'a wgpu::RenderPipeline,
    solid_rclip_fast: &'a wgpu::RenderPipeline,
    image_rclip_fast: &'a wgpu::RenderPipeline,
    text_rclip_fast: &'a wgpu::RenderPipeline,
    shadow_rclip_fast: &'a wgpu::RenderPipeline,
    border_rclip_fast: &'a wgpu::RenderPipeline,
    gradient_rclip_fast: &'a wgpu::RenderPipeline,
    solid: &'a wgpu::RenderPipeline,
    image: &'a wgpu::RenderPipeline,
    text: &'a wgpu::RenderPipeline,
    complex: &'a wgpu::RenderPipeline,
    layout: &'a wgpu::BindGroupLayout,
    transforms: wgpu::Buffer,
    clips: wgpu::Buffer,
    instances: wgpu::Buffer,
    path_view: wgpu::TextureView,
    sampler: &'a wgpu::Sampler,
    scale: f32,
    bindings: wgpu::BindGroup,
    textures: Vec<wgpu::BindGroup>,
    stride: u32,
}

impl BoundRaster<'_> {
    fn pipeline_for(&self, kind: PipelineKind) -> &wgpu::RenderPipeline {
        match kind {
            PipelineKind::SolidFast => self.solid_fast,
            PipelineKind::ImageFast => self.image_fast,
            PipelineKind::TextFast => self.text_fast,
            PipelineKind::ShadowFast => self.shadow_fast,
            PipelineKind::BorderFast => self.border_fast,
            PipelineKind::GradientFast => self.gradient_fast,
            PipelineKind::PathFast => self.path_fast,
            PipelineKind::SolidRClipFast => self.solid_rclip_fast,
            PipelineKind::ImageRClipFast => self.image_rclip_fast,
            PipelineKind::TextRClipFast => self.text_rclip_fast,
            PipelineKind::ShadowRClipFast => self.shadow_rclip_fast,
            PipelineKind::BorderRClipFast => self.border_rclip_fast,
            PipelineKind::GradientRClipFast => self.gradient_rclip_fast,
            PipelineKind::Solid => self.solid,
            PipelineKind::Image => self.image,
            PipelineKind::Text => self.text,
            PipelineKind::Complex => self.complex,
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, batches: &[Batch], area: PixelRect, view: u32) {
        pass.set_bind_group(0, &self.bindings, &[view * self.stride]);
        self.draw_batches(pass, batches, area);
    }

    fn draw_in_rect(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        batches: &[Batch],
        area: PixelRect,
    ) {
        let [x, y, width, height] = area;
        let uniform = [
            width as f32 / self.scale,
            height as f32 / self.scale,
            self.scale,
            0.0,
            x as f32,
            y as f32,
            0.0,
            0.0,
        ];
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("oxreact cropped viewport"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oxreact cropped draw state"),
            layout: self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.transforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.clips.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.path_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(self.sampler),
                },
            ],
        });
        pass.set_bind_group(0, &bindings, &[0]);
        self.draw_batches(pass, batches, area);
    }

    fn draw_batches(&self, pass: &mut wgpu::RenderPass<'_>, batches: &[Batch], area: PixelRect) {
        let mut active: Option<PipelineKind> = None;
        for batch in batches {
            let Some([x, y, w, h]) = intersection(batch.scissor, area) else {
                continue;
            };
            if active != Some(batch.pipeline) {
                pass.set_pipeline(self.pipeline_for(batch.pipeline));
                active = Some(batch.pipeline);
            }
            pass.set_scissor_rect(x - area[0], y - area[1], w, h);
            pass.set_bind_group(1, &self.textures[batch.texture], &[]);
            pass.draw(0..4, batch.indices.clone());
        }
    }

    fn draw_with(
        &self,
        pipeline: &wgpu::RenderPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        batches: &[Batch],
        area: PixelRect,
        view: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bindings, &[view * self.stride]);
        for batch in batches {
            let Some([x, y, w, h]) = intersection(batch.scissor, area) else {
                continue;
            };
            pass.set_scissor_rect(x - area[0], y - area[1], w, h);
            pass.set_bind_group(1, &self.textures[batch.texture], &[]);
            pass.draw(0..4, batch.indices.clone());
        }
    }
}

const PIPELINE_NAMES: [&str; 17] = [
    "SolidFast",
    "ImageFast",
    "TextFast",
    "ShadowFast",
    "BorderFast",
    "GradientFast",
    "PathFast",
    "SolidRClipFast",
    "ImageRClipFast",
    "TextRClipFast",
    "ShadowRClipFast",
    "BorderRClipFast",
    "GradientRClipFast",
    "Solid",
    "Image",
    "Text",
    "Complex",
];

fn pipeline_index(kind: PipelineKind) -> usize {
    match kind {
        PipelineKind::SolidFast => 0,
        PipelineKind::ImageFast => 1,
        PipelineKind::TextFast => 2,
        PipelineKind::ShadowFast => 3,
        PipelineKind::BorderFast => 4,
        PipelineKind::GradientFast => 5,
        PipelineKind::PathFast => 6,
        PipelineKind::SolidRClipFast => 7,
        PipelineKind::ImageRClipFast => 8,
        PipelineKind::TextRClipFast => 9,
        PipelineKind::ShadowRClipFast => 10,
        PipelineKind::BorderRClipFast => 11,
        PipelineKind::GradientRClipFast => 12,
        PipelineKind::Solid => 13,
        PipelineKind::Image => 14,
        PipelineKind::Text => 15,
        PipelineKind::Complex => 16,
    }
}

enum PassStep<'b> {
    Draw(&'b [Batch]),
    Composite {
        bind: wgpu::BindGroup,
        params: Params,
        area: PixelRect,
        over: bool,
    },
}

struct Passes<'a> {
    device: &'a wgpu::Device,
    encoder: &'a mut wgpu::CommandEncoder,
    pool: &'a mut TargetPool,
    raster: BoundRaster<'a>,
    effects: &'a Effects,
    nodes: &'a [EffectNode],
    masks: &'a [Masks],
    size: [u32; 2],
    scale: f32,
    main_passes: usize,
}

impl Passes<'_> {
    fn group(&mut self, group: EffectId, target: &Target, batches: &[Batch]) {
        self.group_with_load(group, target, batches, wgpu::LoadOp::Load);
    }

    fn is_noop_effect(&self, id: EffectId) -> bool {
        let effect = &self.nodes[id.0 as usize];
        let masks = self.masks[id.0 as usize];
        id != EffectId(0)
            && effect.backdrop.is_empty()
            && effect.filters.is_empty()
            && effect.blend == BlendMode::Normal
            && effect.opacity >= 1.0
            && masks.composite.is_none()
    }

    fn effective_child_of(&self, parent: EffectId, mut node: EffectId) -> Option<EffectId> {
        let mut last_non_noop = None;
        while node != parent && node != EffectId(0) {
            if !self.is_noop_effect(node) {
                last_non_noop = Some(node);
            }
            node = self.nodes[node.0 as usize].parent;
        }
        (node == parent).then_some(last_non_noop).flatten()
    }

    fn can_prerender(&self, id: EffectId, batches: &[Batch]) -> bool {
        let effect = &self.nodes[id.0 as usize];
        if !effect.backdrop.is_empty() || effect.blend != BlendMode::Normal {
            return false;
        }
        for batch in batches {
            let mut cur = batch.effect;
            while cur != id && cur != EffectId(0) {
                let node = &self.nodes[cur.0 as usize];
                if !node.backdrop.is_empty() || node.blend != BlendMode::Normal {
                    return false;
                }
                cur = node.parent;
            }
        }
        true
    }

    fn log_isolated(&self, id: EffectId) {
        if gpu_trace_enabled() {
            let effect = &self.nodes[id.0 as usize];
            let masks = self.masks[id.0 as usize];
            let will_fast_path = effect.filters.is_empty()
                && effect.blend == BlendMode::Normal
                && effect.opacity >= 1.0
                && masks.composite.is_none();
            eprintln!(
                "oxreact-gpu-trace isolated id={} op={:.2} bd={} flt={} blend={:?} comp_mask={} bd_scissor={:?} fast={}",
                id.0,
                effect.opacity,
                effect.backdrop.len(),
                effect.filters.len(),
                effect.blend,
                masks.composite.is_some(),
                masks.backdrop_scissor,
                will_fast_path
            );
        }
    }

    fn prepare_backdrop(&mut self, id: EffectId, parent: &Target) -> Option<PassStep<'static>> {
        let effect = &self.nodes[id.0 as usize];
        let masks = self.masks[id.0 as usize];
        let index = masks.backdrop?;
        let area = masks.backdrop_scissor;
        if area[2] == 0 || area[3] == 0 {
            return None;
        }
        let max_sigma = effect.backdrop.iter().fold(0.0f32, |acc, f| match *f {
            oxreact_paint::Filter::Blur(s) => acc.max(s),
            oxreact_paint::Filter::DropShadow(s) | oxreact_paint::Filter::TextShadow(s) => {
                acc.max(s.blur)
            }
            _ => acc,
        });
        let pad = ((max_sigma * self.scale * 3.0).ceil() as u32).min(128);
        let x0 = area[0].saturating_sub(pad);
        let y0 = area[1].saturating_sub(pad);
        let x1 = area[0]
            .saturating_add(area[2])
            .saturating_add(pad)
            .min(self.size[0]);
        let y1 = area[1]
            .saturating_add(area[3])
            .saturating_add(pad)
            .min(self.size[1]);
        let crop = [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)];
        if crop[2] == 0 || crop[3] == 0 {
            return None;
        }
        let original = parent.copy_region_pooled(self.device, self.encoder, self.pool, crop);
        let filtered = self
            .effects
            .filter(
                self.device,
                self.encoder,
                self.pool,
                original.clone(),
                [crop[2], crop[3]],
                self.scale,
                true,
            )
            .apply(&effect.backdrop);
        let mask = self.mask_cropped(index, area);
        let params = Params::backdrop_at(effect.opacity, [crop[0], crop[1]], [area[0], area[1]]);
        let bind =
            self.effects
                .bind_inputs(self.device, [&filtered.view, &original.view, &mask.view], params);
        Some(PassStep::Composite {
            bind,
            params,
            area,
            over: false,
        })
    }

    fn prerender_isolated(&mut self, id: EffectId, batches: &[Batch]) -> Option<PassStep<'static>> {
        let effect = &self.nodes[id.0 as usize];
        if effect.opacity <= 0.0 {
            return None;
        }
        self.log_isolated(id);
        let masks = self.masks[id.0 as usize];
        if effect.filters.is_empty() && batches.iter().all(|b| b.effect == id) {
            let area = self.painted_area(id, batches);
            if area[2] == 0 || area[3] == 0 {
                return None;
            }
            let group = self.pool.acquire(self.device, [area[2], area[3]]);
            self.raster.draw_in_rect(
                self.device,
                &mut group.pass(self.encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
                batches,
                area,
            );
            let mask = masks.composite.map(|index| self.mask_cropped(index, area));
            let mask_view = mask.as_ref().map_or(&group.view, |mask| &mask.view);
            let params =
                Params::opacity_at(effect.opacity, [area[0], area[1]]).with_mask(mask.is_some());
            let bind =
                self.effects
                    .bind_inputs(self.device, [&group.view, &group.view, mask_view], params);
            return Some(PassStep::Composite {
                bind,
                params,
                area,
                over: true,
            });
        }
        let area = self.painted_area(id, batches);
        if effect.filters.is_empty() && (area[2] == 0 || area[3] == 0) {
            return None;
        }
        let group = self.pool.acquire(self.device, self.size);
        self.group_with_load(
            id,
            &group,
            batches,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        let filtered = self
            .effects
            .filter(
                self.device,
                self.encoder,
                self.pool,
                group,
                self.size,
                self.scale,
                false,
            )
            .apply(&effect.filters);
        let area = self.painted_area(id, batches);
        if area[2] == 0 || area[3] == 0 {
            return None;
        }
        let mask = masks.composite.map(|index| self.mask(index, area));
        let mask_view = mask.as_ref().map_or(&filtered.view, |mask| &mask.view);
        let params = Params::opacity(effect.opacity).with_mask(mask.is_some());
        let bind = self.effects.bind_inputs(
            self.device,
            [&filtered.view, &filtered.view, mask_view],
            params,
        );
        Some(PassStep::Composite {
            bind,
            params,
            area,
            over: true,
        })
    }

    fn flush_pending(
        &mut self,
        group: EffectId,
        target: &Target,
        pending: &mut Vec<PassStep<'_>>,
        first_load: &mut wgpu::LoadOp<wgpu::Color>,
    ) {
        if pending.is_empty() {
            return;
        }
        if group == EffectId(0) {
            self.main_passes += 1;
        }
        let load = std::mem::replace(first_load, wgpu::LoadOp::Load);
        let full = [0, 0, self.size[0], self.size[1]];
        let mut pass = target.pass(self.encoder, load);
        for step in pending.drain(..) {
            match step {
                PassStep::Draw(walk) => self.raster.draw(&mut pass, walk, full, 0),
                PassStep::Composite {
                    bind,
                    params,
                    area,
                    over,
                } => self
                    .effects
                    .draw_into_pass(&mut pass, &bind, params, over, Some(area)),
            }
        }
    }

    fn group_with_load<'b>(
        &mut self,
        group: EffectId,
        target: &Target,
        mut batches: &'b [Batch],
        mut first_load: wgpu::LoadOp<wgpu::Color>,
    ) {
        let mut pending: Vec<PassStep<'b>> = Vec::new();
        while let Some(first) = batches.first() {
            let next_child = if first.effect == group {
                None
            } else {
                self.effective_child_of(group, first.effect)
            };
            if let Some(child) = next_child {
                let count = batches
                    .iter()
                    .take_while(|batch| {
                        batch.effect != group
                            && self.effective_child_of(group, batch.effect) == Some(child)
                    })
                    .count();
                let span = &batches[..count];
                batches = &batches[count..];
                if self.can_prerender(child, span) {
                    if let Some(step) = self.prerender_isolated(child, span) {
                        pending.push(step);
                    }
                    continue;
                }
                let effect = &self.nodes[child.0 as usize];
                let masks = self.masks[child.0 as usize];
                let will_fast_path = effect.filters.is_empty()
                    && effect.blend == BlendMode::Normal
                    && effect.opacity >= 1.0
                    && masks.composite.is_none();
                let has_visible_backdrop = masks.backdrop.is_some()
                    && masks.backdrop_scissor[2] > 0
                    && masks.backdrop_scissor[3] > 0;
                if will_fast_path
                    && has_visible_backdrop
                    && span.iter().all(|b| b.effect == child)
                {
                    if effect.opacity <= 0.0 {
                        continue;
                    }
                    self.flush_pending(group, target, &mut pending, &mut first_load);
                    if matches!(first_load, wgpu::LoadOp::Clear(_)) {
                        if group == EffectId(0) {
                            self.main_passes += 1;
                        }
                        drop(target.pass(
                            self.encoder,
                            std::mem::replace(&mut first_load, wgpu::LoadOp::Load),
                        ));
                    }
                    self.log_isolated(child);
                    if let Some(step) = self.prepare_backdrop(child, target) {
                        pending.push(step);
                    }
                    pending.push(PassStep::Draw(span));
                } else {
                    self.flush_pending(group, target, &mut pending, &mut first_load);
                    if matches!(first_load, wgpu::LoadOp::Clear(_)) {
                        if group == EffectId(0) {
                            self.main_passes += 1;
                        }
                        drop(target.pass(
                            self.encoder,
                            std::mem::replace(&mut first_load, wgpu::LoadOp::Load),
                        ));
                    }
                    self.isolated(child, target, span);
                }
            } else {
                let count = batches
                    .iter()
                    .take_while(|batch| {
                        batch.effect == group
                            || self.effective_child_of(group, batch.effect).is_none()
                    })
                    .count();
                pending.push(PassStep::Draw(&batches[..count]));
                batches = &batches[count..];
            }
        }
        self.flush_pending(group, target, &mut pending, &mut first_load);
        if matches!(first_load, wgpu::LoadOp::Clear(_)) {
            if group == EffectId(0) {
                self.main_passes += 1;
            }
            drop(target.pass(self.encoder, first_load));
        }
    }

    /// Rasterize mask instance `index`. Only `scissor` of the mask is drawn;
    /// the rest stays transparent, so callers sample it only inside `scissor`.
    fn mask(&mut self, index: u32, scissor: PixelRect) -> Target {
        let mask = Target::new(self.device, self.size);
        let [w, h] = self.size;
        self.raster.draw(
            &mut mask.pass(self.encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
            &[Batch {
                indices: index..index + 1,
                effect: EffectId(0),
                texture: 0,
                scissor,
                bounds: scissor,
                pipeline: PipelineKind::Solid,
            }],
            [0, 0, w, h],
            0,
        );
        mask
    }

    /// Rasterize mask instance `index` tightly into an `[area[2], area[3]]` target.
    fn mask_cropped(&mut self, index: u32, area: PixelRect) -> Target {
        let mask = self.pool.acquire(self.device, [area[2], area[3]]);
        self.raster.draw_in_rect(
            self.device,
            &mut mask.pass(self.encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
            &[Batch {
                indices: index..index + 1,
                effect: EffectId(0),
                texture: 0,
                scissor: area,
                bounds: area,
                pipeline: PipelineKind::Solid,
            }],
            area,
        );
        mask
    }

    /// The device pixels of its parent that compositing isolated group `id`
    /// can change: the union of the scissors its batches draw within. Outside
    /// it the group stays transparent, and premultiplied `over` with a
    /// transparent source leaves the parent exactly as it was. A filter on
    /// the group, or a filter, backdrop or non-normal blend on an effect
    /// nested inside it, can paint beyond the scissors, so those groups use
    /// the whole viewport.
    fn painted_area(&self, id: EffectId, batches: &[Batch]) -> PixelRect {
        let full = [0, 0, self.size[0], self.size[1]];
        if !self.nodes[id.0 as usize].filters.is_empty() {
            return full;
        }
        let mut area: Option<[u32; 4]> = None;
        for batch in batches {
            let mut node = batch.effect;
            while node != id && node != EffectId(0) {
                let nested = &self.nodes[node.0 as usize];
                if !nested.filters.is_empty()
                    || !nested.backdrop.is_empty()
                    || nested.blend != BlendMode::Normal
                {
                    return full;
                }
                node = nested.parent;
            }
            let [x, y, w, h] = batch.bounds;
            let [right, bottom] = [x + w, y + h];
            area = Some(area.map_or([x, y, right, bottom], |[left, top, r, b]| {
                [left.min(x), top.min(y), r.max(right), b.max(bottom)]
            }));
        }
        area.and_then(|[x, y, right, bottom]| intersection([x, y, right - x, bottom - y], full))
            .unwrap_or([0, 0, 0, 0])
    }

    fn isolated(&mut self, id: EffectId, parent: &Target, batches: &[Batch]) {
        let effect = &self.nodes[id.0 as usize];
        if effect.opacity <= 0.0 {
            return;
        }
        let masks = self.masks[id.0 as usize];
        let will_fast_path = effect.filters.is_empty()
            && effect.blend == BlendMode::Normal
            && effect.opacity >= 1.0
            && masks.composite.is_none();
        if gpu_trace_enabled() {
            eprintln!(
                "oxreact-gpu-trace isolated id={} op={:.2} bd={} flt={} blend={:?} comp_mask={} bd_scissor={:?} fast={}",
                id.0,
                effect.opacity,
                effect.backdrop.len(),
                effect.filters.len(),
                effect.blend,
                masks.composite.is_some(),
                masks.backdrop_scissor,
                will_fast_path
            );
        }
        if let Some(index) = masks.backdrop {
            let area = masks.backdrop_scissor;
            if area[2] > 0 && area[3] > 0 {
                let max_sigma = effect.backdrop.iter().fold(0.0f32, |acc, f| match *f {
                    oxreact_paint::Filter::Blur(s) => acc.max(s),
                    oxreact_paint::Filter::DropShadow(s)
                    | oxreact_paint::Filter::TextShadow(s) => acc.max(s.blur),
                    _ => acc,
                });
                let pad = ((max_sigma * self.scale * 3.0).ceil() as u32).min(128);
                let x0 = area[0].saturating_sub(pad);
                let y0 = area[1].saturating_sub(pad);
                let x1 = area[0]
                    .saturating_add(area[2])
                    .saturating_add(pad)
                    .min(self.size[0]);
                let y1 = area[1]
                    .saturating_add(area[3])
                    .saturating_add(pad)
                    .min(self.size[1]);
                let crop = [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)];
                if crop[2] > 0 && crop[3] > 0 {
                    let original =
                        parent.copy_region_pooled(self.device, self.encoder, self.pool, crop);
                    let filtered = self
                        .effects
                        .filter(
                            self.device,
                            self.encoder,
                            self.pool,
                            original.clone(),
                            [crop[2], crop[3]],
                            self.scale,
                            true,
                        )
                        .apply(&effect.backdrop);
                    let mask = self.mask_cropped(index, area);
                    self.effects.draw_replace_in(
                        self.device,
                        self.encoder,
                        parent,
                        [&filtered.view, &original.view, &mask.view],
                        Params::backdrop_at(effect.opacity, [crop[0], crop[1]], [area[0], area[1]]),
                        area,
                    );
                }
            }
        }
        if will_fast_path {
            self.group(id, parent, batches);
            return;
        }
        if effect.filters.is_empty()
            && effect.blend == BlendMode::Normal
            && batches.iter().all(|b| b.effect == id)
        {
            let area = self.painted_area(id, batches);
            if area[2] == 0 || area[3] == 0 {
                return;
            }
            let group = self.pool.acquire(self.device, [area[2], area[3]]);
            self.raster.draw_in_rect(
                self.device,
                &mut group.pass(self.encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
                batches,
                area,
            );
            let mask = masks.composite.map(|index| self.mask_cropped(index, area));
            let mask_view = mask.as_ref().map_or(&group.view, |mask| &mask.view);
            self.effects.draw_in(
                self.device,
                self.encoder,
                parent,
                [&group.view, &group.view, mask_view],
                Params::opacity_at(effect.opacity, [area[0], area[1]])
                    .with_mask(mask.is_some()),
                true,
                Some(area),
            );
            return;
        }
        if effect.filters.is_empty() && effect.blend == BlendMode::Normal {
            let area = self.painted_area(id, batches);
            if area[2] == 0 || area[3] == 0 {
                return;
            }
        }
        let group = self.pool.acquire(self.device, self.size);
        drop(group.pass(self.encoder, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)));
        self.group(id, &group, batches);
        let filtered = self
            .effects
            .filter(
                self.device,
                self.encoder,
                self.pool,
                group,
                self.size,
                self.scale,
                false,
            )
            .apply(&effect.filters);
        let area = if effect.blend == BlendMode::Normal {
            self.painted_area(id, batches)
        } else {
            [0, 0, self.size[0], self.size[1]]
        };
        if area[2] == 0 || area[3] == 0 {
            return;
        }
        let mask = masks.composite.map(|index| self.mask(index, area));
        let mask_view = mask.as_ref().map_or(&filtered.view, |mask| &mask.view);
        if effect.blend == BlendMode::Normal {
            self.effects.draw_in(
                self.device,
                self.encoder,
                parent,
                [&filtered.view, &filtered.view, mask_view],
                Params::opacity(effect.opacity).with_mask(mask.is_some()),
                true,
                Some(area),
            );
        } else {
            let backdrop = parent.copy(self.device, self.encoder, self.size);
            self.effects.draw(
                self.device,
                self.encoder,
                parent,
                [&filtered.view, &backdrop.view, mask_view],
                Params::blend(effect.blend, effect.opacity).with_mask(mask.is_some()),
                false,
            );
        }
    }
}

#[cfg(test)]
mod opacity_patch_tests {
    use super::*;
    use oxreact_paint::{Frame, PropertyTrees, RoundedRect, ScrollNode, TransformId, TransformNode};
    use oxreact_types::{DocumentId, Rect, Size, render::ResourceSeq};

    fn make_frame(effects: Vec<EffectNode>) -> CommittedFrame {
        let props = PropertyTrees {
            transforms: Arc::from([TransformNode {
                fragment: None,
                parent: TransformId(0),
                owner: NodeId::NONE,
                local: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                scroll: oxreact_paint::ScrollId(0),
                sticky: None,
                preserve_3d: false,
            }]),
            clips: Arc::from([ClipNode {
                parent: ClipId(0),
                space: TransformId(0),
                shape: None,
            }]),
            effects: Arc::from(effects),
            scrolls: Box::from([ScrollNode {
                parent: oxreact_paint::ScrollId(0),
                owner: DocumentId::ROOT.node(NodeId::NONE),
                space: TransformId(0),
                scrollport: Rect::new(0.0, 0.0, 100.0, 100.0),
                overflow: Rect::new(0.0, 0.0, 100.0, 100.0),
                initial_offset: oxreact_types::Point::default(),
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
            id: FrameId(7),
            viewport: Viewport {
                css: Size {
                    width: 100.0,
                    height: 100.0,
                },
                device: [100, 100],
                scale: 1.0,
                epoch: 1,
            },
            frame: Frame {
                focus: Default::default(),
                display_list: Arc::new(Vec::new()),
                property_trees: props,
                hit_test: Default::default(),
                resource_updates: ResourceSeq(0),
                damage: oxreact_paint::Damage::Full,
                ime_area: None,
                overlay_items: None,
            },
            publication: None,
            drag_overlay: None,
            debug: None,
        }
    }

    fn base_effect(parent: EffectId, opacity: f32) -> EffectNode {
        EffectNode {
            parent,
            bounds: RoundedRect::new(Rect::new(0.0, 0.0, 10.0, 10.0), Default::default()),
            space: TransformId(0),
            clip: ClipId(0),
            opacity,
            filters: Box::new([]),
            backdrop: Box::new([]),
            blend: BlendMode::Normal,
            isolated: false,
        }
    }

    #[test]
    fn diff_opacity_only_effects_matches_opacity_delta_and_rejects_structural_changes() {
        let a = make_frame(vec![
            base_effect(EffectId(0), 1.0),
            base_effect(EffectId(0), 1.0),
        ]);
        let mut b = a.clone();
        b.id = FrameId(8);
        let mut effs = b.frame.property_trees.effects.to_vec();
        effs[1].opacity = 0.5;
        b.frame.property_trees.effects = Arc::from(effs);
        assert_eq!(diff_opacity_only_effects(&a, &b), Some(vec![EffectId(1)]));

        // Changing clip rejects the opacity-only diff.
        let mut c = b.clone();
        let mut effs_c = c.frame.property_trees.effects.to_vec();
        effs_c[1].clip = ClipId(1);
        c.frame.property_trees.effects = Arc::from(effs_c);
        assert_eq!(diff_opacity_only_effects(&a, &c), None);

        // Changing filters rejects the opacity-only diff.
        let mut d = b.clone();
        let mut effs_d = d.frame.property_trees.effects.to_vec();
        effs_d[1].filters = Box::new([oxreact_paint::Filter::Blur(2.0)]);
        d.frame.property_trees.effects = Arc::from(effs_d);
        assert_eq!(diff_opacity_only_effects(&a, &d), None);

        // Changing backdrop rejects the opacity-only diff.
        let mut e = b.clone();
        let mut effs_e = e.frame.property_trees.effects.to_vec();
        effs_e[1].backdrop = Box::new([oxreact_paint::Filter::Blur(4.0)]);
        e.frame.property_trees.effects = Arc::from(effs_e);
        assert_eq!(diff_opacity_only_effects(&a, &e), None);

        // Changing transforms Arc identity rejects the opacity-only diff.
        let mut f = b.clone();
        f.frame.property_trees.transforms = Arc::from(f.frame.property_trees.transforms.to_vec());
        assert_eq!(diff_opacity_only_effects(&a, &f), None);
    }
}
