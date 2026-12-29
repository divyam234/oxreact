// SPDX-License-Identifier: MIT

use bytemuck::{Pod, Zeroable};
use oxreact_paint::Filter;
use oxreact_types::fragment::BlendMode;
use wgpu::util::DeviceExt;

use super::{
    Target,
    color::{premul, srgb},
    texture_entry,
    tiles::PixelRect,
};
use crate::SCENE_FORMAT;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct Params {
    options: [u32; 4],
    values: [f32; 4],
    color: [f32; 4],
}

impl Params {
    pub fn opacity(amount: f32) -> Self {
        Self::opacity_at(amount, [0, 0])
    }

    pub fn opacity_at(amount: f32, origin: [u32; 2]) -> Self {
        Self {
            values: [amount, origin[0] as f32, origin[1] as f32, 0.0],
            ..Self::zeroed()
        }
    }

    pub fn blend(mode: BlendMode, amount: f32) -> Self {
        let mode = match mode {
            BlendMode::Normal => 0,
            BlendMode::Multiply => 1,
            BlendMode::Screen => 2,
            BlendMode::Overlay => 3,
            BlendMode::Darken => 4,
            BlendMode::Lighten => 5,
            BlendMode::ColorDodge => 6,
            BlendMode::ColorBurn => 7,
            BlendMode::HardLight => 8,
            BlendMode::SoftLight => 9,
            BlendMode::Difference => 10,
            BlendMode::Exclusion => 11,
            BlendMode::Hue => 12,
            BlendMode::Saturation => 13,
            BlendMode::Color => 14,
            BlendMode::Luminosity => 15,
            BlendMode::PlusLighter => 16,
        };
        Self {
            options: [4, mode, 0, 0],
            ..Self::opacity(amount)
        }
    }

    #[allow(dead_code)]
    pub fn backdrop(amount: f32) -> Self {
        Self::backdrop_at(amount, [0, 0], [0, 0])
    }

    pub fn backdrop_at(amount: f32, crop_origin: [u32; 2], mask_origin: [u32; 2]) -> Self {
        Self {
            options: [5, 0, 0, 0],
            values: [amount, crop_origin[0] as f32, crop_origin[1] as f32, 0.0],
            color: [mask_origin[0] as f32, mask_origin[1] as f32, 0.0, 0.0],
        }
    }

    pub fn resample(target_size: [u32; 2]) -> Self {
        Self {
            options: [10, 0, 0, 0],
            values: [target_size[0] as f32, target_size[1] as f32, 0.0, 0.0],
            color: [0.0; 4],
        }
    }

    pub fn with_mask(mut self, enabled: bool) -> Self {
        self.options[3] = enabled as u32;
        self
    }

    pub fn overlay(alpha: f32, origin: [i32; 2]) -> Self {
        Self {
            options: [9, 0, 0, 0],
            values: [alpha, origin[0] as f32, origin[1] as f32, 0.0],
            color: [0.0; 4],
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct TargetPool {
    free: Vec<([u32; 2], Target)>,
    in_use: Vec<([u32; 2], Target)>,
    total_bytes: u64,
}

impl TargetPool {
    const MAX_TARGETS: usize = 32;
    const MAX_BYTES: u64 = 32 * 1024 * 1024;

    pub fn reset(&mut self) {
        self.free.append(&mut self.in_use);
    }

    pub fn clear(&mut self) {
        self.free.clear();
        self.in_use.clear();
        self.total_bytes = 0;
    }

    pub fn acquire(&mut self, device: &wgpu::Device, size: [u32; 2]) -> Target {
        if let Some(pos) = self.free.iter().position(|(s, _)| *s == size) {
            let entry = self.free.swap_remove(pos);
            let target = entry.1.clone();
            self.in_use.push(entry);
            return target;
        }
        let target = Target::new(device, size);
        let bytes = u64::from(size[0]).saturating_mul(u64::from(size[1])) * 4;
        let count = self.free.len() + self.in_use.len();
        if count < Self::MAX_TARGETS && self.total_bytes.saturating_add(bytes) <= Self::MAX_BYTES {
            self.total_bytes = self.total_bytes.saturating_add(bytes);
            self.in_use.push((size, target.clone()));
        }
        target
    }
}

#[derive(Debug)]
pub(super) struct Effects {
    bindings: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    replace: wgpu::RenderPipeline,
    over: wgpu::RenderPipeline,
    resample: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    backdrop: wgpu::RenderPipeline,
    opacity_over: wgpu::RenderPipeline,
    opacity_replace: wgpu::RenderPipeline,
}

impl Effects {
    pub fn new(device: &wgpu::Device) -> Self {
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oxreact effect bindings"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                texture_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        min_binding_size: wgpu::BufferSize::new(size_of::<Params>() as u64),
                        has_dynamic_offset: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oxreact effect linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oxreact effect pipeline layout"),
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        let make_shader = |label, wgsl: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            })
        };
        let pipeline_with = |shader: &wgpu::ShaderModule, label, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vertex"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("draw"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SCENE_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let full_wgsl = format!(
            "{}\n{}",
            crate::TEXT_COVERAGE_WGSL,
            include_str!("../../shaders/effects.wgsl")
        );
        let shader = make_shader("oxreact effect shader", &full_wgsl);
        let resample_shader = make_shader(
            "oxreact effect resample shader",
            include_str!("../../shaders/effects_resample.wgsl"),
        );
        let blur_shader = make_shader(
            "oxreact effect blur shader",
            include_str!("../../shaders/effects_blur.wgsl"),
        );
        let backdrop_shader = make_shader(
            "oxreact effect backdrop shader",
            include_str!("../../shaders/effects_backdrop.wgsl"),
        );
        let opacity_shader = make_shader(
            "oxreact effect opacity shader",
            include_str!("../../shaders/effects_opacity.wgsl"),
        );
        let over_blend = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        Self {
            replace: pipeline_with(&shader, "oxreact effect replace", None),
            over: pipeline_with(&shader, "oxreact effect over", over_blend),
            resample: pipeline_with(&resample_shader, "oxreact effect resample", None),
            blur: pipeline_with(&blur_shader, "oxreact effect blur", None),
            backdrop: pipeline_with(&backdrop_shader, "oxreact effect backdrop", None),
            opacity_over: pipeline_with(&opacity_shader, "oxreact effect opacity over", over_blend),
            opacity_replace: pipeline_with(&opacity_shader, "oxreact effect opacity replace", None),
            bindings,
            sampler,
        }
    }

    pub fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &Target,
        inputs: [&wgpu::TextureView; 3],
        params: Params,
        over: bool,
    ) {
        self.draw_in(device, encoder, target, inputs, params, over, None);
    }

    pub fn bind_inputs(
        &self,
        device: &wgpu::Device,
        inputs: [&wgpu::TextureView; 3],
        params: Params,
    ) -> wgpu::BindGroup {
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("oxreact effect parameters"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oxreact effect inputs"),
            layout: &self.bindings,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(inputs[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inputs[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(inputs[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    pub fn draw_into_pass(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        bind: &wgpu::BindGroup,
        params: Params,
        over: bool,
        area: Option<PixelRect>,
    ) {
        if let Some([x, y, width, height]) = area {
            pass.set_scissor_rect(x, y, width, height);
        }
        let pipeline = match (params.options[0], over) {
            (5, false) => &self.backdrop,
            (10, false) => &self.resample,
            (2, false) => &self.blur,
            (0, true) => &self.opacity_over,
            (0, false) => &self.opacity_replace,
            (_, true) => &self.over,
            (_, false) => &self.replace,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_replace_in(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &Target,
        inputs: [&wgpu::TextureView; 3],
        params: Params,
        area: PixelRect,
    ) {
        let bind = self.bind_inputs(device, inputs, params);
        let mut pass = target.pass(encoder, wgpu::LoadOp::Load);
        self.draw_into_pass(&mut pass, &bind, params, false, Some(area));
    }

    /// Like `draw`, limited to `area` of the target when one is given.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_in(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &Target,
        inputs: [&wgpu::TextureView; 3],
        params: Params,
        over: bool,
        area: Option<PixelRect>,
    ) {
        let bind = self.bind_inputs(device, inputs, params);
        let mut pass = target.pass(
            encoder,
            if over {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
            },
        );
        self.draw_into_pass(&mut pass, &bind, params, over, area);
    }

    pub fn filter<'a>(
        &'a self,
        device: &'a wgpu::Device,
        encoder: &'a mut wgpu::CommandEncoder,
        pool: &'a mut TargetPool,
        source: Target,
        size: [u32; 2],
        scale: f32,
        backdrop: bool,
    ) -> Filters<'a> {
        Filters {
            effects: self,
            device,
            encoder,
            pool,
            source,
            size,
            scale,
            backdrop,
        }
    }

    pub fn canvas_text_coverage(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mask: wgpu::Texture,
        paint: oxreact_canvas::TextPaint,
    ) -> wgpu::Texture {
        let mut encoder = device.create_command_encoder(&Default::default());
        let coverage = mask.create_view(&Default::default());
        let target = Target::new(device, [mask.width(), mask.height()]);
        let (params, colors) = match paint {
            oxreact_canvas::TextPaint::Solid(color) => (
                Params {
                    options: [8, 0, 0, 0],
                    color,
                    ..Params::zeroed()
                },
                coverage.clone(),
            ),
            oxreact_canvas::TextPaint::Texture(texture) => (
                Params {
                    options: [8, 1, 0, 0],
                    ..Params::zeroed()
                },
                texture.create_view(&Default::default()),
            ),
        };
        self.draw(
            device,
            &mut encoder,
            &target,
            [&coverage, &colors, &coverage],
            params,
            false,
        );
        queue.submit([encoder.finish()]);
        target.texture
    }

    pub fn canvas_filter(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: wgpu::Texture,
        filters: &[oxreact_types::fragment::Filter],
    ) -> wgpu::Texture {
        let size = [source.width(), source.height()];
        let mut encoder = device.create_command_encoder(&Default::default());
        let view = source.create_view(&Default::default());
        let premultiplied = Target::new(device, size);
        self.draw(
            device,
            &mut encoder,
            &premultiplied,
            [&view; 3],
            Params {
                options: [6, 0, 0, 0],
                ..Params::zeroed()
            },
            false,
        );
        let filters: Vec<_> = filters.iter().copied().map(Filter::from).collect();
        let mut pool = TargetPool::default();
        let filtered = self
            .filter(device, &mut encoder, &mut pool, premultiplied, size, 1.0, false)
            .apply(&filters);
        let straight = Target::new(device, size);
        self.draw(
            device,
            &mut encoder,
            &straight,
            [&filtered.view; 3],
            Params {
                options: [7, 0, 0, 0],
                ..Params::zeroed()
            },
            false,
        );
        queue.submit([encoder.finish()]);
        straight.texture
    }
}

pub(super) struct Filters<'a> {
    effects: &'a Effects,
    device: &'a wgpu::Device,
    encoder: &'a mut wgpu::CommandEncoder,
    pool: &'a mut TargetPool,
    source: Target,
    size: [u32; 2],
    scale: f32,
    backdrop: bool,
}

impl Filters<'_> {
    pub fn apply(mut self, filters: &[Filter]) -> Target {
        for operation in filters {
            match *operation {
                Filter::Blur(sigma) => self.source = self.blur(sigma),
                Filter::DropShadow(shadow) | Filter::TextShadow(shadow) => {
                    let shadow_only = matches!(operation, Filter::TextShadow(_));
                    let sigma = if shadow_only {
                        shadow.blur * 0.5
                    } else {
                        shadow.blur
                    };
                    let blurred = self.blur(sigma);
                    let params = Params {
                        options: [3, shadow_only as u32, 0, 0],
                        values: [
                            shadow.offset.x * self.scale,
                            shadow.offset.y * self.scale,
                            0.0,
                            0.0,
                        ],
                        color: premul(srgb(shadow.color)),
                    };
                    self.source = self.pass(params, &blurred.view);
                }
                _ => {
                    let (kind, value) = match *operation {
                        Filter::Brightness(v) => (1, v.max(0.0)),
                        Filter::Contrast(v) => (2, v.max(0.0)),
                        Filter::Grayscale(v) => (3, v.clamp(0.0, 1.0)),
                        Filter::HueRotate(v) => (4, v),
                        Filter::Invert(v) => (5, v.clamp(0.0, 1.0)),
                        Filter::Opacity(v) => (6, v),
                        Filter::Saturate(v) => (7, v.max(0.0)),
                        Filter::Sepia(v) => (8, v.clamp(0.0, 1.0)),
                        Filter::Blur(_) | Filter::DropShadow(_) | Filter::TextShadow(_) => {
                            unreachable!()
                        }
                    };
                    self.source = self.pass(
                        Params {
                            options: [1, kind, 0, 0],
                            ..Params::opacity(value)
                        },
                        &self.source.view.clone(),
                    );
                }
            }
        }
        self.source
    }

    fn blur(&mut self, sigma: f32) -> Target {
        let scaled_sigma = sigma * self.scale;
        if scaled_sigma <= 0.0 {
            return self.source.clone();
        }
        if scaled_sigma <= 4.0 {
            let mut params = Params {
                options: [2, 0, self.backdrop as u32, 0],
                ..Params::opacity(scaled_sigma)
            };
            let horizontal = self.pass(params, &self.source.view.clone());
            params.options[1] = 1;
            let vertical = self.pool.acquire(self.device, self.size);
            self.effects.draw(
                self.device,
                self.encoder,
                &vertical,
                [&horizontal.view; 3],
                params,
                false,
            );
            return vertical;
        }
        // Progressive 2x hardware-bilinear downsample keeps mobile GPUs (e.g. Adreno)
        // from executing huge full-resolution Gaussian tap loops.
        let mut cur = self.source.clone();
        let mut cur_size = self.size;
        let mut eff_sigma = scaled_sigma;
        let mut steps = 0u32;
        while eff_sigma > 4.0 && steps < 4 && cur_size[0] > 4 && cur_size[1] > 4 {
            let next_size = [cur_size[0].div_ceil(2), cur_size[1].div_ceil(2)];
            let next = self.pool.acquire(self.device, next_size);
            self.effects.draw(
                self.device,
                self.encoder,
                &next,
                [&cur.view; 3],
                Params::resample(next_size),
                false,
            );
            cur = next;
            cur_size = next_size;
            eff_sigma *= 0.5;
            steps += 1;
        }
        let mut params = Params {
            options: [2, 0, self.backdrop as u32, 0],
            ..Params::opacity(eff_sigma)
        };
        let horizontal = self.pool.acquire(self.device, cur_size);
        self.effects.draw(
            self.device,
            self.encoder,
            &horizontal,
            [&cur.view; 3],
            params,
            false,
        );
        params.options[1] = 1;
        let vertical = self.pool.acquire(self.device, cur_size);
        self.effects.draw(
            self.device,
            self.encoder,
            &vertical,
            [&horizontal.view; 3],
            params,
            false,
        );
        let upsampled = self.pool.acquire(self.device, self.size);
        self.effects.draw(
            self.device,
            self.encoder,
            &upsampled,
            [&vertical.view; 3],
            Params::resample(self.size),
            false,
        );
        upsampled
    }

    fn pass(&mut self, params: Params, secondary: &wgpu::TextureView) -> Target {
        let target = self.pool.acquire(self.device, self.size);
        self.effects.draw(
            self.device,
            self.encoder,
            &target,
            [&self.source.view, secondary, secondary],
            params,
            false,
        );
        target
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StaticRenderer, readback_rgba};
    use oxreact_canvas::TextPaint;

    #[test]
    fn canvas_text_uses_the_foreground_to_correct_glyph_coverage() {
        if std::env::var("OXREACT_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let renderer = pollster::block_on(StaticRenderer::headless()).unwrap();
        let device = renderer.device();
        let queue = renderer.queue();
        let upload = |rgba: [u8; 8]| {
            let source = Target::new(device, [2, 1]);
            queue.write_texture(
                source.texture.as_image_copy(),
                &rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: None,
                },
                source.texture.size(),
            );
            source.texture
        };
        let mask = upload([255, 255, 255, 128, 255, 255, 255, 128]);
        let black = renderer.effects.canvas_text_coverage(
            device,
            queue,
            mask.clone(),
            TextPaint::Solid([0.0, 0.0, 0.0, 1.0]),
        );
        assert_eq!(
            readback_rgba(device, queue, &black).unwrap(),
            [0, 0, 0, 125].repeat(2)
        );

        let paint = upload([0, 0, 0, 255, 255, 255, 255, 128]);
        let colored =
            renderer
                .effects
                .canvas_text_coverage(device, queue, mask, TextPaint::Texture(paint));
        assert_eq!(
            readback_rgba(device, queue, &colored).unwrap(),
            [0, 0, 0, 125, 255, 255, 255, 72],
        );
    }
}
