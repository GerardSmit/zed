use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block::ConcreteBlock;
use cocoa::{
    base::{NO, YES},
    foundation::{NSSize, NSUInteger},
    quartzcore::AutoresizingMask,
};
use gpui::{
    AtlasTextureId, BackdropBlur, Background, Bounds, ContentFade, ContentMask, DevicePixels,
    PaintSurface, PaintSurfaceSource, Path, Point, PrimitiveBatch, ScaledPixels, Scene,
    SceneDamage, Size, point, size,
};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use image::RgbaImage;

use core_foundation::base::TCFType;
use core_video::{
    metal_texture::CVMetalTextureGetTexture, metal_texture_cache::CVMetalTextureCache,
    pixel_buffer::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
};
use foreign_types::{ForeignType, ForeignTypeRef};
use metal::{
    CAMetalLayer, CommandQueue, MTLGPUFamily, MTLPixelFormat, MTLResourceOptions, NSRange,
};
use objc::{self, msg_send, sel, sel_impl};
use parking_lot::Mutex;

use std::{
    cell::Cell,
    collections::HashMap,
    ffi::c_void,
    mem,
    mem::MaybeUninit,
    ops::Range,
    ptr, slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

// Exported to metal
pub(crate) type PointF = gpui::Point<f32>;

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// The primitives drawn from `gpui_wgpu`'s WGSL, which `gpui_shader_build` translates into a
/// library of their own.
#[cfg(not(feature = "runtime_shaders"))]
const WGSL_SHADERS_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/wgsl_shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const WGSL_SHADERS_SOURCE_FILE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/wgsl_shaders.metal"));

mod wgsl_shaders {
    include!(concat!(env!("OUT_DIR"), "/wgsl_shaders.rs"));
}

/// The backdrop blur's passes, which `gpui_shader_build` translates from `gpui_wgpu`'s WGSL into
/// a library of their own.
#[cfg(not(feature = "runtime_shaders"))]
const WGSL_PASSES_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/wgsl_passes.metallib"));
#[cfg(feature = "runtime_shaders")]
const WGSL_PASSES_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/wgsl_passes.metal"));

mod wgsl_passes {
    include!(concat!(env!("OUT_DIR"), "/wgsl_passes.rs"));
}

/// WGSL's `GlobalParams`, which every shader translated from WGSL reads.
#[repr(C)]
struct WgslGlobalParams {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

const _: () = assert!(mem::size_of::<WgslGlobalParams>() == wgsl_shaders::GLOBALS_SIZE);
const _: () = assert!(mem::size_of::<gpui::Shape>() == wgsl_shaders::SHAPES_INSTANCE_STRIDE);
const _: () = assert!(mem::size_of::<BackdropParams>() == wgsl_passes::PASS_PARAMS_SIZE);
const _: () = assert!(wgsl_passes::PASS_GLOBALS_SIZE == wgsl_shaders::GLOBALS_SIZE);

/// WGSL's `BackdropParams`, the uniform block every backdrop pass reads.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct BackdropParams {
    bounds: [f32; 4],
    content_mask: [f32; 4],
    content_fade: [f32; 4],
    /// Top left, top right, bottom right, bottom left.
    corner_radii: [f32; 4],
    /// The copied part of the target, in device pixels.
    region: [f32; 4],
    direction: [f32; 2],
    /// The standard deviation at the blur textures' resolution.
    sigma: f32,
    downscale: f32,
    blur_size: [f32; 2],
    opacity: f32,
    _pad: f32,
    /// A glass lens: bezel, largest displacement, rim light strength, light angle. Zero bezel
    /// is no lens.
    glass: [f32; 4],
}
// Use 4x MSAA, all devices support it.
// https://developer.apple.com/documentation/metal/mtldevice/1433355-supportstexturesamplecount
const PATH_SAMPLE_COUNT: u32 = 4;
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
// Path rasterization is scratch work, not a retained full-window image. Reuse one tile.
const PATH_TILE_SIZE: i32 = 512;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub unsafe fn new_renderer(
    context: self::Context,
    _native_window: *mut c_void,
    _native_view: *mut c_void,
    _bounds: gpui::Size<f32>,
    transparent: bool,
) -> Renderer {
    MetalRenderer::new(context, transparent)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<metal::Buffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 128 * 1024,
            buffers: Vec::new(),
        }
    }
}

pub(crate) struct InstanceBuffer {
    metal_buffer: metal::Buffer,
    size: usize,
}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    pub(crate) fn acquire(
        &mut self,
        device: &metal::Device,
        unified_memory: bool,
    ) -> InstanceBuffer {
        let buffer = self.buffers.pop().unwrap_or_else(|| {
            let options = if unified_memory {
                MTLResourceOptions::StorageModeShared
                    // Buffers are write only which can benefit from the combined cache
                    // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            };

            device.new_buffer(self.buffer_size as u64, options)
        });
        InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        }
    }

    pub(crate) fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size && self.buffers.len() < 3 {
            self.buffers.push(buffer.metal_buffer)
        }
    }
}

pub struct MetalRenderer {
    display_buffering: gpui::DisplayBufferingState,
    device: metal::Device,
    layer: Option<metal::MetalLayer>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    command_queue: CommandQueue,
    paths_rasterization_pipeline_state: metal::RenderPipelineState,
    path_sprites_pipeline_state: metal::RenderPipelineState,
    shadows_pipeline_state: metal::RenderPipelineState,
    quads_pipeline_state: metal::RenderPipelineState,
    shapes_pipeline_state: metal::RenderPipelineState,
    underlines_pipeline_state: metal::RenderPipelineState,
    monochrome_sprites_pipeline_state: metal::RenderPipelineState,
    polychrome_sprites_pipeline_state: metal::RenderPipelineState,
    surfaces_pipeline_state: metal::RenderPipelineState,
    layer_surfaces_pipeline_state: metal::RenderPipelineState,
    frame_clear_pipeline_state: metal::RenderPipelineState,
    frame_present_pipeline_state: metal::RenderPipelineState,
    retained_frame: Option<metal::Texture>,
    retained_frame_valid: bool,
    staging_scene: Scene,
    #[cfg(any(test, feature = "test-support"))]
    primitive_upload_bytes: usize,
    frame_failed: Arc<AtomicBool>,
    unit_vertices: metal::Buffer,
    #[allow(clippy::arc_with_non_send_sync)]
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: core_video::metal_texture_cache::CVMetalTextureCache,
    path_intermediate_texture: Option<metal::Texture>,
    path_intermediate_msaa_texture: Option<metal::Texture>,
    path_sample_count: u32,
    /// Cached view layers keyed by the stable `LayerId` emitted by GPUI's scene.
    ///
    /// The scene contains only viewport-sized view layers, and this map is retained against the
    /// current frame before drawing, so scrolling away or closing a surface releases its texture.
    cached_layers: HashMap<u64, CachedLayerTexture>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<metal::Texture>,
    backdrop_pipelines: BackdropPipelines,
    /// The backdrop blur's textures, made on the first blur. See [`BackdropTextures`].
    backdrop_textures: Option<BackdropTextures>,
}

/// The backdrop blur's pipelines, translated from `gpui_wgpu`'s WGSL (`gpui_shader_build`'s
/// `BACKDROP_PASSES`).
struct BackdropPipelines {
    downsample: metal::RenderPipelineState,
    blur: metal::RenderPipelineState,
    composite: metal::RenderPipelineState,
    /// Bilinear and clamped to the edge, as WGPU's; the shaders clamp every read to the region.
    sampler: metal::SamplerState,
}

impl BackdropPipelines {
    fn new(device: &metal::DeviceRef, library: &metal::LibraryRef) -> Self {
        let sampler = metal::SamplerDescriptor::new();
        sampler.set_min_filter(metal::MTLSamplerMinMagFilter::Linear);
        sampler.set_mag_filter(metal::MTLSamplerMinMagFilter::Linear);
        sampler.set_address_mode_s(metal::MTLSamplerAddressMode::ClampToEdge);
        sampler.set_address_mode_t(metal::MTLSamplerAddressMode::ClampToEdge);
        Self {
            downsample: build_backdrop_pass_pipeline_state(
                device,
                library,
                "backdrop_downsample",
                wgsl_passes::BACKDROP_DOWNSAMPLE_VERTEX_ENTRY_POINT,
                wgsl_passes::BACKDROP_DOWNSAMPLE_FRAGMENT_ENTRY_POINT,
            ),
            blur: build_backdrop_pass_pipeline_state(
                device,
                library,
                "backdrop_blur",
                wgsl_passes::BACKDROP_BLUR_VERTEX_ENTRY_POINT,
                wgsl_passes::BACKDROP_BLUR_FRAGMENT_ENTRY_POINT,
            ),
            composite: build_pipeline_state(
                device,
                library,
                "backdrop_composite",
                wgsl_passes::BACKDROP_COMPOSITE_VERTEX_ENTRY_POINT,
                wgsl_passes::BACKDROP_COMPOSITE_FRAGMENT_ENTRY_POINT,
                MTLPixelFormat::BGRA8Unorm,
                false,
            ),
            sampler: device.new_sampler(&sampler),
        }
    }
}

/// The backdrop blur's copy of its target and the two textures its passes ping-pong between, at
/// half the copy's size (`gpui::backdrop_blur_texture_size`): 1.5 × the target's bytes, about
/// 12 MB for a 1440p window. Made on the first blur, grown to the largest target blurred since,
/// dropped when the drawable's size changes.
struct BackdropTextures {
    width: u32,
    height: u32,
    blur_width: u32,
    blur_height: u32,
    copy: metal::Texture,
    blur_a: metal::Texture,
    blur_b: metal::Texture,
}

struct CachedLayerTexture {
    texture: metal::Texture,
    width: u64,
    height: u64,
    valid: bool,
}

#[repr(C)]
pub struct PathRasterizationVertex {
    pub xy_position: Point<ScaledPixels>,
    pub st_position: Point<f32>,
    pub color: Background,
    pub bounds: Bounds<ScaledPixels>,
    pub fade: ContentFade<ScaledPixels>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>, transparent: bool) -> Self {
        let device = Self::create_device();

        let layer = metal::MetalLayer::new();
        layer.set_device(&device);
        layer.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.set_opaque(!transparent);
        layer.set_maximum_drawable_count(
            gpui::DisplayBufferingState::new(gpui::display_buffering()).drawable_count(),
        );
        // Allow texture reading for visual tests (captures screenshots without ScreenCaptureKit)
        #[cfg(any(test, feature = "test-support"))]
        layer.set_framebuffer_only(false);
        unsafe {
            let _: () = msg_send![&*layer, setAllowsNextDrawableTimeout: NO];
            let _: () = msg_send![&*layer, setNeedsDisplayOnBoundsChange: YES];
            let _: () = msg_send![
                &*layer,
                setAutoresizingMask: AutoresizingMask::WIDTH_SIZABLE
                    | AutoresizingMask::HEIGHT_SIZABLE
            ];
        }

        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Self {
        let device = Self::create_device();
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    fn create_device() -> metal::Device {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(d) = metal::Device::all()
            .into_iter()
            .min_by_key(|d| (d.is_removable(), !d.is_low_power()))
        {
            d
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            metal::Device::system_default().unwrap_or_else(|| {
                log::error!("unable to access a compatible graphics device");
                std::process::exit(1);
            })
        }
    }

    fn new_internal(
        device: metal::Device,
        layer: Option<metal::MetalLayer>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Self {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .new_library_with_source(&SHADERS_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building metal library");
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .new_library_with_data(SHADERS_METALLIB)
            .expect("error building metal library");
        #[cfg(feature = "runtime_shaders")]
        let wgsl_library = device
            .new_library_with_source(WGSL_SHADERS_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building the metal library translated from WGSL");
        #[cfg(not(feature = "runtime_shaders"))]
        let wgsl_library = device
            .new_library_with_data(WGSL_SHADERS_METALLIB)
            .expect("error building the metal library translated from WGSL");
        #[cfg(feature = "runtime_shaders")]
        let passes_library = device
            .new_library_with_source(WGSL_PASSES_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building the backdrop passes translated from WGSL");
        #[cfg(not(feature = "runtime_shaders"))]
        let passes_library = device
            .new_library_with_data(WGSL_PASSES_METALLIB)
            .expect("error building the backdrop passes translated from WGSL");
        let backdrop_pipelines = BackdropPipelines::new(&device, &passes_library);

        fn to_float2_bits(point: PointF) -> u64 {
            let mut output = point.y.to_bits() as u64;
            output <<= 32;
            output |= point.x.to_bits() as u64;
            output
        }

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        let is_unified_memory = device.has_unified_memory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supports_family(MTLGPUFamily::Apple1);

        let unit_vertices = [
            to_float2_bits(point(0., 0.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(1., 1.)),
        ];
        let unit_vertices = device.new_buffer_with_data(
            unit_vertices.as_ptr() as *const c_void,
            mem::size_of_val(&unit_vertices) as u64,
            if is_unified_memory {
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            },
        );

        let paths_rasterization_pipeline_state = build_path_rasterization_pipeline_state(
            &device,
            &library,
            "paths_rasterization",
            "path_rasterization_vertex",
            "path_rasterization_fragment",
            MTLPixelFormat::BGRA8Unorm,
            PATH_SAMPLE_COUNT,
        );
        let path_sprites_pipeline_state = build_path_sprite_pipeline_state(
            &device,
            &library,
            "path_sprites",
            "path_sprite_vertex",
            "path_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let shapes_pipeline_state = build_pipeline_state(
            &device,
            &wgsl_library,
            "shapes",
            wgsl_shaders::SHAPES_VERTEX_ENTRY_POINT,
            wgsl_shaders::SHAPES_FRAGMENT_ENTRY_POINT,
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        );
        let layer_surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "layer_surfaces",
            "surface_vertex",
            "layer_surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        );

        let frame_pipeline = |label, fragment| {
            let descriptor = metal::RenderPipelineDescriptor::new();
            descriptor.set_label(label);
            let vertex = library
                .get_function("retained_frame_vertex", None)
                .expect("missing retained frame vertex shader");
            let fragment = library
                .get_function(fragment, None)
                .expect("missing retained frame fragment shader");
            descriptor.set_vertex_function(Some(&vertex));
            descriptor.set_fragment_function(Some(&fragment));
            let attachment = descriptor.color_attachments().object_at(0).unwrap();
            attachment.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            // Clearing transparent damage and presenting premultiplied pixels must overwrite.
            attachment.set_blending_enabled(false);
            device
                .new_render_pipeline_state(&descriptor)
                .expect("could not create retained frame pipeline")
        };
        let frame_clear_pipeline_state = frame_pipeline("frame clear", "retained_frame_clear");
        let frame_present_pipeline_state =
            frame_pipeline("frame present", "retained_frame_present");

        let command_queue = device.new_command_queue();
        let sprite_atlas = Arc::new(MetalAtlas::new(device.clone(), is_apple_gpu));
        let core_video_texture_cache =
            CVMetalTextureCache::new(None, device.clone(), None).unwrap();

        Self {
            display_buffering: gpui::DisplayBufferingState::new(gpui::display_buffering()),
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            command_queue,
            paths_rasterization_pipeline_state,
            path_sprites_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            shapes_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            layer_surfaces_pipeline_state,
            frame_clear_pipeline_state,
            frame_present_pipeline_state,
            retained_frame: None,
            retained_frame_valid: false,
            staging_scene: Scene::default(),
            #[cfg(any(test, feature = "test-support"))]
            primitive_upload_bytes: 0,
            frame_failed: Arc::new(AtomicBool::new(false)),
            unit_vertices,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            path_intermediate_texture: None,
            path_intermediate_msaa_texture: None,
            path_sample_count: PATH_SAMPLE_COUNT,
            cached_layers: HashMap::new(),
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
            backdrop_pipelines,
            backdrop_textures: None,
        }
    }

    /// Whether this renderer draws `PaintSurfaceSource::BackdropBlur` live. Every frame is drawn
    /// into the retained frame (or a layer's texture) and copied to the drawable afterwards, so
    /// the blur reads a texture of its own and the layer can stay `framebufferOnly`.
    pub fn supports_backdrop_blur(&self) -> bool {
        true
    }

    pub fn layer(&self) -> Option<&metal::MetalLayerRef> {
        self.layer.as_ref().map(|l| l.as_ref())
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|l| l.as_ptr())
            .unwrap_or(ptr::null_mut())
    }

    /// Actual scratch allocation, for GPU memory regression tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn path_scratch_size(&self) -> Option<Size<DevicePixels>> {
        self.path_intermediate_texture.as_ref().map(|texture| {
            size(
                DevicePixels(texture.width() as i32),
                DevicePixels(texture.height() as i32),
            )
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn primitive_upload_bytes(&self) -> usize {
        self.primitive_upload_bytes
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.set_presents_with_transaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if self.backdrop_textures.as_ref().is_some_and(|textures| {
            textures.width != size.width.0.max(1) as u32
                || textures.height != size.height.0.max(1) as u32
        }) {
            self.backdrop_textures = None;
        }
        if self.retained_frame.as_ref().is_some_and(|texture| {
            texture.width() != size.width.0.max(0) as u64
                || texture.height() != size.height.0.max(0) as u64
        }) {
            self.retained_frame = None;
            self.retained_frame_valid = false;
        }
        if let Some(layer) = &self.layer {
            let ns_size = NSSize {
                width: size.width.0 as f64,
                height: size.height.0 as f64,
            };
            unsafe {
                let _: () = msg_send![
                    layer.as_ref(),
                    setDrawableSize: ns_size
                ];
            }
        }
    }

    fn update_path_intermediate_textures(&mut self, size: Size<DevicePixels>) {
        // We are uncertain when this happens, but sometimes size can be 0 here. Most likely before
        // the layout pass on window creation. Zero-sized texture creation causes SIGABRT.
        // https://github.com/zed-industries/zed/issues/36229
        if size.width.0 <= 0 || size.height.0 <= 0 {
            return;
        }

        if self
            .path_intermediate_texture
            .as_ref()
            .is_some_and(|texture| {
                texture.width() == size.width.0 as u64 && texture.height() == size.height.0 as u64
            })
        {
            return;
        }
        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        self.path_intermediate_texture = Some(self.device.new_texture(&texture_descriptor));

        if self.path_sample_count > 1 {
            // https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus
            // Rendering MSAA textures are done in a single pass, so we can use memory-less storage on Apple Silicon
            let storage_mode = if self.is_apple_gpu {
                metal::MTLStorageMode::Memoryless
            } else {
                metal::MTLStorageMode::Private
            };

            let msaa_descriptor = texture_descriptor;
            msaa_descriptor.set_texture_type(metal::MTLTextureType::D2Multisample);
            msaa_descriptor.set_storage_mode(storage_mode);
            msaa_descriptor.set_sample_count(self.path_sample_count as _);
            self.path_intermediate_msaa_texture = Some(self.device.new_texture(&msaa_descriptor));
        } else {
            self.path_intermediate_msaa_texture = None;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        if self.opaque == transparent {
            self.retained_frame_valid = false;
        }
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.set_opaque(!transparent);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        // Metal returns autoreleased drawables and encoders. Drain them every frame rather
        // than retaining them until AppKit happens to drain its outer event-loop pool.
        objc::rc::autoreleasepool(|| self.draw_inner(scene));
    }

    fn draw_inner(&mut self, scene: &Scene) {
        self.retain_scene_layers(scene);
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Apply device preferences before acquiring a drawable, including to existing windows.
        self.display_buffering.set_mode(gpui::display_buffering());
        let drawable_count = self.display_buffering.drawable_count();
        if layer.maximum_drawable_count() != drawable_count {
            layer.set_maximum_drawable_count(drawable_count);
        }
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let acquisition_start = std::time::Instant::now();
        let drawable = if let Some(drawable) = layer.next_drawable() {
            drawable
        } else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                viewport_size
            );
            self.retained_frame_valid = false;
            return;
        };

        self.display_buffering
            .observe_wait(acquisition_start, acquisition_start.elapsed());
        let (command_buffer, frame) = match self.render_retained_frame(scene, viewport_size) {
            Ok(frame) => frame,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        // CAMetalLayer drawables rotate; only our own texture retains the preceding frame.
        self.present_retained_frame(&command_buffer, &frame, drawable.texture(), viewport_size);

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.wait_until_scheduled();
            drawable.present();
        } else {
            command_buffer.present_drawable(drawable);
            command_buffer.commit();
        }
    }

    fn present_retained_frame(
        &self,
        command_buffer: &metal::CommandBufferRef,
        frame: &metal::TextureRef,
        target: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) {
        let encoder = new_command_encoder_for_texture(
            command_buffer,
            target,
            viewport_size,
            Some(metal::MTLClearColor::new(0., 0., 0., 0.)),
        );
        encoder.set_render_pipeline_state(&self.frame_present_pipeline_state);
        encoder.set_fragment_texture(0, Some(frame));
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();
    }

    fn render_retained_frame(
        &mut self,
        scene: &Scene,
        viewport_size: Size<DevicePixels>,
    ) -> Result<(metal::CommandBuffer, metal::Texture)> {
        anyhow::ensure!(
            viewport_size.width.0 > 0 && viewport_size.height.0 > 0,
            "invalid retained frame size: {viewport_size:?}"
        );
        if self.retained_frame.as_ref().is_none_or(|texture| {
            texture.width() != viewport_size.width.0 as u64
                || texture.height() != viewport_size.height.0 as u64
        }) {
            let descriptor = metal::TextureDescriptor::new();
            descriptor.set_width(viewport_size.width.0 as u64);
            descriptor.set_height(viewport_size.height.0 as u64);
            descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            self.retained_frame = Some(self.device.new_texture(&descriptor));
            self.retained_frame_valid = false;
        }
        if self.frame_failed.swap(false, Ordering::AcqRel) {
            self.retained_frame_valid = false;
            for layer in self.cached_layers.values_mut() {
                layer.valid = false;
            }
        }
        let damage = if self.retained_frame_valid {
            scene.damage
        } else {
            SceneDamage::Full
        };
        self.retained_frame_valid = false;
        let frame = self
            .retained_frame
            .as_ref()
            .expect("retained frame was allocated")
            .clone();
        let command_buffer =
            self.render_frame(scene, &frame, viewport_size, damage, self.opaque)?;
        self.retained_frame_valid = true;
        Ok((command_buffer, frame))
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
        damage: SceneDamage,
        opaque: bool,
    ) -> Result<metal::CommandBuffer> {
        self.render_scene_layers(scene)?;
        #[cfg(any(test, feature = "test-support"))]
        {
            self.primitive_upload_bytes = 0;
        }
        if damage.pixel_bounds(viewport_size).is_none() {
            return Ok(self.command_queue.new_command_buffer().to_owned());
        }
        let mut staged = std::mem::take(&mut self.staging_scene);
        let scene = if matches!(damage, SceneDamage::Full) {
            scene
        } else {
            scene.copy_primitives_for_damage(damage, &mut staged);
            &staged
        };
        let result = (|| {
            let mut writer = InstanceBufferWriter::new(
                &self.device,
                &self.instance_buffer_pool,
                self.is_unified_memory,
            );
            let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "scene too large: {} paths, {} shadows, {} quads, {} shapes, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.shapes.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
            #[cfg(any(test, feature = "test-support"))]
            {
                self.primitive_upload_bytes = writer.offset;
            }
            let command_buffer = self.draw_primitives_to_texture(
                scene,
                &instance_bindings,
                &mut writer,
                texture,
                viewport_size,
                damage,
                opaque,
            )?;

            let instance_buffer_pool = self.instance_buffer_pool.clone();
            let instance_buffer = Cell::new(Some(writer.finish()));
            let frame_failed = self.frame_failed.clone();
            let block = ConcreteBlock::new(move |buffer: &metal::CommandBufferRef| {
                if buffer.status() == metal::MTLCommandBufferStatus::Error {
                    frame_failed.store(true, Ordering::Release);
                    log::error!("Metal frame failed; invalidating retained pixels");
                }
                if let Some(instance_buffer) = instance_buffer.take() {
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            });
            let block = block.copy();
            command_buffer.add_completed_handler(&block);

            Ok(command_buffer)
        })();
        self.staging_scene = staged;
        result
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = layer
            .next_drawable()
            .ok_or_else(|| anyhow::anyhow!("Failed to get drawable for render_to_image"))?;

        let command_buffer = self.render_frame(
            scene,
            drawable.texture(),
            viewport_size,
            SceneDamage::Full,
            self.opaque,
        )?;

        // Commit and wait for completion without presenting
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(drawable.texture())
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        self.render_scene_image(scene, size, false)
    }

    /// Exercise the window's retained rendering and presentation path without a drawable.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_retained_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        self.render_scene_image(scene, size, true)
    }

    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    fn render_scene_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        retained: bool,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Create an offscreen texture as render target
        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Managed);
        let target_texture = self.device.new_texture(&texture_descriptor);

        let command_buffer = if retained {
            let (command_buffer, frame) = self.render_retained_frame(scene, size)?;
            self.present_retained_frame(&command_buffer, &frame, &target_texture, size);
            command_buffer
        } else {
            self.render_frame(scene, &target_texture, size, SceneDamage::Full, self.opaque)?
        };

        // On discrete GPUs (non-unified memory), Managed textures require an
        // explicit blit synchronize before the CPU can read back the rendered
        // data. Without this, get_bytes returns stale zeros.
        if !self.is_unified_memory {
            let blit = command_buffer.new_blit_command_encoder();
            blit.synchronize_resource(&target_texture);
            blit.end_encoding();
        }

        // Commit and wait for completion
        command_buffer.commit();
        command_buffer.wait_until_completed();

        anyhow::ensure!(
            command_buffer.status() == metal::MTLCommandBufferStatus::Completed,
            "Metal image rendering failed"
        );

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
            texture.width() != size.width.0 as u64 || texture.height() != size.height.0 as u64
        });
        if needs_new_target {
            let texture_descriptor = metal::TextureDescriptor::new();
            texture_descriptor.set_width(size.width.0 as u64);
            texture_descriptor.set_height(size.height.0 as u64);
            texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            texture_descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            self.headless_render_target = Some(self.device.new_texture(&texture_descriptor));
        }
        let target_texture = self
            .headless_render_target
            .clone()
            .expect("just ensured the render target exists");

        let command_buffer =
            self.render_frame(scene, &target_texture, size, SceneDamage::Full, self.opaque)?;

        // Commit without waiting, mirroring presentation to a real window where
        // the CPU doesn't block on the GPU.
        command_buffer.commit();
        Ok(())
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        writer: &mut InstanceBufferWriter,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
        damage: SceneDamage,
        opaque: bool,
    ) -> Result<metal::CommandBuffer> {
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue.new_command_buffer();
        let alpha = if opaque { 1. } else { 0. };

        for damage_bounds in damage.pixel_rects(viewport_size) {
            let region =
                SceneDamage::Partial(damage_bounds.map(|pixel| ScaledPixels(pixel.0 as f32)));
            let path_bounds = scene
                .path_bounds_for_damage(region, 0..scene.paths.len())
                .and_then(|bounds| SceneDamage::Partial(bounds).pixel_bounds(viewport_size));
            let extent = |value: f32| {
                let pixels = (value as i32).min(PATH_TILE_SIZE);
                // Small animation changes should not allocate a differently sized texture each frame.
                let pixels = if !matches!(damage, SceneDamage::Full) {
                    ((pixels + 63) / 64) * 64
                } else {
                    pixels
                };
                DevicePixels(pixels.min(PATH_TILE_SIZE))
            };
            let scratch_size =
                path_bounds.map_or(size(DevicePixels(0), DevicePixels(0)), |bounds| {
                    size(
                        extent(bounds.size.width.0 as f32),
                        extent(bounds.size.height.0 as f32),
                    )
                });
            self.update_path_intermediate_textures(scratch_size);
            let scissor = metal::MTLScissorRect {
                x: damage_bounds.origin.x.0 as u64,
                y: damage_bounds.origin.y.0 as u64,
                width: damage_bounds.size.width.0 as u64,
                height: damage_bounds.size.height.0 as u64,
            };

            let mut command_encoder = new_command_encoder_for_texture(
                command_buffer,
                texture,
                viewport_size,
                matches!(damage, SceneDamage::Full)
                    .then(|| metal::MTLClearColor::new(0., 0., 0., alpha)),
            );
            command_encoder.set_scissor_rect(scissor);
            if !matches!(damage, SceneDamage::Full) {
                command_encoder.set_render_pipeline_state(&self.frame_clear_pipeline_state);
                let clear_color = [0f32, 0., 0., alpha as f32];
                command_encoder.set_fragment_bytes(
                    0,
                    mem::size_of_val(&clear_color) as u64,
                    clear_color.as_ptr().cast(),
                );
                command_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
            }

            for batch in scene.batches_for_damage(region) {
                match batch {
                    PrimitiveBatch::Shadows(range) => {
                        self.draw_shadows(range, instance_bindings, viewport_size, command_encoder)
                    }
                    PrimitiveBatch::Quads(range) => {
                        self.draw_quads(range, instance_bindings, viewport_size, command_encoder)
                    }
                    PrimitiveBatch::Shapes(range) => {
                        self.draw_shapes(range, instance_bindings, viewport_size, command_encoder)
                    }
                    PrimitiveBatch::Paths(range) => {
                        let Some(bounds) = scene
                            .path_bounds_for_damage(region, range.clone())
                            .and_then(|bounds| {
                                SceneDamage::Partial(bounds).pixel_bounds(viewport_size)
                            })
                        else {
                            continue;
                        };
                        let paths = &scene.paths[range];
                        let left = bounds.origin.x.0;
                        let top = bounds.origin.y.0;
                        let right = bounds.right().0;
                        let bottom = bounds.bottom().0;
                        for y in (top..bottom).step_by(PATH_TILE_SIZE as usize) {
                            for x in (left..right).step_by(PATH_TILE_SIZE as usize) {
                                let tile = Bounds::new(
                                    point(ScaledPixels(x as f32), ScaledPixels(y as f32)),
                                    size(
                                        ScaledPixels((right - x).min(PATH_TILE_SIZE) as f32),
                                        ScaledPixels((bottom - y).min(PATH_TILE_SIZE) as f32),
                                    ),
                                );
                                if !paths.iter().any(|path| {
                                    nonempty_bounds(path.clipped_bounds().intersect(&tile))
                                }) {
                                    continue;
                                }
                                command_encoder.end_encoding();
                                self.draw_paths_to_intermediate(
                                    paths,
                                    writer,
                                    tile,
                                    command_buffer,
                                )?;
                                command_encoder = new_command_encoder_for_texture(
                                    command_buffer,
                                    texture,
                                    viewport_size,
                                    None,
                                );
                                command_encoder.set_scissor_rect(scissor);
                                if let Err(error) = self.draw_paths_from_intermediate(
                                    tile,
                                    writer,
                                    viewport_size,
                                    command_encoder,
                                ) {
                                    command_encoder.end_encoding();
                                    return Err(error);
                                }
                            }
                        }
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_underlines(
                        range,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                        .draw_monochrome_sprites(
                            texture_id,
                            range,
                            instance_bindings,
                            viewport_size,
                            command_encoder,
                        ),
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                        .draw_polychrome_sprites(
                            texture_id,
                            range,
                            instance_bindings,
                            viewport_size,
                            command_encoder,
                        ),
                    PrimitiveBatch::Surfaces(range) => {
                        let surfaces = &scene.surfaces[range.clone()];
                        let mut start = 0;
                        for (index, surface) in surfaces.iter().enumerate() {
                            let PaintSurfaceSource::BackdropBlur(blur) = &surface.source else {
                                continue;
                            };
                            // Over an effect layer's cut-out the platform layer blurs.
                            if blur.over_layer {
                                continue;
                            }
                            self.draw_surfaces(
                                &surfaces[start..index],
                                range.start + start,
                                instance_bindings,
                                viewport_size,
                                command_encoder,
                            );
                            start = index + 1;
                            // The blur reads what the target holds so far, outside this pass.
                            command_encoder.end_encoding();
                            let params = self.blur_backdrop(command_buffer, texture, surface, blur);
                            command_encoder = new_command_encoder_for_texture(
                                command_buffer,
                                texture,
                                viewport_size,
                                None,
                            );
                            command_encoder.set_scissor_rect(scissor);
                            if let Some(params) = params {
                                self.composite_backdrop(&params, viewport_size, command_encoder);
                            }
                        }
                        self.draw_surfaces(
                            &surfaces[start..],
                            range.start + start,
                            instance_bindings,
                            viewport_size,
                            command_encoder,
                        )
                    }
                    PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
                }
            }

            command_encoder.end_encoding();
        }

        Ok(command_buffer.to_owned())
    }

    fn retain_scene_layers(&mut self, scene: &Scene) {
        let mut live = std::collections::HashSet::new();
        fn collect(scene: &Scene, live: &mut std::collections::HashSet<u64>) {
            for layer in &scene.layers {
                live.insert(layer.id.0);
                if let Some(scene) = layer.scene.as_deref() {
                    collect(scene, live);
                }
            }
        }
        collect(scene, &mut live);
        self.cached_layers.retain(|id, _| live.contains(id));
    }

    /// Render dirty cached view layers before the main pass composites them.
    ///
    /// Commands on the shared queue execute in order; completion handlers retain each layer's
    /// instance buffer until the GPU finishes and invalidate cached pixels on failure.
    fn render_scene_layers(&mut self, scene: &Scene) -> Result<()> {
        for layer in &scene.layers {
            if layer.size.width.0 <= 0 || layer.size.height.0 <= 0 {
                continue;
            }
            let width = layer.size.width.0 as u64;
            let height = layer.size.height.0 as u64;
            let recreate = self
                .cached_layers
                .get(&layer.id.0)
                .is_none_or(|cached| cached.width != width || cached.height != height);
            if recreate {
                let descriptor = metal::TextureDescriptor::new();
                descriptor.set_width(width);
                descriptor.set_height(height);
                descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
                descriptor.set_usage(
                    metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
                );
                descriptor.set_storage_mode(metal::MTLStorageMode::Private);
                self.cached_layers.insert(
                    layer.id.0,
                    CachedLayerTexture {
                        texture: self.device.new_texture(&descriptor),
                        width,
                        height,
                        valid: false,
                    },
                );
            }

            let valid = self
                .cached_layers
                .get(&layer.id.0)
                .is_some_and(|layer| layer.valid);
            if !layer.needs_render && valid {
                if let Some(scene) = layer.scene.as_deref() {
                    self.render_scene_layers(scene)?;
                }
                continue;
            }
            let Some(layer_scene) = layer.scene.as_deref() else {
                continue;
            };
            let texture = self
                .cached_layers
                .get(&layer.id.0)
                .expect("the layer texture was ensured above")
                .texture
                .clone();
            let damage = if valid {
                layer_scene.damage
            } else {
                SceneDamage::Full
            };
            let command_buffer =
                match self.render_frame(layer_scene, &texture, layer.size, damage, false) {
                    Ok(command_buffer) => command_buffer,
                    Err(error) => {
                        self.cached_layers.remove(&layer.id.0);
                        return Err(error);
                    }
                };
            command_buffer.commit();
            if let Some(layer) = self.cached_layers.get_mut(&layer.id.0) {
                layer.valid = true;
            }
        }
        Ok(())
    }

    fn draw_paths_to_intermediate(
        &self,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        tile: Bounds<ScaledPixels>,
        command_buffer: &metal::CommandBufferRef,
    ) -> Result<bool> {
        if paths.is_empty() {
            return Ok(false);
        }
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        let mut vertices = Vec::new();
        for path in paths {
            if !nonempty_bounds(path.clipped_bounds().intersect(&tile)) {
                continue;
            }
            let mut bounds = path.bounds.intersect(&path.content_mask.bounds);
            bounds.origin = bounds.origin - tile.origin;
            // The tile is its own space, and the fade is evaluated in it: moved with the vertices.
            let mut fade = path.content_mask.fade;
            fade.shift(ScaledPixels(0.) - tile.origin.y);
            vertices.extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                xy_position: v.xy_position - tile.origin,
                st_position: v.st_position,
                color: path.color,
                bounds,
                fade,
            }));
        }
        let viewport_size = size(
            DevicePixels(intermediate_texture.width() as i32),
            DevicePixels(intermediate_texture.height() as i32),
        );
        let vertex_instance_bindings = writer.write(&vertices)?;

        let render_pass_descriptor = metal::RenderPassDescriptor::new();
        let color_attachment = render_pass_descriptor
            .color_attachments()
            .object_at(0)
            .unwrap();
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(metal::MTLClearColor::new(0., 0., 0., 0.));

        if let Some(msaa_texture) = &self.path_intermediate_msaa_texture {
            color_attachment.set_texture(Some(msaa_texture));
            color_attachment.set_resolve_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::MultisampleResolve);
        } else {
            color_attachment.set_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::Store);
        }

        let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
        command_encoder.set_render_pipeline_state(&self.paths_rasterization_pipeline_state);
        command_encoder.set_vertex_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            PathRasterizationInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.draw_primitives(
            metal::MTLPrimitiveType::Triangle,
            0,
            vertices.len() as u64,
        );

        command_encoder.end_encoding();
        Ok(true)
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.shadows_pipeline_state);
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            ShadowInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            shadows.len() as u64,
            shadows.start as u64,
        );
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.quads_pipeline_state);
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            QuadInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            quads.len() as u64,
            quads.start as u64,
        );
    }

    fn draw_shapes(
        &self,
        shapes: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if shapes.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.shapes_pipeline_state);
        bind_wgsl_inputs(
            command_encoder,
            &instance_bindings.shapes,
            shapes.end * mem::size_of::<gpui::Shape>(),
            viewport_size,
        );
        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::TriangleStrip,
            0,
            4,
            shapes.len() as u64,
            shapes.start as u64,
        );
    }

    fn draw_paths_from_intermediate(
        &self,
        tile: Bounds<ScaledPixels>,
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) -> Result<()> {
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        command_encoder.set_render_pipeline_state(&self.path_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.set_fragment_texture(
            SpriteInputIndex::AtlasTexture as u64,
            Some(intermediate_texture),
        );

        // Each pixel belongs to one integer-aligned tile, so transparent paths are composited
        // exactly once, including across tile seams. Empty pixels in the tile are transparent.
        let sprites = [PathSprite {
            bounds: tile,
            texture_bounds: Bounds::new(
                tile.origin,
                size(
                    ScaledPixels(intermediate_texture.width() as f32),
                    ScaledPixels(intermediate_texture.height() as f32),
                ),
            ),
        }];

        let sprite_instance_bindings = writer.write(&sprites)?;
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&sprite_instance_bindings.buffer),
            sprite_instance_bindings.offset as u64,
        );

        command_encoder.draw_primitives_instanced(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
        );
        Ok(())
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.underlines_pipeline_state);
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            UnderlineInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            underlines.len() as u64,
            underlines.start as u64,
        );
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.monochrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.polychrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    /// Blurs what `target` holds under `surface` so far, as `gpui_wgpu`'s `blur_backdrop` does:
    /// copies the region ([`BackdropBlur::region`]) out of the target, downsamples it into blur
    /// texture A, and blurs it A → B horizontally and B → A vertically. Returns the params
    /// [`Self::composite_backdrop`] draws A with, or `None` when none of the surface is on
    /// screen. The frame is drawn whole while it has a blur (`scene_damage` makes its damage
    /// full), so the copy never holds a stale part of the region.
    fn blur_backdrop(
        &mut self,
        command_buffer: &metal::CommandBufferRef,
        target: &metal::TextureRef,
        surface: &PaintSurface,
        blur: &BackdropBlur,
    ) -> Option<BackdropParams> {
        let (width, height) = (target.width() as u32, target.height() as u32);
        self.ensure_backdrop_textures(width, height);
        let textures = self.backdrop_textures.as_ref()?;
        let region = blur.region(
            surface,
            (width, height),
            (textures.blur_width, textures.blur_height),
        )?;
        let gpui::BackdropRegion {
            x0,
            y0,
            x1,
            y1,
            downscale,
            ..
        } = region;

        let origin = metal::MTLOrigin {
            x: x0 as u64,
            y: y0 as u64,
            z: 0,
        };
        let blit = command_buffer.new_blit_command_encoder();
        blit.copy_from_texture(
            target,
            0,
            0,
            origin,
            metal::MTLSize {
                width: (x1 - x0) as u64,
                height: (y1 - y0) as u64,
                depth: 1,
            },
            &textures.copy,
            0,
            0,
            origin,
        );
        blit.end_encoding();

        let fade = surface.content_mask.fade;
        let radii = blur.corner_radii;
        let bounds = |bounds: Bounds<ScaledPixels>| {
            [
                bounds.origin.x.0,
                bounds.origin.y.0,
                bounds.size.width.0,
                bounds.size.height.0,
            ]
        };
        let params = BackdropParams {
            bounds: bounds(surface.bounds),
            content_mask: bounds(surface.content_mask.bounds),
            content_fade: [fade.top.0, fade.top_len.0, fade.bottom.0, fade.bottom_len.0],
            corner_radii: [
                radii.top_left.0,
                radii.top_right.0,
                radii.bottom_right.0,
                radii.bottom_left.0,
            ],
            region: [x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32],
            direction: [0., 0.],
            sigma: region.low_sigma,
            downscale: downscale as f32,
            blur_size: [textures.blur_width as f32, textures.blur_height as f32],
            opacity: blur.opacity,
            _pad: 0.,
            glass: blur.lens.map_or([0.; 4], |lens| {
                [lens.bezel.0, lens.displacement.0, lens.specular, lens.light_angle]
            }),
        };
        let [scissor_x, scissor_y, scissor_width, scissor_height] = region.scissor;
        let scissor = metal::MTLScissorRect {
            x: scissor_x as u64,
            y: scissor_y as u64,
            width: scissor_width as u64,
            height: scissor_height as u64,
        };
        let blur_size = size(
            DevicePixels(textures.blur_width as i32),
            DevicePixels(textures.blur_height as i32),
        );
        let pipelines = &self.backdrop_pipelines;
        for (pipeline, params, source, destination) in [
            (
                &pipelines.downsample,
                params,
                &textures.copy,
                &textures.blur_a,
            ),
            (
                &pipelines.blur,
                BackdropParams {
                    direction: [1., 0.],
                    ..params
                },
                &textures.blur_a,
                &textures.blur_b,
            ),
            (
                &pipelines.blur,
                BackdropParams {
                    direction: [0., 1.],
                    ..params
                },
                &textures.blur_b,
                &textures.blur_a,
            ),
        ] {
            let encoder =
                new_command_encoder_for_texture(command_buffer, destination, blur_size, None);
            encoder.set_scissor_rect(scissor);
            encoder.set_render_pipeline_state(pipeline);
            bind_backdrop_inputs(encoder, &params, source, &pipelines.sampler, blur_size);
            encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
            encoder.end_encoding();
        }
        Some(params)
    }

    /// Draws the blur [`Self::blur_backdrop`] left in blur texture A through the surface's
    /// corners, content mask, fade and opacity.
    fn composite_backdrop(
        &self,
        params: &BackdropParams,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        let Some(textures) = &self.backdrop_textures else {
            return;
        };
        command_encoder.set_render_pipeline_state(&self.backdrop_pipelines.composite);
        bind_backdrop_inputs(
            command_encoder,
            params,
            &textures.blur_a,
            &self.backdrop_pipelines.sampler,
            viewport_size,
        );
        command_encoder.draw_primitives(metal::MTLPrimitiveType::TriangleStrip, 0, 4);
    }

    /// Makes [`Self::backdrop_textures`] fit a `width` × `height` target, growing them to the
    /// largest target blurred since they were made.
    fn ensure_backdrop_textures(&mut self, width: u32, height: u32) {
        let (mut width, mut height) = (width.max(1), height.max(1));
        if let Some(textures) = &self.backdrop_textures {
            if textures.width >= width && textures.height >= height {
                return;
            }
            width = width.max(textures.width);
            height = height.max(textures.height);
        }
        let (blur_width, blur_height) = gpui::backdrop_blur_texture_size(width, height);
        let texture = |width: u32, height: u32, usage: metal::MTLTextureUsage| {
            let descriptor = metal::TextureDescriptor::new();
            descriptor.set_width(width as u64);
            descriptor.set_height(height as u64);
            descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            descriptor.set_usage(usage);
            self.device.new_texture(&descriptor)
        };
        let blur_usage = metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead;
        let textures = BackdropTextures {
            width,
            height,
            blur_width,
            blur_height,
            copy: texture(width, height, metal::MTLTextureUsage::ShaderRead),
            blur_a: texture(blur_width, blur_height, blur_usage),
            blur_b: texture(blur_width, blur_height, blur_usage),
        };
        self.backdrop_textures = Some(textures);
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if surfaces.is_empty() {
            return;
        }

        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Surfaces as u64,
            Some(&instance_bindings.surfaces.buffer),
            instance_bindings.surfaces.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SurfaceInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        for (index, surface) in surfaces.iter().enumerate() {
            let texture_size;
            // The CoreVideo texture wrappers own the Metal textures bound below, so they must
            // outlive the draw call that references them.
            let mut video_textures = None;
            match &surface.source {
                PaintSurfaceSource::Image(image_buffer) => {
                    command_encoder.set_render_pipeline_state(&self.surfaces_pipeline_state);
                    texture_size = size(
                        DevicePixels::from(image_buffer.get_width() as i32),
                        DevicePixels::from(image_buffer.get_height() as i32),
                    );
                    assert_eq!(
                        image_buffer.get_pixel_format(),
                        kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    );
                    let y_texture = self
                        .core_video_texture_cache
                        .create_texture_from_image(
                            image_buffer.as_concrete_TypeRef(),
                            None,
                            MTLPixelFormat::R8Unorm,
                            image_buffer.get_width_of_plane(0),
                            image_buffer.get_height_of_plane(0),
                            0,
                        )
                        .unwrap();
                    let cb_cr_texture = self
                        .core_video_texture_cache
                        .create_texture_from_image(
                            image_buffer.as_concrete_TypeRef(),
                            None,
                            MTLPixelFormat::RG8Unorm,
                            image_buffer.get_width_of_plane(1),
                            image_buffer.get_height_of_plane(1),
                            1,
                        )
                        .unwrap();
                    command_encoder.set_fragment_texture(
                        SurfaceInputIndex::YTexture as u64,
                        unsafe {
                            let texture = CVMetalTextureGetTexture(y_texture.as_concrete_TypeRef());
                            Some(metal::TextureRef::from_ptr(texture as *mut _))
                        },
                    );
                    command_encoder.set_fragment_texture(
                        SurfaceInputIndex::CbCrTexture as u64,
                        unsafe {
                            let texture =
                                CVMetalTextureGetTexture(cb_cr_texture.as_concrete_TypeRef());
                            Some(metal::TextureRef::from_ptr(texture as *mut _))
                        },
                    );
                    video_textures = Some((y_texture, cb_cr_texture));
                }
                // `draw_primitives_to_texture` draws backdrop blurs; Metal has no effects.
                PaintSurfaceSource::BackdropBlur(_) | PaintSurfaceSource::Effect(_) => continue,
                PaintSurfaceSource::Layer(id) => {
                    let Some(layer) = self.cached_layers.get(&id.0) else {
                        continue;
                    };
                    command_encoder.set_render_pipeline_state(&self.layer_surfaces_pipeline_state);
                    texture_size = size(
                        DevicePixels::from(layer.width as i32),
                        DevicePixels::from(layer.height as i32),
                    );
                    command_encoder.set_fragment_texture(
                        SurfaceInputIndex::YTexture as u64,
                        Some(&layer.texture),
                    );
                }
            }

            command_encoder.set_vertex_bytes(
                SurfaceInputIndex::TextureSize as u64,
                mem::size_of_val(&texture_size) as u64,
                &texture_size as *const Size<DevicePixels> as *const _,
            );

            command_encoder.draw_primitives_instanced_base_instance(
                metal::MTLPrimitiveType::Triangle,
                0,
                6,
                1,
                (first_surface + index) as u64,
            );

            drop(video_textures);
        }
    }
}

fn new_command_encoder_for_texture<'a>(
    command_buffer: &'a metal::CommandBufferRef,
    texture: &'a metal::TextureRef,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<metal::MTLClearColor>,
) -> &'a metal::RenderCommandEncoderRef {
    let render_pass_descriptor = metal::RenderPassDescriptor::new();
    let color_attachment = render_pass_descriptor
        .color_attachments()
        .object_at(0)
        .unwrap();
    color_attachment.set_texture(Some(texture));
    color_attachment.set_store_action(metal::MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(clear_color);
    } else {
        color_attachment.set_load_action(metal::MTLLoadAction::Load);
    }

    let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
    command_encoder.set_viewport(metal::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    command_encoder
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn read_texture_to_image(texture: &metal::TextureRef) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = metal::MTLRegion {
        origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
        size: metal::MTLSize {
            width: width as u64,
            height: height as u64,
            depth: 1,
        },
    };
    texture.get_bytes(
        pixels.as_mut_ptr() as *mut std::ffi::c_void,
        bytes_per_row as u64,
        region,
        0,
    );

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("failed to create RgbaImage from pixel data")
}

/// Binds what a shader translated from WGSL reads, to both stages: the globals, with straight
/// alpha, the primitive's instances, and the instance array's byte length, which naga's entry
/// points take even though nothing reads it with bounds checks off.
fn bind_wgsl_inputs(
    command_encoder: &metal::RenderCommandEncoderRef,
    instances: &InstanceBinding,
    instance_bytes: usize,
    viewport_size: Size<DevicePixels>,
) {
    let globals = WgslGlobalParams {
        viewport_size: [viewport_size.width.0 as f32, viewport_size.height.0 as f32],
        premultiplied_alpha: 0,
        pad: 0,
    };
    let globals_pointer = &globals as *const WgslGlobalParams as *const c_void;
    let buffer_sizes = [instance_bytes as u32];
    let buffer_sizes_pointer = buffer_sizes.as_ptr() as *const c_void;

    command_encoder.set_vertex_buffer(
        wgsl_shaders::INSTANCES_BUFFER_INDEX,
        Some(&instances.buffer),
        instances.offset as u64,
    );
    command_encoder.set_fragment_buffer(
        wgsl_shaders::INSTANCES_BUFFER_INDEX,
        Some(&instances.buffer),
        instances.offset as u64,
    );
    command_encoder.set_vertex_bytes(
        wgsl_shaders::GLOBALS_BUFFER_INDEX,
        mem::size_of_val(&globals) as u64,
        globals_pointer,
    );
    command_encoder.set_fragment_bytes(
        wgsl_shaders::GLOBALS_BUFFER_INDEX,
        mem::size_of_val(&globals) as u64,
        globals_pointer,
    );
    command_encoder.set_vertex_bytes(
        wgsl_shaders::BUFFER_SIZES_BUFFER_INDEX,
        mem::size_of_val(&buffer_sizes) as u64,
        buffer_sizes_pointer,
    );
    command_encoder.set_fragment_bytes(
        wgsl_shaders::BUFFER_SIZES_BUFFER_INDEX,
        mem::size_of_val(&buffer_sizes) as u64,
        buffer_sizes_pointer,
    );
}

/// Binds what a backdrop pass reads, to both stages: the WGSL globals, with straight alpha, the
/// pass's params, the texture it reads and its sampler.
fn bind_backdrop_inputs(
    command_encoder: &metal::RenderCommandEncoderRef,
    params: &BackdropParams,
    source: &metal::TextureRef,
    sampler: &metal::SamplerStateRef,
    viewport_size: Size<DevicePixels>,
) {
    let globals = WgslGlobalParams {
        viewport_size: [viewport_size.width.0 as f32, viewport_size.height.0 as f32],
        premultiplied_alpha: 0,
        pad: 0,
    };
    let globals_pointer = &globals as *const WgslGlobalParams as *const c_void;
    let params_pointer = params as *const BackdropParams as *const c_void;
    for (index, length, pointer) in [
        (
            wgsl_passes::PASS_GLOBALS_BUFFER_INDEX,
            mem::size_of_val(&globals) as u64,
            globals_pointer,
        ),
        (
            wgsl_passes::PASS_PARAMS_BUFFER_INDEX,
            mem::size_of::<BackdropParams>() as u64,
            params_pointer,
        ),
    ] {
        command_encoder.set_vertex_bytes(index, length, pointer);
        command_encoder.set_fragment_bytes(index, length, pointer);
    }
    command_encoder.set_fragment_texture(wgsl_passes::PASS_TEXTURE_INDEX, Some(source));
    command_encoder.set_fragment_sampler_state(wgsl_passes::PASS_SAMPLER_INDEX, Some(sampler));
}

/// A backdrop pass's pipeline: it replaces what its blur texture holds, so it does not blend.
fn build_backdrop_pass_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");
    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
    color_attachment.set_blending_enabled(false);
    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
    premultiplied: bool,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(if premultiplied {
        metal::MTLBlendFactor::One
    } else {
        metal::MTLBlendFactor::SourceAlpha
    });
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_path_sprite_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_path_rasterization_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
    path_sample_count: u32,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    if path_sample_count > 1 {
        descriptor.set_raster_sample_count(path_sample_count as _);
        descriptor.set_alpha_to_coverage_enabled(false);
    }
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: metal::Buffer,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    shapes: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    Ok(InstanceBindings {
        quads: writer.write(&scene.quads)?,
        shadows: writer.write(&scene.shadows)?,
        shapes: writer.write(&scene.shapes)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
    })
}

struct InstanceBufferWriter {
    device: metal::Device,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &metal::Device,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Self {
        let current = pool.lock().acquire(device, unified_memory);
        Self {
            device: device.clone(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        }
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // Safety: the reservation lies within a buffer this frame owns
        // exclusively, and never overlaps one handed out earlier.
        let values = unsafe {
            let start = (self.current.metal_buffer.contents() as *mut u8).add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory);
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: *written as NSUInteger,
                });
            }
            if offset > 0 {
                current.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: offset as NSUInteger,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Vertices = 0,
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Vertices = 0,
    Quads = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum UnderlineInputIndex {
    Vertices = 0,
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Vertices = 0,
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Vertices = 0,
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathRasterizationInputIndex {
    Vertices = 0,
    ViewportSize = 1,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct PathSprite {
    pub bounds: Bounds<ScaledPixels>,
    pub texture_bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Self {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool);
        Self { renderer }
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.renderer.render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }
}

fn nonempty_bounds(bounds: Bounds<ScaledPixels>) -> bool {
    bounds.size.width.0 > 0. && bounds.size.height.0 > 0.
}
