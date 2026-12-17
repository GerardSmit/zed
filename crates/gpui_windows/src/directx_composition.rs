//! Window composition on DirectComposition: native views (a WebView2 composition controller's
//! visual) between GPUI's base content and its overlays. Ported from zed-industries/zed#62379
//! and longbridge/gpui-fast's `gpui_windows/src/fast/composition.rs`.
//!
//! The renderer's `DirectComposition` puts one visual, holding the window's swap chain, at the
//! root of the window's target. Once GPUI orders the window's surfaces, the target's root
//! becomes a visual of ours holding, in order, that base visual, a visual per further GPUI
//! surface (each with a swap chain of its own, drawn and presented with the base one) and the
//! visuals of native surfaces. A native surface is a visual with a rectangle clip, placed at its
//! bounds and hidden through its opacity.
//!
//! Until a native surface is shown GPUI keeps calling `DirectXRenderer::draw`, with its partial
//! updates, damage regions and cached layers, and hands this adapter no overlay surface, so no
//! overlay swap chain exists. While one is shown every frame is split and drawn in full; the
//! first unsplit frame after that is drawn in full too.
//!
//! Recovering from a lost device recreates the renderer's `DirectComposition`; [`recreate`]
//! then rebuilds the tree on it: new swap chains for the GPUI surfaces, new visuals for the
//! native surfaces (whose owners are told through their `compositor_recreated` callbacks) and
//! the surfaces' order.
//!
//! This is a child module of `directx_renderer`, so it reaches the renderer's private state.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

use collections::{FxHashMap, FxHashSet};
use windows::core::IUnknown;

use super::*;

/// The renderer's window composition state. Empty, and never read, without composition.
#[derive(Default)]
pub(super) struct DirectXComposition {
    /// The swap chains of the GPUI surfaces above the base one.
    overlays: FxHashMap<CompositionSurfaceId, OverlayResources>,
    /// The GPUI surface drawn into the window's own swap chain, once GPUI ordered the surfaces.
    base: Option<CompositionSurfaceId>,
    /// The surfaces in the order last set.
    surfaces: Vec<PlatformCompositionSurface>,
    /// The native surfaces created for the window that may still be alive.
    native_surfaces: Vec<Weak<RefCell<PortalState>>>,
    /// The visuals on the current DirectComposition device.
    tree: Option<VisualTree>,
    /// A split frame was presented; the next unsplit `draw` must redraw the base in full,
    /// because the split base holds no overlay content.
    pub(super) split_drawn: bool,
    /// An overlay swap chain was created and holds nothing yet.
    fresh_overlays: bool,
}

struct OverlayResources {
    swap_chain: IDXGISwapChain1,
    render_target: Option<ID3D11Texture2D>,
    render_target_view: Option<ID3D11RenderTargetView>,
}

struct VisualTree {
    /// The target's root once the surfaces are ordered.
    root: IDCompositionVisual,
    gpui_visuals: FxHashMap<CompositionSurfaceId, IDCompositionVisual>,
}

struct Portal {
    state: Rc<RefCell<PortalState>>,
}

struct PortalState {
    comp_device: IDCompositionDevice,
    visual: IDCompositionVisual,
    clip: IDCompositionRectangleClip,
    bounds: Cell<Bounds<DevicePixels>>,
    parent_origin: Cell<Point<DevicePixels>>,
    visible: Cell<bool>,
    compositor_recreated_callback: RefCell<Option<Rc<dyn Fn(Box<dyn Any>) -> Result<()>>>>,
}

impl DirectXRenderer {
    /// `PlatformWindow::enable_window_composition`.
    pub(crate) fn enable_window_composition(&self) -> Result<()> {
        anyhow::ensure!(
            self.direct_composition.is_some(),
            "DirectComposition is disabled ({DISABLE_DIRECT_COMPOSITION})"
        );
        Ok(())
    }

    /// `PlatformWindow::create_native_surface`.
    pub(crate) fn create_native_surface(&mut self) -> Result<Rc<dyn PlatformSurfaceAttachment>> {
        self.enable_window_composition()?;
        let composition = self
            .direct_composition
            .as_ref()
            .context("DirectComposition is disabled")?;
        let state = Rc::new(RefCell::new(PortalState::new(&composition.comp_device)?));
        self.composition.native_surfaces.push(Rc::downgrade(&state));
        Ok(Rc::new(Portal { state }))
    }

    /// `PlatformWindow::set_composition_order`.
    pub(crate) fn set_composition_order(
        &mut self,
        surfaces: &[PlatformCompositionSurface],
    ) -> Result<()> {
        set_order(self, surfaces)
    }

    /// `PlatformWindow::draw_composed`: draws each GPUI surface's part of `scene` into its swap
    /// chain and presents them all. Until the platform has an overlay surface, the whole scene
    /// is drawn as `draw` draws it.
    pub(crate) fn draw_composed(
        &mut self,
        scene: ComposedScene<'_>,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        let Some(base_surface) = self.composition.base else {
            return self.draw(scene.scene(), background_appearance);
        };
        if self.composition.overlays.is_empty() {
            return self.draw(scene.scene(), background_appearance);
        }
        if self.skip_draws {
            return Ok(());
        }

        let full_scene = scene.scene();
        let remote_surfaces = crate::remote_surface::take_surfaces();
        let previous_background = self.last_background_appearance.take();
        let unchanged = previous_background == Some(background_appearance)
            && self.composition.split_drawn
            && !self.composition.fresh_overlays
            && full_scene.damage == SceneDamage::None
            && remote_surfaces.is_empty()
            && !self.had_remote_surfaces;
        if unchanged {
            self.last_background_appearance = previous_background;
            return Ok(());
        }

        // A failed draw or present leaves `last_background_appearance` unset, so the next
        // frame is drawn in full.
        self.composition.split_drawn = true;
        self.render_layers(full_scene, previous_background.is_none())?;
        self.evict_stale_layers(full_scene);
        for layer in scene.layers() {
            let replayed_scene;
            let surface_scene = if scene.layer_is_whole_scene(layer) {
                full_scene
            } else {
                replayed_scene = scene.layer_scene(layer)?;
                &replayed_scene
            };
            if layer.surface == base_surface {
                self.render(surface_scene, background_appearance, SceneDamage::Full)?;
                self.draw_remote_surfaces(&remote_surfaces)?;
                continue;
            }
            if !self.composition.overlays.contains_key(&layer.surface) {
                continue;
            }
            // `render` draws into the window's render target view, which paths also bind
            // again after their intermediate pass; lend it the surface's view for the draw.
            swap_render_target(self, layer.surface)?;
            let drawn = self.render(
                surface_scene,
                WindowBackgroundAppearance::Transparent,
                SceneDamage::Full,
            );
            swap_render_target(self, layer.surface)?;
            drawn?;
        }

        let presented = self
            .present(SceneDamage::Full)
            .context("presenting base swap chain")?;
        for resources in self.composition.overlays.values() {
            unsafe { resources.swap_chain.Present(0, DXGI_PRESENT(0)) }
                .ok()
                .context("presenting GPUI composition swap chain")?;
        }
        self.composition.fresh_overlays = false;
        if presented {
            self.last_background_appearance = Some(background_appearance);
        }
        self.had_remote_surfaces = !remote_surfaces.is_empty();
        Ok(())
    }
}

/// Called by `DirectXRenderer::handle_device_lost_impl` before it releases the lost device:
/// drops what was created on it.
pub(super) fn release(renderer: &mut DirectXRenderer) {
    let state = &mut renderer.composition;
    state.overlays.clear();
    state.tree = None;
}

/// Called by `DirectXRenderer::handle_device_lost_impl` once it has recreated the devices and
/// DirectComposition: rebuilds the composition on them.
pub(super) fn recreate(renderer: &mut DirectXRenderer) -> Result<()> {
    let DirectXRenderer {
        devices,
        direct_composition,
        composition: state,
        width,
        height,
        ..
    } = renderer;
    let overlay_ids = state
        .surfaces
        .iter()
        .filter(|surface| {
            matches!(surface.content, PlatformCompositionSurfaceContent::Gpui)
                && Some(surface.id) != state.base
        })
        .map(|surface| surface.id)
        .collect::<Vec<_>>();
    state
        .native_surfaces
        .retain(|surface| surface.strong_count() > 0);
    if state.base.is_none() && state.native_surfaces.is_empty() {
        return Ok(());
    }
    let Some(composition) = direct_composition.as_ref() else {
        anyhow::ensure!(
            overlay_ids.is_empty(),
            "DirectComposition missing for GPUI surface"
        );
        return Ok(());
    };
    let devices = devices.as_ref().context("devices missing")?;

    let mut tree = VisualTree::new(composition)?;
    let mut overlays = FxHashMap::default();
    for surface in overlay_ids {
        let resources = OverlayResources::new(devices, *width, *height)?;
        tree.set_gpui_swap_chain(composition, surface, &resources.swap_chain)?;
        overlays.insert(surface, resources);
    }
    for surface in &state.native_surfaces {
        let Some(live_surface) = surface.upgrade() else {
            continue;
        };
        PortalState::rebind(&mut live_surface.borrow_mut(), &composition.comp_device)
            .context("Recreating DirectComposition native surface")?;
    }
    state.fresh_overlays = !overlays.is_empty();
    state.overlays = overlays;
    if let Some(base_surface) = state.base
        && !state.surfaces.is_empty()
    {
        let platform_context = composition.comp_device.cast::<IUnknown>()?;
        for surface in &state.surfaces {
            if let PlatformCompositionSurfaceContent::Native(platform_surface) = &surface.content {
                platform_surface
                    .compositor_recreated(&platform_context)
                    .context("Rebinding platform composition surface")?;
            }
        }
        tree.set_surface_order(composition, &state.surfaces, base_surface)
            .context("Restoring DirectComposition surface order")?;
    }
    state.tree = Some(tree);
    Ok(())
}

/// Called by `DirectXRenderer::resize` once the window's swap chain has its new size: resizes
/// the other GPUI surfaces' swap chains.
pub(super) fn resize(renderer: &mut DirectXRenderer) -> Result<()> {
    if renderer.composition.overlays.is_empty() {
        return Ok(());
    }
    let devices = renderer.devices.as_ref().context("devices missing")?;
    for resources in renderer.composition.overlays.values_mut() {
        resources.resize(devices, renderer.width, renderer.height)?;
    }
    Ok(())
}

/// Exchanges the window's render target view with `surface`'s.
fn swap_render_target(renderer: &mut DirectXRenderer, surface: CompositionSurfaceId) -> Result<()> {
    let overlay = renderer
        .composition
        .overlays
        .get_mut(&surface)
        .context("GPUI composition resources missing")?;
    let resources = renderer.resources.as_mut().context("resources missing")?;
    std::mem::swap(
        &mut resources.render_target_view,
        &mut overlay.render_target_view,
    );
    Ok(())
}

fn set_order(renderer: &mut DirectXRenderer, surfaces: &[PlatformCompositionSurface]) -> Result<()> {
    let base = surfaces
        .iter()
        .find_map(|surface| match surface.content {
            PlatformCompositionSurfaceContent::Gpui => Some(surface.id),
            PlatformCompositionSurfaceContent::Native(_) => None,
        })
        .context("composition has no GPUI base surface")?;
    let DirectXRenderer {
        devices,
        direct_composition,
        composition: state,
        width,
        height,
        ..
    } = renderer;
    let devices = devices.as_ref().context("devices missing")?;
    let composition = direct_composition
        .as_ref()
        .context("DirectComposition is disabled")?;
    let DirectXComposition {
        overlays,
        base: previous_base,
        surfaces: previous_surfaces,
        tree,
        fresh_overlays,
        ..
    } = state;
    let tree = match tree {
        Some(tree) => tree,
        None => tree.insert(VisualTree::new(composition)?),
    };

    for surface in surfaces {
        if !matches!(surface.content, PlatformCompositionSurfaceContent::Gpui) {
            continue;
        }
        if surface.id == base || overlays.contains_key(&surface.id) {
            continue;
        }
        let resources = OverlayResources::new(devices, *width, *height)?;
        tree.set_gpui_swap_chain(composition, surface.id, &resources.swap_chain)?;
        overlays.insert(surface.id, resources);
        *fresh_overlays = true;
    }
    let active_gpui_surfaces = surfaces
        .iter()
        .filter_map(|surface| match surface.content {
            PlatformCompositionSurfaceContent::Gpui if surface.id != base => Some(surface.id),
            _ => None,
        })
        .collect::<FxHashSet<_>>();
    if let Err(error) = tree.set_surface_order(composition, surfaces, base) {
        if let Some(previous_base) = *previous_base
            && !previous_surfaces.is_empty()
            && let Err(rollback_error) =
                tree.set_surface_order(composition, previous_surfaces, previous_base)
        {
            return Err(error).context(format!(
                "restoring the previous DirectComposition tree also failed: {rollback_error:#}"
            ));
        }
        return Err(error);
    }
    overlays.retain(|id, _| active_gpui_surfaces.contains(id));
    tree.gpui_visuals
        .retain(|id, _| active_gpui_surfaces.contains(id));
    *previous_base = Some(base);
    *previous_surfaces = surfaces.to_vec();
    Ok(())
}

impl VisualTree {
    fn new(composition: &DirectComposition) -> Result<Self> {
        Ok(Self {
            root: unsafe { composition.comp_device.CreateVisual() }?,
            gpui_visuals: FxHashMap::default(),
        })
    }

    fn set_gpui_swap_chain(
        &mut self,
        composition: &DirectComposition,
        surface: CompositionSurfaceId,
        swap_chain: &IDXGISwapChain1,
    ) -> Result<()> {
        let visual = unsafe { composition.comp_device.CreateVisual()? };
        unsafe {
            visual.SetContent(swap_chain)?;
            composition.comp_device.Commit()?;
        }
        self.gpui_visuals.insert(surface, visual);
        Ok(())
    }

    /// Makes the root hold `surfaces`' visuals in order, each nested in its parent's, with
    /// `base_surface` drawn by the renderer's own visual.
    fn set_surface_order(
        &self,
        composition: &DirectComposition,
        surfaces: &[PlatformCompositionSurface],
        base_surface: CompositionSurfaceId,
    ) -> Result<()> {
        let visuals = surfaces
            .iter()
            .map(|surface| match &surface.content {
                PlatformCompositionSurfaceContent::Gpui if surface.id == base_surface => {
                    Ok((surface.id, composition.comp_visual.clone()))
                }
                PlatformCompositionSurfaceContent::Gpui => self
                    .gpui_visuals
                    .get(&surface.id)
                    .cloned()
                    .map(|visual| (surface.id, visual))
                    .context("GPUI composition visual is missing"),
                PlatformCompositionSurfaceContent::Native(platform_surface) => {
                    let handle = platform_surface.platform_handle()?;
                    let unknown = handle.downcast::<IUnknown>().map_err(|_| {
                        anyhow::anyhow!("native surface is not a DirectComposition visual")
                    })?;
                    unknown
                        .cast::<IDCompositionVisual>()
                        .map(|visual| (surface.id, visual))
                        .map_err(Into::into)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let visuals_by_id = visuals.iter().cloned().collect::<FxHashMap<_, _>>();
        for surface in surfaces {
            match &surface.content {
                PlatformCompositionSurfaceContent::Gpui => {
                    let visual = visuals_by_id
                        .get(&surface.id)
                        .context("GPUI composition visual is missing")?;
                    unsafe {
                        visual.SetOffsetX2(
                            (surface.window_origin.x - surface.parent_origin.x).0 as f32,
                        )?;
                        visual.SetOffsetY2(
                            (surface.window_origin.y - surface.parent_origin.y).0 as f32,
                        )?;
                    }
                }
                PlatformCompositionSurfaceContent::Native(platform_surface) => {
                    platform_surface.set_parent_origin(surface.parent_origin)?;
                }
            }
        }
        unsafe {
            // The renderer's visual is the target's root until the first order.
            composition.comp_target.SetRoot(&self.root)?;
            self.root.RemoveAllVisuals()?;
            for surface in surfaces {
                if matches!(surface.content, PlatformCompositionSurfaceContent::Gpui) {
                    visuals_by_id
                        .get(&surface.id)
                        .context("GPUI composition visual is missing")?
                        .RemoveAllVisuals()?;
                }
            }
            let mut previous_by_parent = FxHashMap::default();
            for surface in surfaces {
                let visual = visuals_by_id
                    .get(&surface.id)
                    .context("composition visual is missing")?;
                let parent = surface.parent.and_then(|parent| visuals_by_id.get(&parent));
                let container = parent.unwrap_or(&self.root);
                let previous = previous_by_parent.get(&surface.parent);
                container.AddVisual(visual, true, previous)?;
                previous_by_parent.insert(surface.parent, visual.clone());
            }
            composition.comp_device.Commit()?;
        }
        Ok(())
    }
}

impl PortalState {
    fn new(comp_device: &IDCompositionDevice) -> Result<Self> {
        let visual = unsafe { comp_device.CreateVisual() }?;
        let clip = unsafe { comp_device.CreateRectangleClip() }?;
        unsafe {
            visual.SetClip(&clip)?;
        }
        Ok(Self {
            comp_device: comp_device.clone(),
            visual,
            clip,
            bounds: Cell::new(Bounds::default()),
            parent_origin: Cell::new(Point::default()),
            visible: Cell::new(true),
            compositor_recreated_callback: RefCell::new(None),
        })
    }

    /// Moves and clips the visual to `bounds` relative to its parent.
    fn apply_bounds(&self, bounds: Bounds<DevicePixels>) -> Result<()> {
        let parent_origin = self.parent_origin.get();
        let x = (bounds.origin.x - parent_origin.x).0 as f32;
        let y = (bounds.origin.y - parent_origin.y).0 as f32;
        // A hidden surface keeps its place but is clipped to nothing: visuals of an
        // `IDCompositionDevice` (version 1) have no opacity (`IDCompositionVisual3`).
        let shown = self.visible.get();
        let width = if shown { bounds.size.width.0.max(0) as f32 } else { 0.0 };
        let height = if shown { bounds.size.height.0.max(0) as f32 } else { 0.0 };
        unsafe {
            self.visual.SetOffsetX2(x)?;
            self.visual.SetOffsetY2(y)?;
            self.clip.SetLeft2(0.0)?;
            self.clip.SetTop2(0.0)?;
            self.clip.SetRight2(width)?;
            self.clip.SetBottom2(height)?;
        }
        Ok(())
    }

    /// Replaces `state`'s visual with one on `comp_device`, placed, clipped and shown as the
    /// old one was.
    fn rebind(state: &mut Self, comp_device: &IDCompositionDevice) -> Result<()> {
        let bounds = state.bounds.get();
        let parent_origin = state.parent_origin.get();
        let visible = state.visible.get();
        let compositor_recreated_callback = state.compositor_recreated_callback.borrow().clone();
        let replacement = Self::new(comp_device)?;
        replacement.parent_origin.set(parent_origin);
        replacement.visible.set(visible);
        replacement.apply_bounds(bounds)?;
        replacement.bounds.set(bounds);
        *replacement.compositor_recreated_callback.borrow_mut() = compositor_recreated_callback;
        *state = replacement;
        Ok(())
    }
}

impl PlatformSurfaceAttachment for Portal {
    fn set_bounds(&self, bounds: Bounds<DevicePixels>) -> Result<()> {
        let state = self.state.borrow();
        state.apply_bounds(bounds)?;
        unsafe { state.comp_device.Commit()? };
        state.bounds.set(bounds);
        Ok(())
    }

    fn commit(&self) -> Result<()> {
        unsafe { self.state.borrow().comp_device.Commit()? };
        Ok(())
    }

    fn bounds(&self) -> Bounds<DevicePixels> {
        self.state.borrow().bounds.get()
    }

    fn set_parent_origin(&self, origin: Point<DevicePixels>) -> Result<()> {
        let bounds = {
            let state = self.state.borrow();
            state.parent_origin.set(origin);
            state.bounds.get()
        };
        self.set_bounds(bounds)
    }

    fn set_visible(&self, visible: bool) -> Result<()> {
        let state = self.state.borrow();
        if state.visible.get() != visible {
            state.visible.set(visible);
            state.apply_bounds(state.bounds.get())?;
            unsafe {
                state.comp_device.Commit()?;
            }
        }
        Ok(())
    }

    fn compositor_recreated(&self, _platform_context: &dyn Any) -> Result<()> {
        let callback = self
            .state
            .borrow()
            .compositor_recreated_callback
            .borrow()
            .clone();
        if let Some(callback) = callback {
            callback(self.platform_handle()?)?;
        }
        Ok(())
    }

    fn set_compositor_recreated_callback(
        &self,
        callback: Rc<dyn Fn(Box<dyn Any>) -> Result<()>>,
    ) -> Result<()> {
        *self
            .state
            .borrow()
            .compositor_recreated_callback
            .borrow_mut() = Some(callback);
        Ok(())
    }

    fn platform_handle(&self) -> Result<Box<dyn Any>> {
        Ok(Box::new(self.state.borrow().visual.cast::<IUnknown>()?))
    }
}

impl OverlayResources {
    fn new(devices: &DirectXRendererDevices, width: u32, height: u32) -> Result<Self> {
        let swap_chain =
            create_swap_chain_for_composition(&devices.dxgi_factory, &devices.device, width, height)?;
        let (render_target, render_target_view) =
            create_render_target_and_its_view(&swap_chain, &devices.device)?;
        Ok(Self {
            swap_chain,
            render_target: Some(render_target),
            render_target_view,
        })
    }

    fn resize(&mut self, devices: &DirectXRendererDevices, width: u32, height: u32) -> Result<()> {
        self.render_target.take();
        self.render_target_view.take();
        unsafe {
            self.swap_chain.ResizeBuffers(
                BUFFER_COUNT as u32,
                width,
                height,
                RENDER_TARGET_FORMAT,
                DXGI_SWAP_CHAIN_FLAG(0),
            )?;
        }
        let (render_target, render_target_view) =
            create_render_target_and_its_view(&self.swap_chain, &devices.device)?;
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        Ok(())
    }
}
