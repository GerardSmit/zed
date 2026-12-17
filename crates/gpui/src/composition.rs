//! Window composition: native views between GPUI's content and its overlays.
//!
//! Ported from zed-industries/zed#62379 (closed unmerged) and its continuation in
//! longbridge/gpui-fast, without gpui-fast's retained mode, scroll layers or native input
//! routing. A window paints one scene, as always, but can present it on several ordered
//! surfaces, so that a platform-native view (on Windows a WebView2 composition controller's
//! visual) sits above GPUI's base content and below its overlays — popovers, menus, dialogs,
//! tooltips, anything painted through `deferred` or at window level:
//!
//! ```text
//! front  GPUI overlay    deferred draws, prompts, drags, tooltips
//!        native surface   WebView2 / another platform visual
//! back   GPUI base        the root view
//! ```
//!
//! [`CompositionTree`] holds each surface's identity, parent and sibling order. While the
//! window paints it records which GPUI surface each stretch of the scene targets
//! ([`FrameComposition::starts`]); presenting splits the scene along those stretches into a
//! [`ComposedScene`], and the platform draws each part onto its own layer.
//!
//! Composition is opt-in. Until [`Window::enable_window_composition`] is called a window
//! presents exactly as before (`PlatformWindow::draw`, with its partial updates and damage
//! regions). A window that composes but shows no native surface also presents through
//! `PlatformWindow::draw`, and the platform is handed only its base surface, so the overlay's
//! swap chain is released. Only while a native surface is visible does the window split its
//! scene, and the split frames are drawn in full.
//!
//! Native surfaces are placed by the element that hosts them, from its paint, with
//! [`WindowCompositionSurface::place`]. A surface that was not placed in the frame being
//! presented is hidden; placements are carried over with a cached view's reused paint, as its
//! scene is. A surface placed while deferred draws paint (inside a dialog, say) moves above the
//! overlay surface so the dialog's own background does not cover it; placed while the root
//! view paints, it sits below the overlay surface.
//!
//! Platforms: Windows (DirectComposition) has an adapter. Everything else answers
//! [`PlatformWindow::enable_window_composition`] with an error, and callers fall back.

use crate::{
    Bounds, DevicePixels, Pixels, PlatformWindow, Point, Scene, Window, scene::PaintOperation,
};
use anyhow::{Context as _, Result, anyhow, bail};
use collections::FxHashMap;
use gpui_util::ResultExt as _;
use slotmap::SlotMap;
use std::{
    any::Any,
    cell::{Cell, RefCell},
    ops::Range,
    rc::{Rc, Weak},
};

slotmap::new_key_type! {
    /// Stable identity for a surface in a window composition tree.
    pub struct CompositionSurfaceId;
}

/// The renderer or platform facility responsible for a composition surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionSurfaceKind {
    /// A surface rendered from a range of GPUI scene operations.
    Gpui,
    /// A surface whose content is supplied by a platform-native view or visual.
    Native,
}

#[derive(Clone)]
struct CompositionSurfaceNode {
    kind: CompositionSurfaceKind,
    parent: Option<CompositionSurfaceId>,
    children: Vec<CompositionSurfaceId>,
}

/// The surfaces of a window, as a forest ordered bottom to top.
#[derive(Clone)]
pub(crate) struct CompositionTree {
    surfaces: SlotMap<CompositionSurfaceId, CompositionSurfaceNode>,
    roots: Vec<CompositionSurfaceId>,
}

impl CompositionTree {
    pub(crate) fn new() -> Self {
        Self {
            surfaces: SlotMap::with_key(),
            roots: Vec::new(),
        }
    }

    /// Adds a surface above its future siblings.
    pub(crate) fn insert(
        &mut self,
        kind: CompositionSurfaceKind,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<CompositionSurfaceId> {
        if let Some(parent) = parent {
            self.surface(parent)?;
        }
        let surface = self.surfaces.insert(CompositionSurfaceNode {
            kind,
            parent,
            children: Vec::new(),
        });
        self.siblings_mut(parent)?.push(surface);
        Ok(surface)
    }

    /// Removes a surface, putting its children where it was.
    pub(crate) fn remove(&mut self, surface: CompositionSurfaceId) -> Result<()> {
        let parent = self.surface(surface)?.parent;
        let children = self.surface(surface)?.children.clone();
        let siblings = self.siblings_mut(parent)?;
        let index = siblings
            .iter()
            .position(|candidate| *candidate == surface)
            .ok_or_else(|| anyhow!("composition surface is missing from its parent"))?;
        siblings.splice(index..=index, children.iter().copied());
        for child in children {
            self.surface_mut(child)?.parent = parent;
        }
        self.surfaces.remove(surface);
        Ok(())
    }

    pub(crate) fn contains(&self, surface: CompositionSurfaceId) -> bool {
        self.surfaces.contains_key(surface)
    }

    pub(crate) fn place_above(
        &mut self,
        surface: CompositionSurfaceId,
        sibling: CompositionSurfaceId,
    ) -> Result<()> {
        self.place_relative(surface, sibling, true)
    }

    pub(crate) fn place_below(
        &mut self,
        surface: CompositionSurfaceId,
        sibling: CompositionSurfaceId,
    ) -> Result<()> {
        self.place_relative(surface, sibling, false)
    }

    pub(crate) fn reparent(
        &mut self,
        surface: CompositionSurfaceId,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<()> {
        self.surface(surface)?;
        if let Some(parent) = parent {
            self.surface(parent)?;
            if parent == surface || self.is_descendant(parent, surface)? {
                bail!("composition surfaces cannot contain themselves");
            }
        }
        let previous_parent = self.surface(surface)?.parent;
        self.siblings_mut(previous_parent)?
            .retain(|candidate| *candidate != surface);
        self.surface_mut(surface)?.parent = parent;
        self.siblings_mut(parent)?.push(surface);
        Ok(())
    }

    pub(crate) fn kind(&self, surface: CompositionSurfaceId) -> Result<CompositionSurfaceKind> {
        Ok(self.surface(surface)?.kind)
    }

    pub(crate) fn parent(
        &self,
        surface: CompositionSurfaceId,
    ) -> Result<Option<CompositionSurfaceId>> {
        Ok(self.surface(surface)?.parent)
    }

    pub(crate) fn children(
        &self,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<&[CompositionSurfaceId]> {
        match parent {
            Some(parent) => Ok(&self.surface(parent)?.children),
            None => Ok(&self.roots),
        }
    }

    /// Whether any surface has a parent, so a parent's movement moves its children.
    pub(crate) fn has_nested(&self) -> bool {
        self.surfaces.values().any(|node| node.parent.is_some())
    }

    /// Every surface, depth first, bottom to top.
    pub(crate) fn flattened(&self) -> Vec<CompositionSurfaceId> {
        let mut surfaces = Vec::with_capacity(self.surfaces.len());
        for root in &self.roots {
            self.flatten_into(*root, &mut surfaces);
        }
        surfaces
    }

    fn place_relative(
        &mut self,
        surface: CompositionSurfaceId,
        sibling: CompositionSurfaceId,
        above: bool,
    ) -> Result<()> {
        if surface == sibling {
            bail!("a composition surface cannot be ordered relative to itself");
        }
        let parent = self.surface(surface)?.parent;
        if self.surface(sibling)?.parent != parent {
            bail!("composition surfaces must share a parent to be reordered");
        }
        let siblings = self.siblings_mut(parent)?;
        siblings.retain(|candidate| *candidate != surface);
        let sibling_index = siblings
            .iter()
            .position(|candidate| *candidate == sibling)
            .ok_or_else(|| anyhow!("composition sibling is missing from its parent"))?;
        siblings.insert(sibling_index + usize::from(above), surface);
        Ok(())
    }

    fn is_descendant(
        &self,
        candidate: CompositionSurfaceId,
        ancestor: CompositionSurfaceId,
    ) -> Result<bool> {
        let mut parent = Some(candidate);
        while let Some(surface) = parent {
            if surface == ancestor {
                return Ok(true);
            }
            parent = self.surface(surface)?.parent;
        }
        Ok(false)
    }

    fn surface(&self, surface: CompositionSurfaceId) -> Result<&CompositionSurfaceNode> {
        self.surfaces
            .get(surface)
            .ok_or_else(|| anyhow!("composition surface does not exist"))
    }

    fn surface_mut(&mut self, surface: CompositionSurfaceId) -> Result<&mut CompositionSurfaceNode> {
        self.surfaces
            .get_mut(surface)
            .ok_or_else(|| anyhow!("composition surface does not exist"))
    }

    fn siblings_mut(
        &mut self,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<&mut Vec<CompositionSurfaceId>> {
        match parent {
            Some(parent) => Ok(&mut self.surface_mut(parent)?.children),
            None => Ok(&mut self.roots),
        }
    }

    fn flatten_into(&self, surface: CompositionSurfaceId, flattened: &mut Vec<CompositionSurfaceId>) {
        flattened.push(surface);
        if let Some(node) = self.surfaces.get(surface) {
            for child in &node.children {
                self.flatten_into(*child, flattened);
            }
        }
    }
}

/// Groups the recorded scene stretches by GPUI surface, in the tree's order.
pub(crate) fn composed_scene_layers(
    tree: &CompositionTree,
    starts: &[(CompositionSurfaceId, usize)],
    scene_len: usize,
) -> Result<Vec<ComposedSceneLayer>> {
    let mut ranges_by_surface = FxHashMap::<_, Vec<Range<usize>>>::default();
    for (index, (surface, start)) in starts.iter().enumerate() {
        if tree.kind(*surface)? != CompositionSurfaceKind::Gpui {
            bail!("scene operations target a non-GPUI composition surface");
        }
        let end = starts
            .get(index + 1)
            .map_or(scene_len, |(_, next_start)| *next_start);
        if *start > end || end > scene_len {
            bail!("composition scene ranges are not monotonic");
        }
        if *start < end {
            ranges_by_surface
                .entry(*surface)
                .or_default()
                .push(*start..end);
        }
    }

    let mut layers = Vec::new();
    for surface in tree.flattened() {
        if tree.kind(surface)? == CompositionSurfaceKind::Gpui {
            layers.push(ComposedSceneLayer {
                surface,
                ranges: ranges_by_surface.remove(&surface).unwrap_or_default(),
            });
        }
    }
    Ok(layers)
}

/// A platform attachment participating in a window composition tree.
pub trait PlatformSurfaceAttachment {
    /// Updates the native surface geometry in window-content device pixels.
    fn set_bounds(&self, bounds: Bounds<DevicePixels>) -> Result<()>;
    /// Returns the native surface geometry in window-content device pixels.
    fn bounds(&self) -> Bounds<DevicePixels>;
    /// Updates the window-content origin of the surface's composition parent. Platform
    /// adapters use this to keep window-coordinate geometry when a surface is nested.
    fn set_parent_origin(&self, origin: Point<DevicePixels>) -> Result<()>;
    /// Rebinds externally owned content after the platform compositor was recreated (a lost
    /// GPU device). Surfaces managed by GPUI may keep the default no-op.
    fn compositor_recreated(&self, _platform_context: &dyn Any) -> Result<()> {
        Ok(())
    }
    /// Registers a callback that reattaches native content when the platform attachment
    /// object changes after compositor recovery. It receives the new
    /// [`Self::platform_handle`].
    fn set_compositor_recreated_callback(
        &self,
        _callback: Rc<dyn Fn(Box<dyn Any>) -> Result<()>>,
    ) -> Result<()> {
        bail!("compositor recreation callbacks are not supported")
    }
    /// Updates whether the native surface is shown.
    fn set_visible(&self, visible: bool) -> Result<()>;
    /// Commits pending changes to the platform compositor, such as native content attached
    /// to the surface after its geometry was last set. Platforms without a separate commit
    /// keep the default no-op.
    fn commit(&self) -> Result<()> {
        Ok(())
    }
    /// Returns the platform attachment object: on Windows the surface's
    /// `IDCompositionVisual` as a `windows::core::IUnknown`, to be cast and handed to, for
    /// example, `ICoreWebView2CompositionController::SetRootVisualTarget`.
    fn platform_handle(&self) -> Result<Box<dyn Any>>;
}

/// The ranges of a GPUI scene rendered onto one composition surface.
#[derive(Clone, Debug)]
pub struct ComposedSceneLayer {
    /// The GPUI composition surface receiving these scene ranges.
    pub surface: CompositionSurfaceId,
    /// Paint-operation ranges belonging to the surface.
    pub ranges: Vec<Range<usize>>,
}

/// A scene split across GPUI surfaces in composition order.
pub struct ComposedScene<'a> {
    scene: &'a Scene,
    layers: Vec<ComposedSceneLayer>,
}

impl<'a> ComposedScene<'a> {
    pub(crate) fn new(scene: &'a Scene, layers: Vec<ComposedSceneLayer>) -> Self {
        Self { scene, layers }
    }

    /// Returns the complete scene containing all GPUI planes.
    pub fn scene(&self) -> &'a Scene {
        self.scene
    }

    /// Returns the GPUI surface layers in composition order, bottom first.
    pub fn layers(&self) -> &[ComposedSceneLayer] {
        &self.layers
    }

    /// Whether `layer` covers the whole scene in one range, so the scene itself can be drawn
    /// for it without [`Self::layer_scene`]'s copy.
    pub fn layer_is_whole_scene(&self, layer: &ComposedSceneLayer) -> bool {
        matches!(layer.ranges.as_slice(), [range] if range.start == 0 && range.end == self.scene.len())
    }

    /// Returns the part of the scene `layer` covers as a finished scene of its own, ready to
    /// draw onto the layer's surface. Cached render layers (`Scene::layers`) are not copied:
    /// a renderer renders those from [`Self::scene`] once and composites them from any part.
    pub fn layer_scene(&self, layer: &ComposedSceneLayer) -> Result<Scene> {
        let mut scene = Scene::default();
        for range in &layer.ranges {
            scene.replay_balanced(range.clone(), self.scene)?;
        }
        scene.finish();
        Ok(scene)
    }
}

/// A platform surface participating in window composition.
#[derive(Clone)]
pub struct PlatformCompositionSurface {
    /// Stable identity in the window composition tree.
    pub id: CompositionSurfaceId,
    /// Parent surface, or `None` for a root surface.
    pub parent: Option<CompositionSurfaceId>,
    /// This surface's origin in window-content device pixels. GPUI surfaces use the window
    /// origin because their scenes are window-based.
    pub window_origin: Point<DevicePixels>,
    /// The parent surface's origin in window-content device pixels.
    pub parent_origin: Point<DevicePixels>,
    /// Native surface bounds in window-content device pixels. GPUI surfaces cover the
    /// window and have none.
    pub window_bounds: Option<Bounds<DevicePixels>>,
    /// Renderer or attachment supplying this surface's content.
    pub content: PlatformCompositionSurfaceContent,
}

/// Content attached to a platform composition surface.
#[derive(Clone)]
pub enum PlatformCompositionSurfaceContent {
    /// A surface rendered by GPUI.
    Gpui,
    /// A surface backed by a platform-native view or visual.
    Native(Rc<dyn PlatformSurfaceAttachment>),
}

/// What the `PlatformWindow` composition methods return on a platform without composition.
pub(crate) fn unsupported<T>(what: &str) -> Result<T> {
    bail!("{what} is not supported on this platform")
}

impl Scene {
    /// Whether the scene holds no drawable primitive. A scene may have paint operations
    /// that only open and close empty layers, so `len() == 0` is not the same.
    pub fn is_empty(&self) -> bool {
        self.shadows.is_empty()
            && self.quads.is_empty()
            && self.shapes.is_empty()
            && self.paths.is_empty()
            && self.underlines.is_empty()
            && self.monochrome_sprites.is_empty()
            && self.subpixel_sprites.is_empty()
            && self.polychrome_sprites.is_empty()
            && self.surfaces.is_empty()
    }

    /// Replays a range of `previous_scene`'s paint operations as a self-contained part of
    /// this scene: layers open at the start of the range are opened again first, and layers
    /// still open at its end are closed. Live elements are replayed with their current
    /// primitives, as [`Self::replay`] does.
    pub fn replay_balanced(&mut self, range: Range<usize>, previous_scene: &Scene) -> Result<()> {
        anyhow::ensure!(
            range.start <= range.end,
            "scene replay range starts after its end"
        );
        let prefix = previous_scene
            .paint_operations
            .get(..range.start)
            .ok_or_else(|| anyhow!("scene replay range starts past the scene"))?;
        let operations = previous_scene
            .paint_operations
            .get(range.clone())
            .ok_or_else(|| anyhow!("scene replay range ends past the scene"))?;
        let mut open_layers = Vec::new();
        for operation in prefix {
            match operation {
                PaintOperation::StartLayer(bounds) => open_layers.push(*bounds),
                PaintOperation::EndLayer => {
                    open_layers
                        .pop()
                        .context("source scene closes a layer that is not open")?;
                }
                PaintOperation::Primitive(_) | PaintOperation::Live(_) => {}
            }
        }
        // Validate the range before replaying it, so an error leaves this scene balanced.
        let mut depth = open_layers.len();
        for operation in operations {
            match operation {
                PaintOperation::StartLayer(_) => depth += 1,
                PaintOperation::EndLayer => {
                    depth = depth
                        .checked_sub(1)
                        .context("scene replay range closes a layer that is not open")?;
                }
                PaintOperation::Primitive(_) | PaintOperation::Live(_) => {}
            }
        }

        for bounds in open_layers {
            self.push_layer(bounds);
        }
        self.replay(range, previous_scene);
        // A temporary part never feeds the window's live painters.
        self.replayed_live.clear();
        for _ in 0..depth {
            self.pop_layer();
        }
        Ok(())
    }
}

/// One native surface placement recorded while a frame painted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placement {
    surface: CompositionSurfaceId,
    /// The scene length when it was placed, to carry it with a cached view's reused paint.
    scene_index: usize,
    /// Whether it was placed while the overlay surface was being painted.
    overlay: bool,
}

/// What a frame records for its window's composition. Empty unless composition is enabled.
#[derive(Default)]
pub(crate) struct FrameComposition {
    /// The GPUI surface each stretch of the scene targets, from its start index.
    pub(crate) starts: Vec<(CompositionSurfaceId, usize)>,
    placements: Vec<Placement>,
}

impl FrameComposition {
    pub(crate) fn clear(&mut self) {
        self.starts.clear();
        self.placements.clear();
    }

    fn current(&self) -> Option<CompositionSurfaceId> {
        self.starts.last().map(|(surface, _)| *surface)
    }

    fn switch_to(&mut self, surface: CompositionSurfaceId, scene_len: usize) {
        if let Some((current, start)) = self.starts.last_mut() {
            if *current == surface {
                return;
            }
            // An empty stretch is replaced rather than kept.
            if *start == scene_len {
                *current = surface;
                if self.starts.len() >= 2 && self.starts[self.starts.len() - 2].0 == surface {
                    self.starts.pop();
                }
                return;
            }
        }
        self.starts.push((surface, scene_len));
    }
}

/// A window's composition: its surface tree, the platform surfaces in it, and whether the
/// window presents through it.
pub(crate) struct WindowCompositionState {
    tree: CompositionTree,
    platform_surfaces: FxHashMap<CompositionSurfaceId, Rc<ManagedPlatformSurface>>,
    base_surface: CompositionSurfaceId,
    overlay_surface: CompositionSurfaceId,
    /// A native surface moved or resized; nested surfaces need their parents' origins again.
    geometry_dirty: Rc<Cell<bool>>,
    /// The tree, a surface's visibility or the split changed; the platform needs the order.
    order_dirty: Rc<Cell<bool>>,
    /// Surfaces whose last handle was dropped, removed at the next present.
    pending_removals: Rc<RefCell<Vec<CompositionSurfaceId>>>,
    enabled: bool,
}

impl WindowCompositionState {
    /// Whether a native surface is shown, so the scene must be split around it. Without
    /// one, the whole scene on the base surface draws the same.
    fn splits(&self) -> bool {
        self.platform_surfaces.values().any(|surface| {
            let bounds = surface.bounds.get();
            surface.visible.get() && bounds.size.width.0 > 0 && bounds.size.height.0 > 0
        })
    }
}

/// The [`Window`] field holding its composition.
pub(crate) struct WindowCompositionHandle(Rc<RefCell<WindowCompositionState>>);

impl Default for WindowCompositionHandle {
    fn default() -> Self {
        let mut tree = CompositionTree::new();
        let base_surface = tree
            .insert(CompositionSurfaceKind::Gpui, None)
            .expect("a root can always be inserted");
        let overlay_surface = tree
            .insert(CompositionSurfaceKind::Gpui, None)
            .expect("a root can always be inserted");
        Self(Rc::new(RefCell::new(WindowCompositionState {
            tree,
            platform_surfaces: FxHashMap::default(),
            base_surface,
            overlay_surface,
            geometry_dirty: Rc::new(Cell::new(false)),
            order_dirty: Rc::new(Cell::new(false)),
            pending_removals: Rc::new(RefCell::new(Vec::new())),
            enabled: false,
        })))
    }
}

impl WindowCompositionHandle {
    /// Whether [`Window::enable_window_composition`] succeeded for this window.
    pub(crate) fn enabled(&self) -> bool {
        self.0.borrow().enabled
    }
}

/// A platform surface whose geometry and visibility GPUI tracks, so presenting knows when
/// the platform's order and the scene split must change.
struct ManagedPlatformSurface {
    platform_surface: Rc<dyn PlatformSurfaceAttachment>,
    bounds: Cell<Bounds<DevicePixels>>,
    visible: Cell<bool>,
    /// Shown while placed by [`WindowCompositionSurface::place`] in the presented frame.
    placement_managed: Cell<bool>,
    /// Where the surface was last placed: above (`true`) or below the overlay surface.
    in_overlay: Cell<bool>,
    geometry_dirty: Rc<Cell<bool>>,
    order_dirty: Rc<Cell<bool>>,
}

impl PlatformSurfaceAttachment for ManagedPlatformSurface {
    fn set_bounds(&self, bounds: Bounds<DevicePixels>) -> Result<()> {
        if self.bounds.get() == bounds {
            return Ok(());
        }
        let was_empty = self.bounds.get().size.width.0 <= 0 || self.bounds.get().size.height.0 <= 0;
        self.platform_surface.set_bounds(bounds)?;
        self.bounds.set(bounds);
        self.geometry_dirty.set(true);
        let is_empty = bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0;
        if was_empty != is_empty {
            self.order_dirty.set(true);
        }
        Ok(())
    }

    fn bounds(&self) -> Bounds<DevicePixels> {
        self.bounds.get()
    }

    fn set_parent_origin(&self, origin: Point<DevicePixels>) -> Result<()> {
        self.platform_surface.set_parent_origin(origin)
    }

    fn compositor_recreated(&self, platform_context: &dyn Any) -> Result<()> {
        self.platform_surface.compositor_recreated(platform_context)
    }

    fn commit(&self) -> Result<()> {
        self.platform_surface.commit()
    }

    fn set_compositor_recreated_callback(
        &self,
        callback: Rc<dyn Fn(Box<dyn Any>) -> Result<()>>,
    ) -> Result<()> {
        self.platform_surface
            .set_compositor_recreated_callback(callback)
    }

    fn set_visible(&self, visible: bool) -> Result<()> {
        if self.visible.get() == visible {
            return Ok(());
        }
        self.platform_surface.set_visible(visible)?;
        self.visible.set(visible);
        self.order_dirty.set(true);
        Ok(())
    }

    fn platform_handle(&self) -> Result<Box<dyn Any>> {
        self.platform_surface.platform_handle()
    }
}

struct WindowCompositionSurfaceInner {
    id: CompositionSurfaceId,
    platform_surface: Option<Rc<ManagedPlatformSurface>>,
    pending_removals: Weak<RefCell<Vec<CompositionSurfaceId>>>,
    order_dirty: Rc<Cell<bool>>,
}

impl Drop for WindowCompositionSurfaceInner {
    fn drop(&mut self) {
        let Some(pending_removals) = self.pending_removals.upgrade() else {
            return;
        };
        if let Some(platform_surface) = &self.platform_surface {
            platform_surface.set_visible(false).log_err();
        }
        pending_removals.borrow_mut().push(self.id);
        self.order_dirty.set(true);
    }
}

/// A stable handle to a surface in a window composition tree.
///
/// Dropping the last clone removes the surface from the window: a native surface is hidden
/// at once and leaves the platform's tree at the window's next present.
#[derive(Clone)]
pub struct WindowCompositionSurface(Rc<WindowCompositionSurfaceInner>);

impl WindowCompositionSurface {
    /// Returns this surface's stable identity.
    pub fn id(&self) -> CompositionSurfaceId {
        self.0.id
    }

    /// Returns the platform surface used to attach native content.
    pub fn platform_surface(&self) -> Result<&dyn PlatformSurfaceAttachment> {
        self.0
            .platform_surface
            .as_deref()
            .map(|surface| surface as &dyn PlatformSurfaceAttachment)
            .context("this composition surface is rendered by GPUI")
    }

    /// Returns the platform attachment object a native view is hosted into: on Windows the
    /// surface's `IDCompositionVisual` as a `windows::core::IUnknown`.
    pub fn platform_handle(&self) -> Result<Box<dyn Any>> {
        self.platform_surface()?.platform_handle()
    }

    /// Places a native surface at `bounds` (window logical pixels) for the frame being
    /// painted. Call it from the hosting element's paint every frame the surface should
    /// show: a surface placed once is hidden in every presented frame that did not place it.
    /// Placed while deferred draws paint, the surface moves above the overlay surface;
    /// placed while the root view paints, below it.
    pub fn place(&self, bounds: Bounds<Pixels>, window: &mut Window) -> Result<()> {
        window.invalidator.debug_assert_paint();
        let surface = self
            .0
            .platform_surface
            .as_ref()
            .context("only native composition surfaces are placed")?;
        surface.placement_managed.set(true);
        surface.set_bounds(bounds.to_device_pixels(window.scale_factor()))?;
        let overlay = {
            let state = window.composition.0.borrow();
            window.next_frame.composition.current() == Some(state.overlay_surface)
        };
        let scene_index = window.next_frame.scene.len();
        window.next_frame.composition.placements.push(Placement {
            surface: self.0.id,
            scene_index,
            overlay,
        });
        Ok(())
    }

    /// Commits the platform compositor so native content attached to this surface since its
    /// last placement (for example a hosted view's visual) shows without waiting for a
    /// geometry change.
    pub fn commit(&self) -> Result<()> {
        self.platform_surface()?.commit()
    }

    /// Shows or hides a native surface by hand. A surface shown this way is no longer
    /// hidden for not being placed.
    pub fn set_visible(&self, visible: bool) -> Result<()> {
        let surface = self
            .0
            .platform_surface
            .as_ref()
            .context("only native composition surfaces can be hidden")?;
        surface.placement_managed.set(false);
        surface.set_visible(visible)
    }
}

/// Controls the surface tree composited into a window. Get one from
/// [`Window::enable_window_composition`].
pub struct WindowComposition<'a> {
    platform_window: &'a dyn PlatformWindow,
    state: Rc<RefCell<WindowCompositionState>>,
}

impl WindowComposition<'_> {
    /// Returns the GPUI surface rendered below native content: the root view.
    pub fn base_surface(&self) -> CompositionSurfaceId {
        self.state.borrow().base_surface
    }

    /// Returns the GPUI surface rendered above native content: deferred and window-level
    /// draws.
    pub fn overlay_surface(&self) -> CompositionSurfaceId {
        self.state.borrow().overlay_surface
    }

    /// Creates a platform-native surface as a root of the composition tree, below the
    /// overlay surface. It starts empty (zero bounds); place it with
    /// [`WindowCompositionSurface::place`].
    pub fn create_native_surface(&self) -> Result<WindowCompositionSurface> {
        let platform_surface = self.platform_window.create_native_surface()?;
        let (managed, pending_removals, order_dirty) = {
            let state = self.state.borrow();
            let managed = Rc::new(ManagedPlatformSurface {
                bounds: Cell::new(platform_surface.bounds()),
                platform_surface,
                visible: Cell::new(true),
                placement_managed: Cell::new(false),
                in_overlay: Cell::new(false),
                geometry_dirty: state.geometry_dirty.clone(),
                order_dirty: state.order_dirty.clone(),
            });
            (
                managed,
                Rc::downgrade(&state.pending_removals),
                state.order_dirty.clone(),
            )
        };
        let id = {
            let mut state = self.state.borrow_mut();
            let id = state.tree.insert(CompositionSurfaceKind::Native, None)?;
            let overlay_surface = state.overlay_surface;
            state.tree.place_below(id, overlay_surface)?;
            state.platform_surfaces.insert(id, managed.clone());
            id
        };
        if let Err(error) = self.synchronize_platform_order() {
            managed.set_visible(false).log_err();
            let mut state = self.state.borrow_mut();
            state.platform_surfaces.remove(&id);
            state.tree.remove(id).log_err();
            drop(state);
            self.synchronize_platform_order().log_err();
            return Err(error);
        }
        Ok(WindowCompositionSurface(Rc::new(
            WindowCompositionSurfaceInner {
                id,
                platform_surface: Some(managed),
                pending_removals,
                order_dirty,
            },
        )))
    }

    /// Creates another GPUI-rendered surface in the composition tree. Paint onto it with
    /// [`Window::with_composition_surface`].
    pub fn create_gpui_surface(
        &self,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<WindowCompositionSurface> {
        let id = self
            .state
            .borrow_mut()
            .tree
            .insert(CompositionSurfaceKind::Gpui, parent)?;
        if let Err(error) = self.synchronize_platform_order() {
            self.state.borrow_mut().tree.remove(id).log_err();
            self.synchronize_platform_order().log_err();
            return Err(error);
        }
        let state = self.state.borrow();
        Ok(WindowCompositionSurface(Rc::new(
            WindowCompositionSurfaceInner {
                id,
                platform_surface: None,
                pending_removals: Rc::downgrade(&state.pending_removals),
                order_dirty: state.order_dirty.clone(),
            },
        )))
    }

    /// Places `surface` immediately above `sibling`.
    pub fn place_above(
        &self,
        surface: CompositionSurfaceId,
        sibling: CompositionSurfaceId,
    ) -> Result<()> {
        anyhow::ensure!(
            surface != self.state.borrow().base_surface,
            "the GPUI base surface cannot be reordered"
        );
        self.change_tree(|tree| tree.place_above(surface, sibling))
    }

    /// Places `surface` immediately below `sibling`.
    pub fn place_below(
        &self,
        surface: CompositionSurfaceId,
        sibling: CompositionSurfaceId,
    ) -> Result<()> {
        let base_surface = self.state.borrow().base_surface;
        anyhow::ensure!(
            surface != base_surface && sibling != base_surface,
            "surfaces cannot be placed below or move the GPUI base surface"
        );
        self.change_tree(|tree| tree.place_below(surface, sibling))
    }

    /// Moves `surface` under a new parent, placing it above existing children.
    pub fn reparent(
        &self,
        surface: CompositionSurfaceId,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<()> {
        anyhow::ensure!(
            surface != self.state.borrow().base_surface,
            "the GPUI base surface cannot be reparented"
        );
        self.change_tree(|tree| tree.reparent(surface, parent))
    }

    /// Removes a surface now, putting its children where it was.
    pub fn remove_surface(&self, surface: CompositionSurfaceId) -> Result<()> {
        let mut state = self.state.borrow_mut();
        if surface == state.base_surface || surface == state.overlay_surface {
            bail!("the default GPUI composition surfaces cannot be removed");
        }
        let previous_tree = state.tree.clone();
        let platform_surface = state.platform_surfaces.get(&surface).cloned();
        let was_visible = platform_surface
            .as_ref()
            .is_none_or(|surface| surface.visible.get());
        if let Some(platform_surface) = &platform_surface {
            platform_surface.set_visible(false)?;
        }
        state.tree.remove(surface)?;
        state.platform_surfaces.remove(&surface);
        drop(state);
        if let Err(error) = self.synchronize_platform_order() {
            let mut state = self.state.borrow_mut();
            state.tree = previous_tree;
            if let Some(platform_surface) = platform_surface {
                platform_surface.set_visible(was_visible).log_err();
                state.platform_surfaces.insert(surface, platform_surface);
            }
            drop(state);
            self.synchronize_platform_order().log_err();
            return Err(error);
        }
        Ok(())
    }

    /// Returns the renderer kind for a surface.
    pub fn surface_kind(&self, surface: CompositionSurfaceId) -> Result<CompositionSurfaceKind> {
        self.state.borrow().tree.kind(surface)
    }

    /// Returns a surface's parent.
    pub fn parent(&self, surface: CompositionSurfaceId) -> Result<Option<CompositionSurfaceId>> {
        self.state.borrow().tree.parent(surface)
    }

    /// Returns the ordered children of a surface, or the root surfaces when `parent` is
    /// `None`.
    pub fn children(
        &self,
        parent: Option<CompositionSurfaceId>,
    ) -> Result<Vec<CompositionSurfaceId>> {
        Ok(self.state.borrow().tree.children(parent)?.to_vec())
    }

    /// Applies `change` to the tree and the platform, or neither.
    fn change_tree(&self, change: impl FnOnce(&mut CompositionTree) -> Result<()>) -> Result<()> {
        let previous_tree = self.state.borrow().tree.clone();
        change(&mut self.state.borrow_mut().tree)?;
        if let Err(error) = self.synchronize_platform_order() {
            self.state.borrow_mut().tree = previous_tree;
            self.synchronize_platform_order().log_err();
            return Err(error);
        }
        Ok(())
    }

    /// Hands the platform the tree's order and every surface's geometry.
    fn synchronize_platform_order(&self) -> Result<()> {
        let surfaces = self.platform_order()?;
        self.platform_window.set_composition_order(&surfaces)?;
        let state = self.state.borrow();
        state.geometry_dirty.set(false);
        state.order_dirty.set(false);
        Ok(())
    }

    /// The tree's surfaces in order, with their geometry, as the platform is handed them.
    /// The overlay surface is left out while the scene is not split, so the platform
    /// releases what draws it.
    fn platform_order(&self) -> Result<Vec<PlatformCompositionSurface>> {
        let state = self.state.borrow();
        let splits = state.splits();
        let mut origins = FxHashMap::default();
        let mut surfaces = Vec::new();
        for id in state.tree.flattened() {
            if !splits && id == state.overlay_surface {
                continue;
            }
            let parent = state.tree.parent(id)?;
            let parent_origin = parent
                .and_then(|parent| origins.get(&parent).copied())
                .unwrap_or_default();
            let content = match state.tree.kind(id)? {
                CompositionSurfaceKind::Gpui => PlatformCompositionSurfaceContent::Gpui,
                CompositionSurfaceKind::Native => PlatformCompositionSurfaceContent::Native(
                    state
                        .platform_surfaces
                        .get(&id)
                        .context("native composition surface is missing")?
                        .clone(),
                ),
            };
            let window_bounds = match &content {
                PlatformCompositionSurfaceContent::Gpui => None,
                PlatformCompositionSurfaceContent::Native(platform_surface) => {
                    Some(platform_surface.bounds())
                }
            };
            let window_origin = window_bounds.map_or_else(Point::default, |bounds| bounds.origin);
            origins.insert(id, window_origin);
            surfaces.push(PlatformCompositionSurface {
                id,
                parent,
                window_origin,
                parent_origin,
                window_bounds,
                content,
            });
        }
        Ok(surfaces)
    }
}

impl Window {
    /// Enables native window composition and returns its controller. Calling it again
    /// returns a controller for the same tree.
    ///
    /// GPUI's root view is rendered below the native surfaces created by the controller,
    /// and deferred and window-level draws (popovers, menus, dialogs, tooltips) above them.
    /// Fails on platforms without a composition adapter (everything but Windows today) and
    /// on Windows when DirectComposition is disabled; the window then keeps presenting as
    /// before.
    pub fn enable_window_composition(&self) -> Result<WindowComposition<'_>> {
        self.platform_window.enable_window_composition()?;
        let composition = WindowComposition {
            platform_window: self.platform_window.as_ref(),
            state: self.composition.0.clone(),
        };
        if !composition.state.borrow().enabled {
            composition.synchronize_platform_order()?;
            composition.state.borrow_mut().enabled = true;
        }
        Ok(composition)
    }

    /// Whether [`Self::enable_window_composition`] succeeded for this window.
    pub fn is_window_composition_enabled(&self) -> bool {
        self.composition.enabled()
    }

    /// Paints a scope of scene operations onto a GPUI surface of this window's composition
    /// tree, then restores the previous surface. Without composition it just paints.
    ///
    /// Surface switches inside a cached view are carried with its reused paint.
    pub fn with_composition_surface<R>(
        &mut self,
        surface: CompositionSurfaceId,
        paint: impl FnOnce(&mut Self) -> R,
    ) -> Result<R> {
        self.invalidator.debug_assert_paint();
        if !self.composition.enabled() {
            return Ok(paint(self));
        }
        anyhow::ensure!(
            self.composition.0.borrow().tree.kind(surface)? == CompositionSurfaceKind::Gpui,
            "paint operations can only target GPUI composition surfaces"
        );
        let previous_surface = self
            .next_frame
            .composition
            .current()
            .context("composition paint scope has no base surface")?;
        switch_surface(self, surface);
        let result = paint(self);
        switch_surface(self, previous_surface);
        Ok(result)
    }
}

fn switch_surface(window: &mut Window, surface: CompositionSurfaceId) {
    let scene_len = window.next_frame.scene.len();
    window.next_frame.composition.switch_to(surface, scene_len);
}

/// Paints what follows, the root view, onto the base surface.
pub(crate) fn begin_base(window: &mut Window) {
    if !window.composition.enabled() {
        return;
    }
    let surface = window.composition.0.borrow().base_surface;
    switch_surface(window, surface);
}

/// Paints what follows, deferred and window-level draws, onto the overlay surface.
pub(crate) fn begin_overlay(window: &mut Window) {
    if !window.composition.enabled() {
        return;
    }
    let surface = window.composition.0.borrow().overlay_surface;
    switch_surface(window, surface);
}

/// Carries the surface switches and placements last frame made within `scenes` (a range of
/// its scene's paint operations) into the frame being painted, as `Window::reuse_paint`
/// replays that range. Call it before the replay.
pub(crate) fn reuse_paint(window: &mut Window, scenes: Range<usize>) {
    let previous = &window.rendered_frame.composition;
    if previous.starts.is_empty() && previous.placements.is_empty() {
        return;
    }
    let offset = window.next_frame.scene.len();
    let shift = |index: usize| index - scenes.start + offset;

    let first = previous
        .placements
        .partition_point(|placement| placement.scene_index < scenes.start);
    let last = previous
        .placements
        .partition_point(|placement| placement.scene_index < scenes.end);
    // A placement at the range's end belongs to it when the range painted nothing after it.
    let last = previous.placements[last..]
        .iter()
        .take_while(|placement| placement.scene_index == scenes.end && scenes.start < scenes.end)
        .count()
        + last;
    let placements = previous.placements[first..last]
        .iter()
        .map(|placement| Placement {
            scene_index: shift(placement.scene_index),
            ..*placement
        })
        .collect::<Vec<_>>();

    let first = previous
        .starts
        .partition_point(|(_, start)| *start < scenes.start);
    let last = previous
        .starts
        .partition_point(|(_, start)| *start < scenes.end);
    let starts = previous.starts[first..last].to_vec();

    let next = &mut window.next_frame.composition;
    next.placements.extend(placements);
    if starts.is_empty() {
        return;
    }
    let Some(surface) = next.current() else {
        return;
    };
    for (reused, start) in starts {
        next.switch_to(reused, shift(start));
    }
    next.switch_to(surface, offset + scenes.len());
}

/// Removes the surfaces whose handles were dropped. Returns whether any was removed.
fn apply_pending_removals(state: &mut WindowCompositionState) -> bool {
    let removals = std::mem::take(&mut *state.pending_removals.borrow_mut());
    let mut removed = false;
    for surface in removals {
        if surface == state.base_surface
            || surface == state.overlay_surface
            || !state.tree.contains(surface)
        {
            continue;
        }
        state.tree.remove(surface).log_err();
        state.platform_surfaces.remove(&surface);
        removed = true;
    }
    removed
}

/// Shows the native surfaces placed in the frame being presented and hides the rest, and
/// moves each to the side of the overlay surface it was placed on. Returns whether the
/// tree's order changed.
fn apply_placements(state: &mut WindowCompositionState, placements: &[Placement]) -> bool {
    let mut restack = Vec::new();
    for (id, surface) in &state.platform_surfaces {
        if !surface.placement_managed.get() {
            continue;
        }
        let placement = placements.iter().rev().find(|placement| placement.surface == *id);
        surface.set_visible(placement.is_some()).log_err();
        if let Some(placement) = placement
            && surface.in_overlay.replace(placement.overlay) != placement.overlay
        {
            restack.push((*id, placement.overlay));
        }
    }
    let overlay = state.overlay_surface;
    let mut changed = false;
    for (id, above_overlay) in restack {
        if state.tree.parent(id).ok().flatten().is_some() {
            continue;
        }
        let result = if above_overlay {
            state.tree.place_above(id, overlay)
        } else {
            state.tree.place_below(id, overlay)
        };
        changed |= result.log_err().is_some();
    }
    changed
}

/// Presents the frame last drawn: on the window's one surface, or split along the
/// composition tree while a native surface is shown.
pub(crate) fn present(window: &mut Window) {
    let state = window.composition.0.clone();
    if !state.borrow().enabled {
        window.platform_window.draw(&window.rendered_frame.scene);
        return;
    }

    let order_changed = {
        let mut state = state.borrow_mut();
        let removed = apply_pending_removals(&mut state);
        let restacked = apply_placements(&mut state, &window.rendered_frame.composition.placements);
        removed || restacked
    };
    let needs_sync = {
        let state = state.borrow();
        order_changed
            || state.order_dirty.get()
            || (state.geometry_dirty.get() && state.tree.has_nested())
    };
    if needs_sync {
        let composition = WindowComposition {
            platform_window: window.platform_window.as_ref(),
            state: state.clone(),
        };
        if let Err(error) = composition.synchronize_platform_order() {
            log::error!("updating window composition: {error:#}");
        }
    }

    let state = state.borrow();
    let scene = &window.rendered_frame.scene;
    if !state.splits() {
        drop(state);
        window.platform_window.draw(scene);
        return;
    }
    let layers = composed_scene_layers(
        &state.tree,
        &window.rendered_frame.composition.starts,
        scene.len(),
    )
    .unwrap_or_else(|error| {
        log::error!("invalid window composition scene: {error:#}");
        vec![ComposedSceneLayer {
            surface: state.base_surface,
            ranges: vec![0..scene.len()],
        }]
    });
    drop(state);
    window
        .platform_window
        .draw_composed(ComposedScene::new(scene, layers));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContentMask, Quad, ScaledPixels, point, size};

    fn quad() -> Quad {
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(10.), ScaledPixels(10.)),
        );
        Quad {
            bounds,
            content_mask: ContentMask {
                bounds,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn layer_bounds() -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(100.), ScaledPixels(100.)),
        )
    }

    #[test]
    fn composition_surfaces_have_stable_identity_and_explicit_order() -> Result<()> {
        let mut tree = CompositionTree::new();
        let base = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let webview = tree.insert(CompositionSurfaceKind::Native, None)?;
        let overlay = tree.insert(CompositionSurfaceKind::Gpui, None)?;

        tree.place_below(overlay, webview)?;

        assert_eq!(tree.flattened(), [base, overlay, webview]);
        assert_eq!(tree.kind(webview)?, CompositionSurfaceKind::Native);
        Ok(())
    }

    #[test]
    fn composition_tree_rejects_cycles_and_cross_parent_ordering() -> Result<()> {
        let mut tree = CompositionTree::new();
        let parent = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let child = tree.insert(CompositionSurfaceKind::Native, Some(parent))?;
        let sibling = tree.insert(CompositionSurfaceKind::Gpui, None)?;

        assert!(tree.reparent(parent, Some(child)).is_err());
        assert!(tree.place_above(child, sibling).is_err());
        assert_eq!(tree.parent(parent)?, None);
        assert_eq!(tree.parent(child)?, Some(parent));
        assert!(tree.has_nested());
        Ok(())
    }

    #[test]
    fn removing_a_surface_preserves_and_reparents_its_children() -> Result<()> {
        let mut tree = CompositionTree::new();
        let parent = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let child = tree.insert(CompositionSurfaceKind::Native, Some(parent))?;

        tree.remove(parent)?;

        assert_eq!(tree.parent(child)?, None);
        assert_eq!(tree.flattened(), [child]);
        Ok(())
    }

    #[test]
    fn scene_ranges_follow_tree_order_and_drop_empty_segments() -> Result<()> {
        let mut tree = CompositionTree::new();
        let base = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let native = tree.insert(CompositionSurfaceKind::Native, None)?;
        let overlay = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let starts = [(base, 0), (overlay, 4), (base, 7), (overlay, 10)];

        let layers = composed_scene_layers(&tree, &starts, 10)?;

        let [base_layer, overlay_layer] = layers.as_slice() else {
            panic!("expected base and overlay scene layers");
        };
        assert_eq!(base_layer.surface, base);
        assert_eq!(base_layer.ranges, [0..4, 7..10]);
        assert_eq!(overlay_layer.surface, overlay);
        assert_eq!(overlay_layer.ranges, [4..7]);
        assert_eq!(tree.kind(native)?, CompositionSurfaceKind::Native);
        Ok(())
    }

    #[test]
    fn scene_ranges_reject_non_gpui_targets_and_non_monotonic_markers() -> Result<()> {
        let mut tree = CompositionTree::new();
        let base = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let native = tree.insert(CompositionSurfaceKind::Native, None)?;

        assert!(composed_scene_layers(&tree, &[(native, 0)], 1).is_err());
        assert!(composed_scene_layers(&tree, &[(base, 2), (base, 1)], 2).is_err());
        Ok(())
    }

    #[test]
    fn surface_ranges_split_inside_a_layer_replay_as_balanced_scenes() -> Result<()> {
        let mut tree = CompositionTree::new();
        let base = tree.insert(CompositionSurfaceKind::Gpui, None)?;
        let overlay = tree.insert(CompositionSurfaceKind::Gpui, None)?;

        let mut scene = Scene::default();
        scene.push_layer(layer_bounds());
        scene.insert_primitive(quad());
        let overlay_start = scene.len();
        scene.insert_primitive(quad());
        scene.pop_layer();
        let base_start = scene.len();
        scene.insert_primitive(quad());
        scene.finish();

        let starts = [(base, 0), (overlay, overlay_start), (base, base_start)];
        let layers = composed_scene_layers(&tree, &starts, scene.len())?;
        let composed = ComposedScene::new(&scene, layers);
        let mut quads_by_surface = Vec::new();
        for layer in composed.layers() {
            assert!(!composed.layer_is_whole_scene(layer));
            let surface_scene = composed.layer_scene(layer)?;
            quads_by_surface.push((layer.surface, surface_scene.quads.len()));
        }

        assert_eq!(quads_by_surface, [(base, 2), (overlay, 1)]);
        Ok(())
    }

    #[test]
    fn balanced_replay_rejects_invalid_ranges_and_stays_balanced() {
        let mut source = Scene::default();
        source.push_layer(layer_bounds());
        source.insert_primitive(quad());
        source.pop_layer();
        // `pop_layer` records an end without a matching start as is.
        source.pop_layer();

        let mut replayed = Scene::default();
        #[allow(clippy::reversed_empty_ranges)]
        let reversed = 1..0;
        assert!(replayed.replay_balanced(reversed, &source).is_err());
        assert!(replayed.replay_balanced(0..source.len() + 1, &source).is_err());
        assert!(replayed.replay_balanced(0..source.len(), &source).is_err());
        assert!(replayed.paint_operations.is_empty());
    }

    #[test]
    fn empty_layers_do_not_make_a_scene_drawable() {
        let mut scene = Scene::default();
        scene.push_layer(layer_bounds());
        scene.pop_layer();

        assert_ne!(scene.len(), 0);
        assert!(scene.is_empty());
        scene.insert_primitive(quad());
        assert!(!scene.is_empty());
    }

    #[test]
    fn empty_stretches_are_replaced_when_switching_surfaces() {
        let mut tree = CompositionTree::new();
        let base = tree.insert(CompositionSurfaceKind::Gpui, None).unwrap();
        let overlay = tree.insert(CompositionSurfaceKind::Gpui, None).unwrap();
        let mut frame = FrameComposition::default();

        frame.switch_to(base, 0);
        frame.switch_to(overlay, 0);
        assert_eq!(frame.starts, [(overlay, 0)]);
        frame.switch_to(base, 3);
        frame.switch_to(overlay, 3);
        frame.switch_to(base, 3);
        assert_eq!(frame.starts, [(overlay, 0), (base, 3)]);
    }
}
