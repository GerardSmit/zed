use anyhow::Error;
use etagere::euclid::{Point2D, Vector2D};
use lyon::geom::Angle;
use lyon::math::{Vector, vector};
use lyon::path::traits::SvgPathBuilder;
use lyon::path::{ArcFlags, Polygon};
use lyon::tessellation::{
    BuffersBuilder, FillTessellator, FillVertex, StrokeTessellator, StrokeVertex, VertexBuffers,
};

pub use lyon::math::Transform;
pub use lyon::tessellation::{FillOptions, FillRule, StrokeOptions};

use crate::{Path, Pixels, Point, point, px};

/// Style of the PathBuilder
pub enum PathStyle {
    /// Stroke style
    Stroke(StrokeOptions),
    /// Fill style
    Fill(FillOptions),
}

/// A [`Path`] builder.
pub struct PathBuilder {
    raw: lyon::path::builder::WithSvg<lyon::path::BuilderImpl>,
    transform: Option<lyon::math::Transform>,
    /// PathStyle of the PathBuilder
    pub style: PathStyle,
    dash_array: Option<Vec<Pixels>>,
}

impl From<lyon::path::Builder> for PathBuilder {
    fn from(builder: lyon::path::Builder) -> Self {
        Self {
            raw: builder.with_svg(),
            ..Default::default()
        }
    }
}

impl From<lyon::path::builder::WithSvg<lyon::path::BuilderImpl>> for PathBuilder {
    fn from(raw: lyon::path::builder::WithSvg<lyon::path::BuilderImpl>) -> Self {
        Self {
            raw,
            ..Default::default()
        }
    }
}

impl From<lyon::math::Point> for Point<Pixels> {
    fn from(p: lyon::math::Point) -> Self {
        point(px(p.x), px(p.y))
    }
}

impl From<Point<Pixels>> for lyon::math::Point {
    fn from(p: Point<Pixels>) -> Self {
        lyon::math::point(p.x.0, p.y.0)
    }
}

impl From<Point<Pixels>> for Vector {
    fn from(p: Point<Pixels>) -> Self {
        vector(p.x.0, p.y.0)
    }
}

impl From<Point<Pixels>> for Point2D<f32, Pixels> {
    fn from(p: Point<Pixels>) -> Self {
        Point2D::new(p.x.0, p.y.0)
    }
}

impl Default for PathBuilder {
    fn default() -> Self {
        Self {
            raw: lyon::path::Path::builder().with_svg(),
            style: PathStyle::Fill(FillOptions::default()),
            transform: None,
            dash_array: None,
        }
    }
}

impl PathBuilder {
    /// Creates a new [`PathBuilder`] to build a Stroke path.
    pub fn stroke(width: Pixels) -> Self {
        Self {
            style: PathStyle::Stroke(StrokeOptions::default().with_line_width(width.0)),
            ..Self::default()
        }
    }

    /// Creates a new [`PathBuilder`] to build a Fill path.
    pub fn fill() -> Self {
        Self::default()
    }

    /// Sets the style of the [`PathBuilder`].
    pub fn with_style(self, style: PathStyle) -> Self {
        Self { style, ..self }
    }

    /// Sets the dash array of the [`PathBuilder`].
    ///
    /// [MDN](https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/stroke-dasharray)
    pub fn dash_array(mut self, dash_array: &[Pixels]) -> Self {
        // If an odd number of values is provided, then the list of values is repeated to yield an even number of values.
        // Thus, 5,3,2 is equivalent to 5,3,2,5,3,2.
        let array = if dash_array.len() % 2 == 1 {
            let mut new_dash_array = dash_array.to_vec();
            new_dash_array.extend_from_slice(dash_array);
            new_dash_array
        } else {
            dash_array.to_vec()
        };

        self.dash_array = Some(array);
        self
    }

    /// Move the current point to the given point.
    #[inline]
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.raw.move_to(to.into());
    }

    /// Draw a straight line from the current point to the given point.
    #[inline]
    pub fn line_to(&mut self, to: Point<Pixels>) {
        self.raw.line_to(to.into());
    }

    /// Draw a curve from the current point to the given point, using the given control point.
    #[inline]
    pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) {
        self.raw.quadratic_bezier_to(ctrl.into(), to.into());
    }

    /// Adds a cubic Bézier to the [`Path`] given its two control points
    /// and its end point.
    #[inline]
    pub fn cubic_bezier_to(
        &mut self,
        to: Point<Pixels>,
        control_a: Point<Pixels>,
        control_b: Point<Pixels>,
    ) {
        self.raw
            .cubic_bezier_to(control_a.into(), control_b.into(), to.into());
    }

    /// Adds an elliptical arc.
    pub fn arc_to(
        &mut self,
        radii: Point<Pixels>,
        x_rotation: Pixels,
        large_arc: bool,
        sweep: bool,
        to: Point<Pixels>,
    ) {
        self.raw.arc_to(
            radii.into(),
            Angle::degrees(x_rotation.into()),
            ArcFlags { large_arc, sweep },
            to.into(),
        );
    }

    /// Equivalent to `arc_to` in relative coordinates.
    pub fn relative_arc_to(
        &mut self,
        radii: Point<Pixels>,
        x_rotation: Pixels,
        large_arc: bool,
        sweep: bool,
        to: Point<Pixels>,
    ) {
        self.raw.relative_arc_to(
            radii.into(),
            Angle::degrees(x_rotation.into()),
            ArcFlags { large_arc, sweep },
            to.into(),
        );
    }

    /// Adds a polygon.
    pub fn add_polygon(&mut self, points: &[Point<Pixels>], closed: bool) {
        let points = points.iter().copied().map(|p| p.into()).collect::<Vec<_>>();
        self.raw.add_polygon(Polygon {
            points: points.as_ref(),
            closed,
        });
    }

    /// Close the current sub-path.
    #[inline]
    pub fn close(&mut self) {
        self.raw.close();
    }

    /// Applies a transform to the path.
    #[inline]
    pub fn transform(&mut self, transform: Transform) {
        self.transform = Some(transform);
    }

    /// Applies a translation to the path.
    #[inline]
    pub fn translate(&mut self, to: Point<Pixels>) {
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_translate(Vector2D::new(to.x.0, to.y.0)));
        } else {
            self.transform = Some(Transform::translation(to.x.0, to.y.0))
        }
    }

    /// Applies a scale to the path.
    #[inline]
    pub fn scale(&mut self, scale: f32) {
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_scale(scale, scale));
        } else {
            self.transform = Some(Transform::scale(scale, scale));
        }
    }

    /// Applies a rotation to the path.
    ///
    /// The `angle` is in degrees value in the range 0.0 to 360.0.
    #[inline]
    pub fn rotate(&mut self, angle: f32) {
        let radians = angle.to_radians();
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_rotate(Angle::radians(radians)));
        } else {
            self.transform = Some(Transform::rotation(Angle::radians(radians)));
        }
    }

    /// Builds into a [`Path`].
    #[inline]
    pub fn build(self) -> Result<Path<Pixels>, Error> {
        let path = if let Some(transform) = self.transform {
            self.raw.build().transformed(&transform)
        } else {
            self.raw.build()
        };

        // Tessellate the shape with its first point at the origin, and keep
        // the triangles: the same shape built again, wherever it is drawn
        // (a sparkline in every row, a chart redrawn each frame), is then
        // moved rather than tessellated again. A miss tessellates the same
        // moved shape, so a hit gives exactly what a miss would.
        let Some(origin) = path.iter().next().map(|event| event.from()) else {
            return Ok(Self::build_path(VertexBuffers::new()));
        };
        let path = path.transformed(&Transform::translation(-origin.x, -origin.y));
        let key = path_cache::key(&path, &self.style, self.dash_array.as_deref());
        let buffers = match path_cache::get(&key) {
            Some(buffers) => buffers,
            None => {
                let buffers = match &self.style {
                    PathStyle::Stroke(options) => {
                        Self::tessellate_stroke(self.dash_array, &path, options)?
                    }
                    PathStyle::Fill(options) => Self::tessellate_fill(&path, options)?,
                };
                path_cache::insert(key, buffers)
            }
        };
        Ok(Self::build_path_at(&buffers, origin.to_vector()))
    }

    fn tessellate_fill(
        path: &lyon::path::Path,
        options: &FillOptions,
    ) -> Result<VertexBuffers<lyon::math::Point, u16>, Error> {
        // Will contain the result of the tessellation.
        let mut buf: VertexBuffers<lyon::math::Point, u16> = VertexBuffers::new();
        let mut tessellator = FillTessellator::new();

        // Compute the tessellation.
        tessellator.tessellate_path(
            path,
            options,
            &mut BuffersBuilder::new(&mut buf, |vertex: FillVertex| vertex.position()),
        )?;

        Ok(buf)
    }

    fn tessellate_stroke(
        dash_array: Option<Vec<Pixels>>,
        path: &lyon::path::Path,
        options: &StrokeOptions,
    ) -> Result<VertexBuffers<lyon::math::Point, u16>, Error> {
        let path = if let Some(dash_array) = dash_array {
            let measurements = lyon::algorithms::measure::PathMeasurements::from_path(path, 0.01);
            let mut sampler = measurements
                .create_sampler(path, lyon::algorithms::measure::SampleType::Normalized);
            let mut builder = lyon::path::Path::builder();

            let total_length = sampler.length();
            let dash_array_len = dash_array.len();
            let mut pos = 0.;
            let mut dash_index = 0;
            while pos < total_length {
                let dash_length = dash_array[dash_index % dash_array_len].0;
                let next_pos = (pos + dash_length).min(total_length);
                if dash_index % 2 == 0 {
                    let start = pos / total_length;
                    let end = next_pos / total_length;
                    sampler.split_range(start..end, &mut builder);
                }
                pos = next_pos;
                dash_index += 1;
            }

            &builder.build()
        } else {
            path
        };

        // Will contain the result of the tessellation.
        let mut buf: VertexBuffers<lyon::math::Point, u16> = VertexBuffers::new();
        let mut tessellator = StrokeTessellator::new();

        // Compute the tessellation.
        tessellator.tessellate_path(
            path,
            options,
            &mut BuffersBuilder::new(&mut buf, |vertex: StrokeVertex| vertex.position()),
        )?;

        Ok(buf)
    }

    /// Builds a [`Path`] from a [`lyon::tessellation::VertexBuffers`].
    pub fn build_path(buf: VertexBuffers<lyon::math::Point, u16>) -> Path<Pixels> {
        Self::build_path_at(&buf, Vector::zero())
    }

    /// Builds a [`Path`] from tessellated buffers, each vertex moved by `offset`.
    fn build_path_at(buf: &VertexBuffers<lyon::math::Point, u16>, offset: Vector) -> Path<Pixels> {
        if buf.vertices.is_empty() {
            return Path::new(Point::default());
        }

        let first_point = buf.vertices[0] + offset;

        let mut path = Path::new(first_point.into());
        for i in 0..buf.indices.len() / 3 {
            let i0 = buf.indices[i * 3] as usize;
            let i1 = buf.indices[i * 3 + 1] as usize;
            let i2 = buf.indices[i * 3 + 2] as usize;

            let v0 = buf.vertices[i0] + offset;
            let v1 = buf.vertices[i1] + offset;
            let v2 = buf.vertices[i2] + offset;

            path.push_triangle(
                (v0.into(), v1.into(), v2.into()),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }

        path
    }
}

/// Tessellated shapes kept from one build to the next, by their outline
/// (moved to start at the origin), style and dashes.
///
/// Per thread, two generations: entries used since the last turn and those
/// used before it. A hit in the older moves the entry to the newer; when the
/// newer outgrows [`KEPT`] shapes or [`KEPT_BYTES`], it becomes the older and
/// the older is dropped. So at most `2 * KEPT_BYTES` (plus one oversized
/// shape) is held, and a shape not built for a whole generation is let go.
/// Ported in spirit from longbridge/gpui-fast's `fast/path_cache.rs`.
mod path_cache {
    use super::{PathStyle, Pixels};
    use collections::FxHashMap;
    use lyon::path::Event;
    use lyon::tessellation::{LineCap, LineJoin, VertexBuffers};
    use std::{cell::RefCell, rc::Rc};

    pub(super) const KEPT: usize = 2048;
    pub(super) const KEPT_BYTES: usize = 8 * 1024 * 1024;

    type Buffers = VertexBuffers<lyon::math::Point, u16>;

    #[derive(Default)]
    struct Generations {
        newer: FxHashMap<Rc<[u32]>, (Rc<Buffers>, usize)>,
        older: FxHashMap<Rc<[u32]>, (Rc<Buffers>, usize)>,
        bytes: usize,
    }

    impl Generations {
        fn get(&mut self, key: &[u32]) -> Option<Rc<Buffers>> {
            if let Some((buffers, _)) = self.newer.get(key) {
                return Some(buffers.clone());
            }
            let (key, (buffers, bytes)) = self.older.remove_entry(key)?;
            self.insert(key, buffers.clone(), bytes);
            Some(buffers)
        }

        fn insert(&mut self, key: Rc<[u32]>, buffers: Rc<Buffers>, bytes: usize) {
            if self.newer.len() >= KEPT || self.bytes + bytes > KEPT_BYTES {
                self.older = std::mem::take(&mut self.newer);
                self.bytes = 0;
            }
            self.bytes += bytes;
            self.newer.insert(key, (buffers, bytes));
        }
    }

    thread_local! {
        static CACHE: RefCell<Generations> = RefCell::default();
    }

    /// The exact key of a shape: every event's points, the style's fields
    /// and the dashes, as bits, so equal keys tessellate identically.
    pub(super) fn key(
        path: &lyon::path::Path,
        style: &PathStyle,
        dash_array: Option<&[Pixels]>,
    ) -> Vec<u32> {
        let mut key = Vec::with_capacity(64);
        let mut point = |key: &mut Vec<u32>, p: lyon::math::Point| {
            key.push(p.x.to_bits());
            key.push(p.y.to_bits());
        };
        for event in path.iter() {
            match event {
                Event::Begin { at } => {
                    key.push(0);
                    point(&mut key, at);
                }
                Event::Line { to, .. } => {
                    key.push(1);
                    point(&mut key, to);
                }
                Event::Quadratic { ctrl, to, .. } => {
                    key.push(2);
                    point(&mut key, ctrl);
                    point(&mut key, to);
                }
                Event::Cubic {
                    ctrl1, ctrl2, to, ..
                } => {
                    key.push(3);
                    point(&mut key, ctrl1);
                    point(&mut key, ctrl2);
                    point(&mut key, to);
                }
                Event::End { close, .. } => key.push(4 + close as u32),
            }
        }
        let cap = |cap: LineCap| cap as u32;
        let join = |join: LineJoin| join as u32;
        match style {
            PathStyle::Stroke(options) => {
                key.extend([
                    u32::MAX,
                    cap(options.start_cap),
                    cap(options.end_cap),
                    join(options.line_join),
                    options.line_width.to_bits(),
                    options.variable_line_width.map_or(u32::MAX, |index| index as u32),
                    options.miter_limit.to_bits(),
                    options.tolerance.to_bits(),
                ]);
            }
            PathStyle::Fill(options) => {
                key.extend([
                    u32::MAX - 1,
                    options.tolerance.to_bits(),
                    options.fill_rule as u32,
                    options.sweep_orientation as u32,
                    options.handle_intersections as u32,
                ]);
            }
        }
        if let Some(dashes) = dash_array {
            key.push(u32::MAX - 2);
            key.extend(dashes.iter().map(|dash| dash.0.to_bits()));
        }
        key
    }

    pub(super) fn get(key: &[u32]) -> Option<Rc<Buffers>> {
        CACHE.with(|cache| cache.borrow_mut().get(key))
    }

    pub(super) fn insert(key: Vec<u32>, buffers: Buffers) -> Rc<Buffers> {
        let bytes = key.len() * size_of::<u32>()
            + buffers.vertices.len() * size_of::<lyon::math::Point>()
            + buffers.indices.len() * size_of::<u16>();
        let buffers = Rc::new(buffers);
        CACHE.with(|cache| {
            cache
                .borrow_mut()
                .insert(Rc::from(key), buffers.clone(), bytes)
        });
        buffers
    }
}

#[cfg(test)]
mod tests {
    use super::{PathBuilder, path_cache};
    use crate::{Path, Pixels, point, px};

    fn sparkline(x: f32, y: f32, dashed: bool) -> Path<Pixels> {
        let mut builder = PathBuilder::stroke(px(1.5));
        if dashed {
            builder = builder.dash_array(&[px(3.), px(2.)]);
        }
        builder.move_to(point(px(x), px(y)));
        builder.line_to(point(px(x + 10.), px(y + 4.)));
        builder.curve_to(point(px(x + 30.), px(y - 2.)), point(px(x + 20.), px(y + 9.)));
        builder.build().unwrap()
    }

    fn vertices(path: &Path<Pixels>, dx: f32, dy: f32) -> Vec<(f32, f32)> {
        path.vertices
            .iter()
            .map(|vertex| (vertex.xy_position.x.0 - dx, vertex.xy_position.y.0 - dy))
            .collect()
    }

    #[test]
    fn a_shape_built_again_elsewhere_is_the_same_shape_moved() {
        for dashed in [false, true] {
            let first = sparkline(10., 20., dashed);
            let moved = sparkline(310., 420., dashed);
            assert!(!first.vertices.is_empty());
            let (first, moved) = (vertices(&first, 0., 0.), vertices(&moved, 300., 400.));
            assert_eq!(first.len(), moved.len());
            for (a, b) in first.iter().zip(&moved) {
                assert!((a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3, "{a:?} != {b:?}");
            }
        }
    }

    #[test]
    fn a_cached_shape_equals_one_tessellated_afresh() {
        let cached = sparkline(5., 5., false);
        let again = sparkline(5., 5., false);
        // A thread of its own starts with an empty cache, so this one misses.
        let fresh = std::thread::spawn(|| vertices(&sparkline(5., 5., false), 0., 0.))
            .join()
            .unwrap();
        assert_eq!(vertices(&cached, 0., 0.), fresh);
        assert_eq!(vertices(&again, 0., 0.), fresh);
    }

    #[test]
    fn fill_and_stroke_of_one_outline_are_kept_apart() {
        let mut fill = PathBuilder::fill();
        fill.move_to(point(px(0.), px(0.)));
        fill.line_to(point(px(10.), px(0.)));
        fill.line_to(point(px(10.), px(10.)));
        fill.close();
        let fill = fill.build().unwrap();
        let mut stroke = PathBuilder::stroke(px(1.));
        stroke.move_to(point(px(0.), px(0.)));
        stroke.line_to(point(px(10.), px(0.)));
        stroke.line_to(point(px(10.), px(10.)));
        stroke.close();
        let stroke = stroke.build().unwrap();
        assert_ne!(fill.vertices.len(), stroke.vertices.len());
        let _ = (path_cache::KEPT, path_cache::KEPT_BYTES);
    }
}
