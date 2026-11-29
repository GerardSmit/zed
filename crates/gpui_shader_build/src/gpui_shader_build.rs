//! Translates GPUI's WGSL shaders into Metal Shading Language and HLSL while a native renderer
//! builds, so the native renderers draw from the same WGSL that `gpui_wgpu` runs.
//!
//! [`metal_slots`] and [`direct3d_registers`] are the only definition of where the native
//! renderers bind each WGSL resource: the translators bind to them, and
//! [`Translation::rust_constants`] hands them to the renderer through a generated file. Passes
//! ([`translate_passes`]) are translated into a source of their own, bound at [`metal_pass_slots`]
//! and [`direct3d_pass_registers`].

use std::{fmt, path::PathBuf};

use naga::{
    AddressSpace, Module, ResourceBinding, ShaderStage, TypeInner,
    back::{hlsl, msl},
    compact::KeepUnused,
    proc::{BoundsCheckPolicies, BoundsCheckPolicy, Layouter},
    valid::{Capabilities, ModuleInfo, ValidationFlags, Validator},
};

/// `gpui_wgpu`'s storage-buffer shader variant: the same files, concatenated in the same order.
pub const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("../../gpui_wgpu/src/shaders.wgsl"),
    include_str!("../../gpui_wgpu/src/shaders_storage.wgsl"),
);

/// The files behind [`STORAGE_BUFFER_SHADERS`], for `cargo:rerun-if-changed`.
pub fn wgsl_source_paths() -> [PathBuf; 2] {
    let source_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../gpui_wgpu/src");
    [
        source_dir.join("shaders.wgsl"),
        source_dir.join("shaders_storage.wgsl"),
    ]
}

/// WGSL's `@group(0) @binding(0) var<uniform> globals: GlobalParams`.
const GLOBALS: ResourceBinding = ResourceBinding {
    group: 0,
    binding: 0,
};

/// WGSL's `@group(1) @binding(0)`, which holds every primitive's instance array.
const INSTANCES: ResourceBinding = ResourceBinding {
    group: 1,
    binding: 0,
};

/// Metal buffer indices, the same in the vertex and the fragment stage.
pub mod metal_slots {
    pub const GLOBALS: u8 = 0;
    pub const INSTANCES: u8 = 1;
    /// naga reads the byte length of every runtime-sized array an entry point uses from this
    /// buffer, whatever the bounds-check policy.
    pub const BUFFER_SIZES: u8 = 2;
}

/// Direct3D 11 registers, clear of the hand-written shaders' `b0`, `b1` and `t0`.
pub mod direct3d_registers {
    /// `t1`, where the renderer binds every primitive's instance buffer.
    pub const INSTANCES: u32 = 1;
    /// `b2`.
    pub const GLOBALS: u32 = 2;
    /// `b3`, naga's `NagaConstants`. Direct3D starts `SV_InstanceID` at zero for every draw, so
    /// WGSL's `instance_index` adds the `first_instance` it finds here.
    pub const SPECIAL_CONSTANTS: u32 = 3;
}

/// WGSL's `@group(1) @binding(0..=2)` of a pass: its uniform block, the texture it reads and the
/// sampler it reads it with.
const PASS_PARAMS: ResourceBinding = ResourceBinding {
    group: 1,
    binding: 0,
};
const PASS_TEXTURE: ResourceBinding = ResourceBinding {
    group: 1,
    binding: 1,
};
const PASS_SAMPLER: ResourceBinding = ResourceBinding {
    group: 1,
    binding: 2,
};

/// Metal slots of a pass's resources, the same in the vertex and the fragment stage.
pub mod metal_pass_slots {
    pub const GLOBALS: u8 = 0;
    pub const PARAMS: u8 = 1;
    pub const TEXTURE: u8 = 0;
    pub const SAMPLER: u8 = 0;
}

/// Direct3D 11 registers of a pass's resources, clear of the hand-written shaders' `b0`, `b1`,
/// `t0` and `s0` and of the primitives' `t1`. The globals and naga's special constants are the
/// primitives' registers, so the renderer binds the same buffers for both.
pub mod direct3d_pass_registers {
    /// `b2`.
    pub const GLOBALS: u32 = super::direct3d_registers::GLOBALS;
    /// `b3`.
    pub const SPECIAL_CONSTANTS: u32 = super::direct3d_registers::SPECIAL_CONSTANTS;
    /// `b4`.
    pub const PARAMS: u32 = 4;
    /// `t2`.
    pub const TEXTURE: u32 = 2;
    /// `s1`.
    pub const SAMPLER: u32 = 1;
}

/// A primitive drawn as instanced quads, whose vertex and fragment entry points both read the
/// primitive's instances from `@group(1) @binding(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    /// The prefix of the primitive's generated Rust constants.
    pub name: &'static str,
    pub vertex_entry_point: &'static str,
    pub fragment_entry_point: &'static str,
}

pub const SHAPES: Primitive = Primitive {
    name: "SHAPES",
    vertex_entry_point: "vs_shape",
    fragment_entry_point: "fs_shape",
};

/// A pass drawn without instances: its entry points read one uniform block, one texture and one
/// sampler from `@group(1)` bindings 0, 1 and 2, as the backdrop blur's passes do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    /// The prefix of the pass's generated Rust constants.
    pub name: &'static str,
    pub vertex_entry_point: &'static str,
    pub fragment_entry_point: &'static str,
}

/// The backdrop blur's box downsample of the copied frame, drawn as one full-target triangle.
pub const BACKDROP_DOWNSAMPLE: Pass = Pass {
    name: "BACKDROP_DOWNSAMPLE",
    vertex_entry_point: "vs_backdrop_pass",
    fragment_entry_point: "fs_backdrop_downsample",
};

/// One direction of the backdrop blur's separable Gaussian, drawn as one full-target triangle.
pub const BACKDROP_BLUR: Pass = Pass {
    name: "BACKDROP_BLUR",
    vertex_entry_point: "vs_backdrop_pass",
    fragment_entry_point: "fs_backdrop_blur",
};

/// The blurred backdrop drawn through the element's corners, as a four-vertex strip.
pub const BACKDROP_COMPOSITE: Pass = Pass {
    name: "BACKDROP_COMPOSITE",
    vertex_entry_point: "vs_backdrop_composite",
    fragment_entry_point: "fs_backdrop_composite",
};

/// Every pass the backdrop blur draws.
pub const BACKDROP_PASSES: [Pass; 3] = [BACKDROP_DOWNSAMPLE, BACKDROP_BLUR, BACKDROP_COMPOSITE];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Metal Shading Language 2.2, the newest version macOS 10.15 runs.
    Metal,
    /// HLSL for shader model 5.0, which every Direct3D 11 device of feature level 11_0 runs.
    Direct3D11,
}

/// One translated source holding the entry points of a set of primitives.
#[derive(Debug)]
pub struct Translation {
    pub target: Target,
    pub source: String,
    pub primitives: Vec<TranslatedPrimitive>,
    /// The size of WGSL's `GlobalParams`, which the renderer binds at the globals slot.
    pub globals_size: u32,
}

#[derive(Debug)]
pub struct TranslatedPrimitive {
    pub primitive: Primitive,
    /// The vertex entry point as the translated source names it.
    pub vertex_entry_point: String,
    /// The fragment entry point as the translated source names it.
    pub fragment_entry_point: String,
    /// The byte stride of the primitive's WGSL instance array.
    pub instance_stride: u32,
}

#[derive(Debug)]
pub struct TranslationError(String);

impl fmt::Display for TranslationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for TranslationError {}

/// Translates the entry points of `primitives` in [`STORAGE_BUFFER_SHADERS`] into one source for
/// `target`.
pub fn translate(
    target: Target,
    primitives: &[Primitive],
) -> Result<Translation, TranslationError> {
    let entry_points: Vec<(&str, &str)> = primitives
        .iter()
        .map(|primitive| (primitive.vertex_entry_point, primitive.fragment_entry_point))
        .collect();
    let (module, info) = requested_module(&entry_points)?;

    let (source, entry_point_names) = match target {
        Target::Metal => write_msl(&module, &info, &primitive_msl_resources())?,
        Target::Direct3D11 => write_hlsl(&module, &info, &primitive_hlsl_bindings())?,
    };

    let mut layouter = Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|error| TranslationError(format!("cannot lay out the WGSL types: {error}")))?;
    let globals_size = uniform_size(&module, &layouter, GLOBALS, "the globals")?;

    let entry_point_name = |name: &str| entry_point_name(&module, &entry_point_names, name);
    let primitives = primitives
        .iter()
        .map(|primitive| {
            let (vertex_index, vertex_entry_point) =
                entry_point_name(primitive.vertex_entry_point)?;
            let (_, fragment_entry_point) = entry_point_name(primitive.fragment_entry_point)?;
            Ok(TranslatedPrimitive {
                primitive: *primitive,
                vertex_entry_point,
                fragment_entry_point,
                instance_stride: instance_stride(&module, &info, vertex_index)?,
            })
        })
        .collect::<Result<Vec<_>, TranslationError>>()?;

    Ok(Translation {
        target,
        source,
        primitives,
        globals_size,
    })
}

/// One translated source holding the entry points of a set of passes.
#[derive(Debug)]
pub struct PassTranslation {
    pub target: Target,
    pub source: String,
    pub passes: Vec<TranslatedPass>,
    /// The size of WGSL's `GlobalParams`, which the renderer binds at the globals slot.
    pub globals_size: u32,
    /// The size of the uniform block the passes read at `@group(1) @binding(0)`.
    pub params_size: u32,
}

#[derive(Debug)]
pub struct TranslatedPass {
    pub pass: Pass,
    /// The vertex entry point as the translated source names it.
    pub vertex_entry_point: String,
    /// The fragment entry point as the translated source names it.
    pub fragment_entry_point: String,
}

/// Translates the entry points of `passes` in [`STORAGE_BUFFER_SHADERS`] into one source for
/// `target`, apart from the primitives: a pass's uniform block is at `@group(1) @binding(0)`, the
/// primitives' instance arrays' binding, and each source binds it to its own slot.
pub fn translate_passes(
    target: Target,
    passes: &[Pass],
) -> Result<PassTranslation, TranslationError> {
    let entry_points: Vec<(&str, &str)> = passes
        .iter()
        .map(|pass| (pass.vertex_entry_point, pass.fragment_entry_point))
        .collect();
    let (module, info) = requested_module(&entry_points)?;

    let (source, entry_point_names) = match target {
        Target::Metal => write_msl(&module, &info, &pass_msl_resources())?,
        Target::Direct3D11 => write_hlsl(&module, &info, &pass_hlsl_bindings())?,
    };

    let mut layouter = Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|error| TranslationError(format!("cannot lay out the WGSL types: {error}")))?;
    let globals_size = uniform_size(&module, &layouter, GLOBALS, "the globals")?;
    let params_size = uniform_size(&module, &layouter, PASS_PARAMS, "a uniform block")?;

    let passes = passes
        .iter()
        .map(|pass| {
            let (_, vertex_entry_point) =
                entry_point_name(&module, &entry_point_names, pass.vertex_entry_point)?;
            let (_, fragment_entry_point) =
                entry_point_name(&module, &entry_point_names, pass.fragment_entry_point)?;
            Ok(TranslatedPass {
                pass: *pass,
                vertex_entry_point,
                fragment_entry_point,
            })
        })
        .collect::<Result<Vec<_>, TranslationError>>()?;

    Ok(PassTranslation {
        target,
        source,
        passes,
        globals_size,
        params_size,
    })
}

impl PassTranslation {
    /// Rust constants for the renderer to `include!`, beside [`Translation::rust_constants`]:
    /// every name starts with `PASS_` or a pass's name, so both files can share a module.
    pub fn rust_constants(&self) -> String {
        let mut constants = String::new();
        match self.target {
            Target::Metal => {
                for (name, value) in [
                    ("PASS_GLOBALS_BUFFER_INDEX", metal_pass_slots::GLOBALS),
                    ("PASS_PARAMS_BUFFER_INDEX", metal_pass_slots::PARAMS),
                    ("PASS_TEXTURE_INDEX", metal_pass_slots::TEXTURE),
                    ("PASS_SAMPLER_INDEX", metal_pass_slots::SAMPLER),
                ] {
                    push_constant(&mut constants, name, "u64", value);
                }
            }
            Target::Direct3D11 => {
                for (name, value) in [
                    ("PASS_GLOBALS_REGISTER", direct3d_pass_registers::GLOBALS),
                    (
                        "PASS_SPECIAL_CONSTANTS_REGISTER",
                        direct3d_pass_registers::SPECIAL_CONSTANTS,
                    ),
                    ("PASS_PARAMS_REGISTER", direct3d_pass_registers::PARAMS),
                    ("PASS_TEXTURE_REGISTER", direct3d_pass_registers::TEXTURE),
                    ("PASS_SAMPLER_REGISTER", direct3d_pass_registers::SAMPLER),
                ] {
                    push_constant(&mut constants, name, "u32", value);
                }
            }
        }
        push_constant(
            &mut constants,
            "PASS_GLOBALS_SIZE",
            "usize",
            self.globals_size,
        );
        push_constant(
            &mut constants,
            "PASS_PARAMS_SIZE",
            "usize",
            self.params_size,
        );
        for translated in &self.passes {
            let name = translated.pass.name;
            push_constant(
                &mut constants,
                &format!("{name}_VERTEX_ENTRY_POINT"),
                "&str",
                format!("{:?}", translated.vertex_entry_point),
            );
            push_constant(
                &mut constants,
                &format!("{name}_FRAGMENT_ENTRY_POINT"),
                "&str",
                format!("{:?}", translated.fragment_entry_point),
            );
        }
        constants
    }
}

/// [`STORAGE_BUFFER_SHADERS`] with only the (vertex, fragment) `entry_points` and what they reach.
fn requested_module(
    entry_points: &[(&str, &str)],
) -> Result<(Module, ModuleInfo), TranslationError> {
    let mut module = naga::front::wgsl::parse_str(STORAGE_BUFFER_SHADERS)
        .map_err(|error| TranslationError(error.emit_to_string(STORAGE_BUFFER_SHADERS)))?;
    validate(&module)?;

    let requested: Vec<(&str, ShaderStage)> = entry_points
        .iter()
        .flat_map(|(vertex, fragment)| {
            [
                (*vertex, ShaderStage::Vertex),
                (*fragment, ShaderStage::Fragment),
            ]
        })
        .collect();
    for (name, stage) in &requested {
        let found = module
            .entry_points
            .iter()
            .any(|entry_point| entry_point.name == *name && entry_point.stage == *stage);
        if !found {
            return Err(TranslationError(format!(
                "the WGSL has no {stage:?} entry point named `{name}`"
            )));
        }
    }
    module
        .entry_points
        .retain(|entry_point| requested.iter().any(|(name, _)| entry_point.name == *name));
    // The primitives' instance arrays and the passes' uniform blocks share
    // `@group(1) @binding(0)`, so everything the requested entry points do not reach has to
    // leave the module before it is written.
    naga::compact::compact(&mut module, KeepUnused::No);
    let info = validate(&module)?;
    Ok((module, info))
}

/// The size of the uniform at `binding`, which the requested entry points must read.
fn uniform_size(
    module: &Module,
    layouter: &Layouter,
    binding: ResourceBinding,
    what: &str,
) -> Result<u32, TranslationError> {
    let (_, global) = module
        .global_variables
        .iter()
        .find(|(_, global)| {
            global.binding == Some(binding) && global.space == AddressSpace::Uniform
        })
        .ok_or_else(|| {
            TranslationError(format!(
                "the requested entry points do not read {what} at @group({}) @binding({})",
                binding.group, binding.binding
            ))
        })?;
    Ok(layouter[global.ty].size)
}

/// The index of `name` among the module's entry points, and its name in the translated source.
fn entry_point_name(
    module: &Module,
    translated_names: &[String],
    name: &str,
) -> Result<(usize, String), TranslationError> {
    module
        .entry_points
        .iter()
        .position(|entry_point| entry_point.name == name)
        .and_then(|index| Some((index, translated_names.get(index)?.clone())))
        .ok_or_else(|| TranslationError(format!("`{name}` was not translated")))
}

impl Translation {
    /// Rust constants for the renderer to `include!`: the binding slots, the entry point names
    /// and the sizes the renderer's own types must match.
    pub fn rust_constants(&self) -> String {
        let mut constants = String::new();
        match self.target {
            Target::Metal => {
                push_constant(
                    &mut constants,
                    "GLOBALS_BUFFER_INDEX",
                    "u64",
                    metal_slots::GLOBALS,
                );
                push_constant(
                    &mut constants,
                    "INSTANCES_BUFFER_INDEX",
                    "u64",
                    metal_slots::INSTANCES,
                );
                push_constant(
                    &mut constants,
                    "BUFFER_SIZES_BUFFER_INDEX",
                    "u64",
                    metal_slots::BUFFER_SIZES,
                );
            }
            Target::Direct3D11 => {
                push_constant(
                    &mut constants,
                    "INSTANCES_REGISTER",
                    "u32",
                    direct3d_registers::INSTANCES,
                );
                push_constant(
                    &mut constants,
                    "GLOBALS_REGISTER",
                    "u32",
                    direct3d_registers::GLOBALS,
                );
                push_constant(
                    &mut constants,
                    "SPECIAL_CONSTANTS_REGISTER",
                    "u32",
                    direct3d_registers::SPECIAL_CONSTANTS,
                );
            }
        }
        push_constant(&mut constants, "GLOBALS_SIZE", "usize", self.globals_size);
        for translated in &self.primitives {
            let name = translated.primitive.name;
            push_constant(
                &mut constants,
                &format!("{name}_VERTEX_ENTRY_POINT"),
                "&str",
                format!("{:?}", translated.vertex_entry_point),
            );
            push_constant(
                &mut constants,
                &format!("{name}_FRAGMENT_ENTRY_POINT"),
                "&str",
                format!("{:?}", translated.fragment_entry_point),
            );
            push_constant(
                &mut constants,
                &format!("{name}_INSTANCE_STRIDE"),
                "usize",
                translated.instance_stride,
            );
        }
        constants
    }
}

fn push_constant(constants: &mut String, name: &str, ty: &str, value: impl fmt::Display) {
    constants.push_str(&format!("pub const {name}: {ty} = {value};\n"));
}

fn validate(module: &Module) -> Result<ModuleInfo, TranslationError> {
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .map_err(|error| TranslationError(error.emit_to_string(STORAGE_BUFFER_SHADERS)))
}

fn unchecked_bounds() -> BoundsCheckPolicies {
    BoundsCheckPolicies {
        index: BoundsCheckPolicy::Unchecked,
        buffer: BoundsCheckPolicy::Unchecked,
        image_load: BoundsCheckPolicy::Unchecked,
        binding_array: BoundsCheckPolicy::Unchecked,
    }
}

fn metal_buffer(slot: u8) -> msl::BindTarget {
    msl::BindTarget {
        buffer: Some(slot),
        ..msl::BindTarget::default()
    }
}

fn primitive_msl_resources() -> msl::EntryPointResources {
    msl::EntryPointResources {
        resources: msl::BindingMap::from([
            (GLOBALS, metal_buffer(metal_slots::GLOBALS)),
            (INSTANCES, metal_buffer(metal_slots::INSTANCES)),
        ]),
        immediates_buffer: None,
        sizes_buffer: Some(metal_slots::BUFFER_SIZES),
    }
}

fn pass_msl_resources() -> msl::EntryPointResources {
    msl::EntryPointResources {
        resources: msl::BindingMap::from([
            (GLOBALS, metal_buffer(metal_pass_slots::GLOBALS)),
            (PASS_PARAMS, metal_buffer(metal_pass_slots::PARAMS)),
            (
                PASS_TEXTURE,
                msl::BindTarget {
                    texture: Some(metal_pass_slots::TEXTURE),
                    ..msl::BindTarget::default()
                },
            ),
            (
                PASS_SAMPLER,
                msl::BindTarget {
                    sampler: Some(msl::BindSamplerTarget::Resource(metal_pass_slots::SAMPLER)),
                    ..msl::BindTarget::default()
                },
            ),
        ]),
        immediates_buffer: None,
        sizes_buffer: None,
    }
}

fn hlsl_register(register: u32) -> hlsl::BindTarget {
    hlsl::BindTarget {
        register,
        ..hlsl::BindTarget::default()
    }
}

fn primitive_hlsl_bindings() -> hlsl::BindingMap {
    hlsl::BindingMap::from([
        (GLOBALS, hlsl_register(direct3d_registers::GLOBALS)),
        (INSTANCES, hlsl_register(direct3d_registers::INSTANCES)),
    ])
}

fn pass_hlsl_bindings() -> hlsl::BindingMap {
    hlsl::BindingMap::from([
        (GLOBALS, hlsl_register(direct3d_pass_registers::GLOBALS)),
        (PASS_PARAMS, hlsl_register(direct3d_pass_registers::PARAMS)),
        (
            PASS_TEXTURE,
            hlsl_register(direct3d_pass_registers::TEXTURE),
        ),
        (
            PASS_SAMPLER,
            hlsl_register(direct3d_pass_registers::SAMPLER),
        ),
    ])
}

fn write_msl(
    module: &Module,
    info: &ModuleInfo,
    resources: &msl::EntryPointResources,
) -> Result<(String, Vec<String>), TranslationError> {
    let options = msl::Options {
        lang_version: (2, 2),
        per_entry_point_map: module
            .entry_points
            .iter()
            .map(|entry_point| (entry_point.name.clone(), resources.clone()))
            .collect(),
        inline_samplers: Vec::new(),
        spirv_cross_compatibility: false,
        fake_missing_bindings: false,
        bounds_check_policies: unchecked_bounds(),
        zero_initialize_workgroup_memory: false,
        force_loop_bounding: false,
    };
    let (source, translation_info) =
        msl::write_string(module, info, &options, &msl::PipelineOptions::default())
            .map_err(|error| TranslationError(format!("cannot write MSL: {error}")))?;
    let entry_point_names = translation_info
        .entry_point_names
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| TranslationError(format!("cannot write an MSL entry point: {error}")))?;
    Ok((source, entry_point_names))
}

fn write_hlsl(
    module: &Module,
    info: &ModuleInfo,
    binding_map: &hlsl::BindingMap,
) -> Result<(String, Vec<String>), TranslationError> {
    let options = hlsl::Options {
        shader_model: hlsl::ShaderModel::V5_0,
        binding_map: binding_map.clone(),
        // Read by naga's sampler heap, which `declare_samplers_for_shader_model_5_0` replaces.
        sampler_buffer_binding_map: hlsl::SamplerIndexBufferBindingMap::from([(
            hlsl::SamplerIndexBufferKey { group: 1 },
            hlsl::BindTarget {
                space: u8::MAX,
                ..hlsl::BindTarget::default()
            },
        )]),
        fake_missing_bindings: false,
        special_constants_binding: Some(hlsl_register(direct3d_registers::SPECIAL_CONSTANTS)),
        zero_initialize_workgroup_memory: false,
        restrict_indexing: false,
        force_loop_bounding: false,
        ray_query_initialization_tracking: false,
        ..hlsl::Options::default()
    };
    let mut source = String::new();
    let reflection = hlsl::Writer::new(&mut source, &options, &hlsl::PipelineOptions::default())
        .write(module, info, None)
        .map_err(|error| TranslationError(format!("cannot write HLSL: {error}")))?;
    let entry_point_names = reflection
        .entry_point_names
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| TranslationError(format!("cannot write an HLSL entry point: {error}")))?;
    let source = declare_special_constants_for_shader_model_5_0(source)?;
    Ok((
        declare_samplers_for_shader_model_5_0(source)?,
        entry_point_names,
    ))
}

/// naga writes samplers the shader model 6 way: one heap of 2048 samplers and a buffer of
/// indices into it per bind group, each sampler a `static const` read from the heap. Direct3D 11
/// binds at most 16 samplers, each to its own register, so every sampler becomes a plain
/// `SamplerState` at the register its binding maps to.
fn declare_samplers_for_shader_model_5_0(source: String) -> Result<String, TranslationError> {
    const HEAP: &str = "nagaSamplerHeap[";
    let mut out = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("SamplerState nagaSamplerHeap[2048]")
            || trimmed.starts_with("SamplerComparisonState nagaComparisonSamplerHeap[2048]")
            || (trimmed.starts_with("StructuredBuffer<uint> nagaGroup")
                && trimmed.contains("SamplerIndexArray"))
        {
            continue;
        }
        if let Some(declaration) = trimmed.strip_prefix("static const SamplerState ") {
            // `s_backdrop = nagaSamplerHeap[nagaGroup1SamplerIndexArray[1]];`
            let parsed = declaration.split_once(" = ").and_then(|(name, value)| {
                let index = value.strip_prefix(HEAP)?.rsplit_once('[')?.1;
                let register: u32 = index.trim_end().trim_end_matches("]];").parse().ok()?;
                Some((name, register))
            });
            let Some((name, register)) = parsed else {
                return Err(TranslationError(format!(
                    "cannot read the HLSL sampler declaration `{}`",
                    line.trim_end()
                )));
            };
            out.push_str(&format!("SamplerState {name} : register(s{register});\n"));
            continue;
        }
        if trimmed.starts_with("static const SamplerComparisonState ") {
            return Err(TranslationError(
                "comparison samplers are not translated for shader model 5.0".to_string(),
            ));
        }
        out.push_str(line);
    }
    if out.contains(HEAP) {
        return Err(TranslationError(
            "the HLSL still reads naga's sampler heap".to_string(),
        ));
    }
    Ok(out)
}

/// naga declares its special constants as a `ConstantBuffer<T>`, which needs shader model 5.1,
/// even when it writes shader model 5.0.
fn declare_special_constants_for_shader_model_5_0(
    source: String,
) -> Result<String, TranslationError> {
    let register = direct3d_registers::SPECIAL_CONSTANTS;
    let declaration =
        format!("ConstantBuffer<NagaConstants> _NagaConstants: register(b{register});");
    if !source.contains(&declaration) {
        return Err(TranslationError(format!(
            "the HLSL does not declare `{declaration}`"
        )));
    }
    Ok(source.replacen(
        &declaration,
        &format!(
            "cbuffer NagaConstantsBuffer : register(b{register}) {{ NagaConstants _NagaConstants; }}"
        ),
        1,
    ))
}

fn instance_stride(
    module: &Module,
    info: &ModuleInfo,
    entry_point_index: usize,
) -> Result<u32, TranslationError> {
    let entry_point = info.get_entry_point(entry_point_index);
    let mut strides = module
        .global_variables
        .iter()
        .filter(|(handle, global)| {
            global.binding == Some(INSTANCES) && !entry_point[*handle].is_empty()
        })
        .map(|(_, global)| match module.types[global.ty].inner {
            TypeInner::Array { stride, .. } => Some(stride),
            _ => None,
        });
    match (strides.next(), strides.next()) {
        (Some(Some(stride)), None) => Ok(stride),
        _ => Err(TranslationError(format!(
            "`{}` must read exactly one instance array",
            module.entry_points[entry_point_index].name
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_translate_to_msl() {
        let translation = translate(Target::Metal, &[SHAPES]).unwrap();
        let shapes = &translation.primitives[0];
        assert_eq!(shapes.vertex_entry_point, "vs_shape");
        assert_eq!(shapes.fragment_entry_point, "fs_shape");
        assert!(translation.source.contains("vertex vs_shape"));
        assert!(translation.source.contains("fragment fs_shape"));
        assert_eq!(shapes.instance_stride, 192);
        assert_eq!(translation.globals_size, 16);

        for entry_point in ["vs_shape", "fs_shape"] {
            let signature = entry_point_signature(&translation.source, entry_point);
            assert!(
                signature.contains(&format!("[[buffer({})]]", metal_slots::GLOBALS)),
                "{signature}"
            );
            assert!(
                signature.contains(&format!("[[buffer({})]]", metal_slots::INSTANCES)),
                "{signature}"
            );
            assert!(
                signature.contains(&format!("[[buffer({})]]", metal_slots::BUFFER_SIZES)),
                "{signature}"
            );
        }
        assert!(!translation.source.contains("b_quads"));
    }

    #[test]
    fn shapes_translate_to_hlsl() {
        let translation = translate(Target::Direct3D11, &[SHAPES]).unwrap();
        let shapes = &translation.primitives[0];
        assert_eq!(shapes.vertex_entry_point, "vs_shape");
        assert_eq!(shapes.fragment_entry_point, "fs_shape");
        assert_eq!(shapes.instance_stride, 192);
        assert_eq!(translation.globals_size, 16);

        let source = &translation.source;
        assert!(source.contains(" vs_shape("), "{source}");
        assert!(source.contains(" fs_shape("), "{source}");
        assert!(source.contains(&format!(
            "ByteAddressBuffer b_shapes : register(t{});",
            direct3d_registers::INSTANCES
        )));
        assert!(source.contains(&format!(
            "cbuffer globals : register(b{})",
            direct3d_registers::GLOBALS
        )));
        assert!(source.contains(&format!(
            "cbuffer NagaConstantsBuffer : register(b{}) {{ NagaConstants _NagaConstants; }}",
            direct3d_registers::SPECIAL_CONSTANTS
        )));
        assert!(source.contains("_NagaConstants.first_instance + "));
        assert!(!source.contains("ConstantBuffer<"), "{source}");
        assert!(!source.contains("b_quads"));
    }

    #[test]
    fn rust_constants_carry_the_binding_slots() {
        let metal = translate(Target::Metal, &[SHAPES])
            .unwrap()
            .rust_constants();
        assert!(metal.contains("pub const GLOBALS_BUFFER_INDEX: u64 = 0;\n"));
        assert!(metal.contains("pub const INSTANCES_BUFFER_INDEX: u64 = 1;\n"));
        assert!(metal.contains("pub const BUFFER_SIZES_BUFFER_INDEX: u64 = 2;\n"));
        assert!(metal.contains("pub const GLOBALS_SIZE: usize = 16;\n"));
        assert!(metal.contains("pub const SHAPES_VERTEX_ENTRY_POINT: &str = \"vs_shape\";\n"));
        assert!(metal.contains("pub const SHAPES_FRAGMENT_ENTRY_POINT: &str = \"fs_shape\";\n"));
        assert!(metal.contains("pub const SHAPES_INSTANCE_STRIDE: usize = 192;\n"));

        let direct3d = translate(Target::Direct3D11, &[SHAPES])
            .unwrap()
            .rust_constants();
        assert!(direct3d.contains("pub const INSTANCES_REGISTER: u32 = 1;\n"));
        assert!(direct3d.contains("pub const GLOBALS_REGISTER: u32 = 2;\n"));
        assert!(direct3d.contains("pub const SPECIAL_CONSTANTS_REGISTER: u32 = 3;\n"));
        assert!(direct3d.contains("pub const SHAPES_VERTEX_ENTRY_POINT: &str = \"vs_shape\";\n"));
    }

    #[test]
    fn backdrop_passes_translate_to_msl() {
        let translation = translate_passes(Target::Metal, &BACKDROP_PASSES).unwrap();
        assert_eq!(translation.passes.len(), 3);
        assert_eq!(translation.globals_size, 16);
        // Bounds, mask, fade, radii, region (4 × 16), direction, sigma, downscale, blur size,
        // opacity and padding (2 × 16).
        assert_eq!(translation.params_size, 112);
        let source = &translation.source;
        for entry_point in [
            "fs_backdrop_downsample",
            "fs_backdrop_blur",
            "fs_backdrop_composite",
        ] {
            let signature = entry_point_signature(source, entry_point);
            assert!(
                signature.contains(&format!("[[buffer({})]]", metal_pass_slots::PARAMS)),
                "{signature}"
            );
            assert!(
                signature.contains(&format!("[[texture({})]]", metal_pass_slots::TEXTURE)),
                "{signature}"
            );
            assert!(
                signature.contains(&format!("[[sampler({})]]", metal_pass_slots::SAMPLER)),
                "{signature}"
            );
        }
        assert!(!source.contains("b_shapes"), "no primitive reaches a pass");
    }

    #[test]
    fn backdrop_passes_translate_to_hlsl() {
        let translation = translate_passes(Target::Direct3D11, &BACKDROP_PASSES).unwrap();
        let source = &translation.source;
        assert!(
            source.contains(&format!(
                "cbuffer backdrop : register(b{})",
                direct3d_pass_registers::PARAMS
            )),
            "{source}"
        );
        assert!(
            source.contains(&format!(
                "Texture2D<float4> t_backdrop : register(t{});",
                direct3d_pass_registers::TEXTURE
            )),
            "{source}"
        );
        assert!(
            source.contains(&format!(
                "SamplerState s_backdrop : register(s{});",
                direct3d_pass_registers::SAMPLER
            )),
            "{source}"
        );
        assert!(source.contains(&format!(
            "cbuffer globals : register(b{})",
            direct3d_pass_registers::GLOBALS
        )));
        assert!(!source.contains("ConstantBuffer<"), "{source}");
        assert!(!source.contains("ByteAddressBuffer"), "{source}");

        let constants = translation.rust_constants();
        assert!(constants.contains("pub const PASS_PARAMS_REGISTER: u32 = 4;\n"));
        assert!(constants.contains("pub const PASS_TEXTURE_REGISTER: u32 = 2;\n"));
        assert!(constants.contains("pub const PASS_SAMPLER_REGISTER: u32 = 1;\n"));
        assert!(constants.contains("pub const PASS_PARAMS_SIZE: usize = 112;\n"));
        assert!(constants.contains(
            "pub const BACKDROP_BLUR_FRAGMENT_ENTRY_POINT: &str = \"fs_backdrop_blur\";\n"
        ));
    }

    #[test]
    fn missing_entry_points_are_reported() {
        let missing = Primitive {
            name: "MISSING",
            vertex_entry_point: "vs_missing",
            fragment_entry_point: "fs_shape",
        };
        let error = translate(Target::Metal, &[missing]).unwrap_err();
        assert!(error.to_string().contains("vs_missing"), "{error}");

        let swapped = Primitive {
            name: "SWAPPED",
            vertex_entry_point: "fs_shape",
            fragment_entry_point: "vs_shape",
        };
        assert!(translate(Target::Metal, &[swapped]).is_err());
    }

    fn entry_point_signature<'a>(source: &'a str, entry_point: &str) -> &'a str {
        let start = source
            .find(&format!(" {entry_point}("))
            .unwrap_or_else(|| panic!("no `{entry_point}` in\n{source}"));
        let end = start
            + source[start..]
                .find(") {")
                .unwrap_or_else(|| panic!("`{entry_point}` has no body"));
        &source[start..end]
    }
}
