#![allow(clippy::disallowed_methods, reason = "build scripts are exempt")]

fn main() {
    // The target rather than `cfg!(target_os)`, which is this script's host: a build for Windows
    // from another host needs the translated shaders too.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    #[cfg_attr(
        not(all(target_os = "windows", not(debug_assertions))),
        allow(unused_variables)
    )]
    let wgsl_shaders = wgsl_translation::translate_wgsl_shaders();
    #[cfg_attr(
        not(all(target_os = "windows", not(debug_assertions))),
        allow(unused_variables)
    )]
    let wgsl_passes = wgsl_translation::translate_backdrop_passes();

    #[cfg(target_os = "windows")]
    {
        // Compile HLSL shaders
        #[cfg(not(debug_assertions))]
        compile_shaders(&wgsl_shaders, &wgsl_passes);
    }
}

mod wgsl_translation {
    use std::{env, fs, path::PathBuf, process};

    use gpui_shader_build::{SHAPES, Target, Translation, translate};

    // Read only by `compile_shaders`, which exists in Windows release builds.
    #[cfg_attr(
        not(all(target_os = "windows", not(debug_assertions))),
        allow(dead_code)
    )]
    pub struct WgslShaders {
        pub source_path: PathBuf,
        pub translation: Translation,
    }

    /// Writes the HLSL translation of the primitives drawn from `gpui_wgpu`'s WGSL, and the Rust
    /// constants the renderer binds them with, to `OUT_DIR`.
    pub fn translate_wgsl_shaders() -> WgslShaders {
        for path in gpui_shader_build::wgsl_source_paths() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        let translation = match translate(Target::Direct3D11, &[SHAPES]) {
            Ok(translation) => translation,
            Err(error) => {
                println!("cargo::error=WGSL shader translation failed:\n{error}");
                process::exit(1);
            }
        };
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let source_path = out_dir.join("wgsl_shaders.hlsl");
        fs::write(&source_path, &translation.source).unwrap();
        fs::write(
            out_dir.join("wgsl_shaders.rs"),
            translation.rust_constants(),
        )
        .unwrap();
        WgslShaders {
            source_path,
            translation,
        }
    }

    // Read only by `compile_shaders`, which exists in Windows release builds.
    #[cfg_attr(
        not(all(target_os = "windows", not(debug_assertions))),
        allow(dead_code)
    )]
    pub struct WgslPasses {
        pub source_path: PathBuf,
        pub translation: gpui_shader_build::PassTranslation,
    }

    /// Writes the HLSL translation of the backdrop blur's passes, and their binding registers and
    /// entry points, to `OUT_DIR` as `wgsl_passes.hlsl` and `wgsl_passes.rs`.
    pub fn translate_backdrop_passes() -> WgslPasses {
        let translation = match gpui_shader_build::translate_passes(
            Target::Direct3D11,
            &gpui_shader_build::BACKDROP_PASSES,
        ) {
            Ok(translation) => translation,
            Err(error) => {
                println!("cargo::error=WGSL backdrop pass translation failed:
{error}");
                process::exit(1);
            }
        };
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let source_path = out_dir.join("wgsl_passes.hlsl");
        fs::write(&source_path, &translation.source).unwrap();
        fs::write(out_dir.join("wgsl_passes.rs"), translation.rust_constants()).unwrap();
        WgslPasses {
            source_path,
            translation,
        }
    }
}

#[cfg(all(target_os = "windows", not(debug_assertions)))]
mod shader_compilation {
    use std::{
        fs,
        io::Write,
        path::{Path, PathBuf},
        process::{self, Command},
    };

    use crate::wgsl_translation::{WgslPasses, WgslShaders};

    pub fn compile_shaders(wgsl_shaders: &WgslShaders, wgsl_passes: &WgslPasses) {
        let shader_path =
            PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/shaders.hlsl");
        let out_dir = std::env::var("OUT_DIR").unwrap();

        println!("cargo:rerun-if-changed={}", shader_path.display());

        // Check if fxc.exe is available
        let fxc_path = find_fxc_compiler();

        // Define all modules
        let modules = [
            "quad",
            "shadow",
            "path_rasterization",
            "path_sprite",
            "underline",
            "monochrome_sprite",
            "subpixel_sprite",
            "polychrome_sprite",
            "surface",
        ];

        let rust_binding_path = format!("{}/shaders_bytes.rs", out_dir);
        if Path::new(&rust_binding_path).exists() {
            fs::remove_file(&rust_binding_path)
                .expect("Failed to remove existing Rust binding file");
        }
        for module in modules {
            compile_shader_for_module(
                module,
                &out_dir,
                &fxc_path,
                shader_path.to_str().unwrap(),
                &rust_binding_path,
            );
        }

        {
            let shader_path = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
                .join("src/color_text_raster.hlsl");
            compile_shader_for_module(
                "emoji_rasterization",
                &out_dir,
                &fxc_path,
                shader_path.to_str().unwrap(),
                &rust_binding_path,
            );
        }

        let wgsl_shader_path = wgsl_shaders.source_path.to_str().unwrap();
        for primitive in &wgsl_shaders.translation.primitives {
            for (entry_point, target, stage) in [
                (&primitive.vertex_entry_point, "vs_5_0", "VERTEX"),
                (&primitive.fragment_entry_point, "ps_5_0", "FRAGMENT"),
            ] {
                let output_file = format!("{out_dir}/{entry_point}.h");
                let const_name = format!("{}_{stage}_BYTES", primitive.primitive.name);
                compile_shader_impl(
                    &fxc_path,
                    entry_point,
                    &output_file,
                    &const_name,
                    wgsl_shader_path,
                    target,
                );
                generate_rust_binding(&const_name, &output_file, &rust_binding_path);
            }
        }

        // The backdrop passes share a vertex entry point; each pass gets its own copy of it.
        let wgsl_pass_path = wgsl_passes.source_path.to_str().unwrap();
        for translated in &wgsl_passes.translation.passes {
            let name = translated.pass.name;
            for (entry_point, target, stage) in [
                (&translated.vertex_entry_point, "vs_5_0", "VERTEX"),
                (&translated.fragment_entry_point, "ps_5_0", "FRAGMENT"),
            ] {
                let output_file = format!("{out_dir}/{name}_{stage}.h");
                let const_name = format!("{name}_{stage}_BYTES");
                compile_shader_impl(
                    &fxc_path,
                    entry_point,
                    &output_file,
                    &const_name,
                    wgsl_pass_path,
                    target,
                );
                generate_rust_binding(&const_name, &output_file, &rust_binding_path);
            }
        }
    }

    /// Locate `binary` in the newest installed Windows SDK.
    pub fn find_latest_windows_sdk_binary(
        binary: &str,
    ) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
        let key = windows_registry::LOCAL_MACHINE
            .open("SOFTWARE\\WOW6432Node\\Microsoft\\Microsoft SDKs\\Windows\\v10.0")?;

        let install_folder: String = key.get_string("InstallationFolder")?; // "C:\Program Files (x86)\Windows Kits\10\"
        let install_folder_bin = Path::new(&install_folder).join("bin");

        let mut versions: Vec<_> = std::fs::read_dir(&install_folder_bin)?
            .flatten()
            .filter(|entry| entry.path().is_dir())
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();

        versions.sort_by_key(|s| {
            s.split('.')
                .filter_map(|p| p.parse().ok())
                .collect::<Vec<u32>>()
        });

        let arch = match std::env::consts::ARCH {
            "x86_64" => "x64",
            "aarch64" => "arm64",
            _ => Err(format!(
                "Unsupported architecture: {}",
                std::env::consts::ARCH
            ))?,
        };

        if let Some(highest_version) = versions.last() {
            return Ok(Some(
                install_folder_bin
                    .join(highest_version)
                    .join(arch)
                    .join(binary),
            ));
        }

        Ok(None)
    }

    /// You can set the `GPUI_FXC_PATH` environment variable to specify the path to the fxc.exe compiler.
    fn find_fxc_compiler() -> String {
        // Check environment variable
        if let Ok(path) = std::env::var("GPUI_FXC_PATH")
            && Path::new(&path).exists()
        {
            return path;
        }

        // Try to find in PATH
        // NOTE: This has to be `where.exe` on Windows, not `where`, it must be ended with `.exe`
        if let Ok(output) = std::process::Command::new("where.exe")
            .arg("fxc.exe")
            .output()
            && output.status.success()
        {
            let path = String::from_utf8_lossy(&output.stdout);
            return path.trim().to_string();
        }

        if let Ok(Some(path)) = find_latest_windows_sdk_binary("fxc.exe") {
            return path.to_string_lossy().into_owned();
        }

        panic!("Failed to find fxc.exe");
    }

    fn compile_shader_for_module(
        module: &str,
        out_dir: &str,
        fxc_path: &str,
        shader_path: &str,
        rust_binding_path: &str,
    ) {
        // Compile vertex shader
        let output_file = format!("{}/{}_vs.h", out_dir, module);
        let const_name = format!("{}_VERTEX_BYTES", module.to_uppercase());
        compile_shader_impl(
            fxc_path,
            &format!("{module}_vertex"),
            &output_file,
            &const_name,
            shader_path,
            "vs_4_1",
        );
        generate_rust_binding(&const_name, &output_file, rust_binding_path);

        // Compile fragment shader
        let output_file = format!("{}/{}_ps.h", out_dir, module);
        let const_name = format!("{}_FRAGMENT_BYTES", module.to_uppercase());
        compile_shader_impl(
            fxc_path,
            &format!("{module}_fragment"),
            &output_file,
            &const_name,
            shader_path,
            "ps_4_1",
        );
        generate_rust_binding(&const_name, &output_file, rust_binding_path);
    }

    fn compile_shader_impl(
        fxc_path: &str,
        entry_point: &str,
        output_path: &str,
        var_name: &str,
        shader_path: &str,
        target: &str,
    ) {
        let output = Command::new(fxc_path)
            .args([
                "/T",
                target,
                "/E",
                entry_point,
                "/Fh",
                output_path,
                "/Vn",
                var_name,
                "/O3",
                shader_path,
            ])
            .output();

        match output {
            Ok(result) => {
                if result.status.success() {
                    return;
                }
                println!(
                    "cargo::error=Shader compilation failed for {}:\n{}",
                    entry_point,
                    String::from_utf8_lossy(&result.stderr)
                );
                process::exit(1);
            }
            Err(e) => {
                println!("cargo::error=Failed to run fxc for {}: {}", entry_point, e);
                process::exit(1);
            }
        }
    }

    fn generate_rust_binding(const_name: &str, head_file: &str, output_path: &str) {
        let header_content = fs::read_to_string(head_file).expect("Failed to read header file");
        let const_definition = {
            let global_var_start = header_content.find("const BYTE").unwrap();
            let global_var = &header_content[global_var_start..];
            let equal = global_var.find('=').unwrap();
            global_var[equal + 1..].trim()
        };
        let rust_binding = format!(
            "const {}: &[u8] = &{}\n",
            const_name,
            const_definition.replace('{', "[").replace('}', "]")
        );
        let mut options = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(output_path)
            .expect("Failed to open Rust binding file");
        options
            .write_all(rust_binding.as_bytes())
            .expect("Failed to write Rust binding file");
    }
}

#[cfg(all(target_os = "windows", not(debug_assertions)))]
use shader_compilation::compile_shaders;
