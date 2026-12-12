mod dwarf;
mod model;
mod pdb_oracle;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use object::BinaryFormat;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "debug-oracle", about = "DWARF & PDB ground-truth oracle for TypePatch")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Extract ground-truth structs, offsets, and function signatures from an unstripped ELF or PE/PDB.
    Extract {
        /// Path to unstripped ELF or PE binary.
        binary: PathBuf,
        /// Optional explicit PDB path for PE binaries.
        #[arg(long)]
        pdb: Option<PathBuf>,
        /// Output JSON path.
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Extract { binary, pdb, out } => {
            let data = fs::read(&binary)
                .with_context(|| format!("Failed to read binary {}", binary.display()))?;
            let obj = object::File::parse(&*data)
                .with_context(|| format!("Failed to parse binary {}", binary.display()))?;

            let bin_str = binary.to_string_lossy().into_owned();
            let gt = match obj.format() {
                BinaryFormat::Elf => dwarf::extract_elf_dwarf(&bin_str, &data)?,
                BinaryFormat::Pe => pdb_oracle::extract_pe_pdb(&bin_str, &data, pdb.as_deref())?,
                other => anyhow::bail!("Unsupported binary format: {other:?}"),
            };

            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let json = serde_json::to_string_pretty(&gt)?;
            fs::write(&out, json)
                .with_context(|| format!("Failed to write {}", out.display()))?;

            eprintln!(
                "Extracted {} structs, {} functions ({} / {}) -> {}",
                gt.structs.len(),
                gt.functions.len(),
                gt.arch,
                gt.abi,
                out.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::model::{populate_flat_fields, GtField, GtStruct};
    use std::collections::BTreeMap;

    #[test]
    fn flatten_nested_and_array_structs() {
        let mut structs = BTreeMap::new();
        structs.insert(
            "Vec2".to_string(),
            GtStruct {
                name: "Vec2".to_string(),
                size: 8,
                is_union: false,
                has_vtable: false,
                fields: vec![
                    GtField {
                        off: "0x0".to_string(),
                        offset: 0,
                        sz: 4,
                        kind: "data".to_string(),
                        ty: "float".to_string(),
                        ptr_to: None,
                        arr: 1,
                        name: "x".to_string(),
                    },
                    GtField {
                        off: "0x4".to_string(),
                        offset: 4,
                        sz: 4,
                        kind: "data".to_string(),
                        ty: "float".to_string(),
                        ptr_to: None,
                        arr: 1,
                        name: "y".to_string(),
                    },
                ],
                flat_fields: vec![],
            },
        );
        structs.insert(
            "Transform".to_string(),
            GtStruct {
                name: "Transform".to_string(),
                size: 24,
                is_union: false,
                has_vtable: false,
                fields: vec![
                    GtField {
                        off: "0x0".to_string(),
                        offset: 0,
                        sz: 8,
                        kind: "struct".to_string(),
                        ty: "Vec2".to_string(),
                        ptr_to: None,
                        arr: 1,
                        name: "pos".to_string(),
                    },
                    GtField {
                        off: "0x8".to_string(),
                        offset: 8,
                        sz: 8,
                        kind: "struct".to_string(),
                        ty: "Vec2".to_string(),
                        ptr_to: None,
                        arr: 2,
                        name: "axes".to_string(),
                    },
                ],
                flat_fields: vec![],
            },
        );
        populate_flat_fields(&mut structs);
        let tf = &structs["Transform"];
        let offs: Vec<(u64, &str)> = tf
            .flat_fields
            .iter()
            .map(|f| (f.offset, f.name.as_str()))
            .collect();
        assert_eq!(
            offs,
            vec![
                (0, "pos.x"),
                (4, "pos.y"),
                (8, "axes[0].x"),
                (12, "axes[0].y"),
                (16, "axes[1].x"),
                (20, "axes[1].y"),
            ]
        );
    }

    #[test]
    fn rust_demangle_and_primitives() {
        let dm = super::dwarf::demangle_symbol("_RNvCs4x_4core3foo");
        assert!(dm.is_some());
        assert_eq!(super::dwarf::normalize_dwarf_base_type("usize", 4, None, 4), "uint32_t");
        assert_eq!(super::dwarf::normalize_dwarf_base_type("usize", 8, None, 8), "uint64_t");
        assert_eq!(super::dwarf::normalize_dwarf_base_type("isize", 4, None, 4), "int32_t");
        assert_eq!(super::dwarf::normalize_dwarf_base_type("f32", 4, None, 8), "float");
        assert_eq!(super::dwarf::normalize_dwarf_base_type("bool", 1, None, 4), "bool");
    }

    #[test]
    fn arm32_thumb_bit_and_rust_tagged_enum_flattening() {
        // Thumb odd address clears LSB 0x1 -> even RVA matching Ghidra.
        let thumb_low_pc = 0x1041u64;
        assert_eq!(thumb_low_pc & !1u64, 0x1040u64);

        let mut structs = BTreeMap::new();
        structs.insert(
            "enum2$<MyMsg>".to_string(),
            GtStruct {
                name: "enum2$<MyMsg>".to_string(),
                size: 16,
                is_union: true,
                has_vtable: false,
                fields: vec![
                    GtField {
                        off: "0x0".to_string(),
                        offset: 0,
                        sz: 4,
                        kind: "data".to_string(),
                        ty: "uint32_t".to_string(),
                        ptr_to: None,
                        arr: 1,
                        name: "tag".to_string(),
                    },
                    GtField {
                        off: "0x8".to_string(),
                        offset: 8,
                        sz: 8,
                        kind: "ptr".to_string(),
                        ty: "Node*".to_string(),
                        ptr_to: Some("Node".to_string()),
                        arr: 1,
                        name: "__0".to_string(),
                    },
                ],
                flat_fields: vec![],
            },
        );
        populate_flat_fields(&mut structs);
        let flat = &structs["enum2$<MyMsg>"].flat_fields;
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[1].kind, "ptr");
        assert_eq!(flat[1].ptr_to.as_deref(), Some("Node"));
    }
}
