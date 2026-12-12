use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthBinary {
    pub binary_path: String,
    pub format: String,
    pub arch: String,
    pub abi: String,
    pub bitness: u8,
    pub image_base: u64,
    pub is_pie: bool,
    pub structs: BTreeMap<String, GtStruct>,
    pub functions: Vec<GtFunction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtStruct {
    pub name: String,
    pub size: u64,
    pub is_union: bool,
    pub has_vtable: bool,
    pub fields: Vec<GtField>,
    pub flat_fields: Vec<GtField>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtField {
    pub off: String,
    pub offset: u64,
    pub sz: u64,
    pub kind: String,
    pub ty: String,
    pub ptr_to: Option<String>,
    pub arr: u64,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtFunction {
    pub va: String,
    pub rva: String,
    pub size: u64,
    pub name: String,
    pub demangled_name: String,
    pub ret: String,
    pub ret_size: u64,
    pub cc: String,
    pub has_this: bool,
    pub params: Vec<GtParam>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtParam {
    pub index: usize,
    pub name: String,
    pub ty: String,
    pub size: u64,
    pub reg_class: String,
    pub is_ptr: bool,
    pub is_this: bool,
    pub points_to_struct: Option<String>,
}

pub fn hex_u64(v: u64) -> String {
    format!("0x{v:x}")
}

pub fn strip_struct_prefix(ty: &str) -> &str {
    let t = ty.trim();
    if let Some(rest) = t.strip_prefix("struct ") {
        rest.trim()
    } else if let Some(rest) = t.strip_prefix("class ") {
        rest.trim()
    } else if let Some(rest) = t.strip_prefix("union ") {
        rest.trim()
    } else {
        t
    }
}

pub fn populate_flat_fields(structs: &mut BTreeMap<String, GtStruct>) {
    let snapshot = structs.clone();
    for (sname, st) in structs.iter_mut() {
        let mut out = Vec::new();
        let mut visiting = HashSet::new();
        visiting.insert(sname.clone());
        flatten_recursive(&st.fields, 0, "", &snapshot, &mut visiting, 0, &mut out);
        out.sort_by(|a, b| a.offset.cmp(&b.offset).then(a.sz.cmp(&b.sz)).then(a.name.cmp(&b.name)));
        st.flat_fields = out;
    }
}

fn flatten_recursive(
    fields: &[GtField],
    base_offset: u64,
    prefix: &str,
    all_structs: &BTreeMap<String, GtStruct>,
    visiting: &mut HashSet<String>,
    depth: usize,
    out: &mut Vec<GtField>,
) {
    for fld in fields {
        let abs_off = base_offset + fld.offset;
        let full_name = if prefix.is_empty() {
            fld.name.clone()
        } else if fld.name.is_empty() {
            prefix.to_string()
        } else {
            format!("{prefix}.{}", fld.name)
        };

        if fld.kind == "struct" && depth < 10 {
            let sub_name = strip_struct_prefix(&fld.ty);
            if let Some(sub) = all_structs.get(sub_name) {
                if !sub.fields.is_empty() && !visiting.contains(sub_name) {
                    visiting.insert(sub_name.to_string());
                    let arr_count = fld.arr.max(1);
                    let elem_sz = if sub.size > 0 { sub.size } else { fld.sz / arr_count };
                    if arr_count == 1 {
                        flatten_recursive(
                            &sub.fields,
                            abs_off,
                            &full_name,
                            all_structs,
                            visiting,
                            depth + 1,
                            out,
                        );
                    } else {
                        let expand_cap = arr_count.min(16);
                        for idx in 0..expand_cap {
                            let elem_prefix = format!("{full_name}[{idx}]");
                            flatten_recursive(
                                &sub.fields,
                                abs_off + idx * elem_sz,
                                &elem_prefix,
                                all_structs,
                                visiting,
                                depth + 1,
                                out,
                            );
                        }
                    }
                    visiting.remove(sub_name);
                    continue;
                }
            }
        }

        out.push(GtField {
            off: hex_u64(abs_off),
            offset: abs_off,
            sz: fld.sz,
            kind: fld.kind.clone(),
            ty: fld.ty.clone(),
            ptr_to: fld.ptr_to.clone(),
            arr: fld.arr,
            name: full_name,
        });
    }
}
