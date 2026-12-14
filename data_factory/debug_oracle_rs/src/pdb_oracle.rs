use crate::model::{
    hex_u64, populate_flat_fields, strip_struct_prefix, GroundTruthBinary, GtField, GtFunction,
    GtParam, GtStruct,
};
use anyhow::{Context, Result};
use object::{Architecture, Object, ObjectSection};
use pdb::{FallibleIterator, Indirection, ItemFinder, PrimitiveKind, SymbolData, TypeData, TypeIndex};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
struct PdbResolvedType {
    c_type: String,
    size: u64,
    is_ptr: bool,
    is_float: bool,
    is_aggregate: bool,
    arr_len: u64,
    points_to_struct: Option<String>,
    struct_name: Option<String>,
    struct_idx: Option<TypeIndex>,
}

impl Default for PdbResolvedType {
    fn default() -> Self {
        Self {
            c_type: "void".to_string(),
            size: 0,
            is_ptr: false,
            is_float: false,
            is_aggregate: false,
            arr_len: 1,
            points_to_struct: None,
            struct_name: None,
            struct_idx: None,
        }
    }
}

struct PdbCtx<'a> {
    finder: &'a ItemFinder<'a, TypeIndex>,
    ptr_bytes: u64,
    full_structs_by_name: HashMap<String, TypeIndex>,
    type_cache: HashMap<TypeIndex, PdbResolvedType>,
    visiting: HashSet<TypeIndex>,
}

impl<'a> PdbCtx<'a> {
    fn new(
        finder: &'a ItemFinder<'a, TypeIndex>,
        ptr_bytes: u64,
        full_structs_by_name: HashMap<String, TypeIndex>,
    ) -> Self {
        Self {
            finder,
            ptr_bytes,
            full_structs_by_name,
            type_cache: HashMap::new(),
            visiting: HashSet::new(),
        }
    }

    fn resolve_type(&mut self, idx: TypeIndex) -> PdbResolvedType {
        if let Some(cached) = self.type_cache.get(&idx) {
            return cached.clone();
        }
        if self.visiting.contains(&idx) {
            return PdbResolvedType {
                c_type: "void*".to_string(),
                size: self.ptr_bytes,
                ..Default::default()
            };
        }
        self.visiting.insert(idx);
        let res = self.resolve_type_uncached(idx);
        self.visiting.remove(&idx);
        self.type_cache.insert(idx, res.clone());
        res
    }

    fn resolve_type_uncached(&mut self, idx: TypeIndex) -> PdbResolvedType {
        let Ok(item) = self.finder.find(idx) else {
            return PdbResolvedType::default();
        };
        let Ok(data) = item.parse() else {
            return PdbResolvedType::default();
        };

        match data {
            TypeData::Primitive(p) => resolve_primitive(p.kind, p.indirection, self.ptr_bytes),
            TypeData::Modifier(m) => self.resolve_type(m.underlying_type),
            TypeData::Pointer(p) => {
                let inner = self.resolve_type(p.underlying_type);
                let sz = if p.attributes.size() > 0 {
                    p.attributes.size() as u64
                } else {
                    self.ptr_bytes
                };
                let c_type = if inner.c_type == "void" || inner.c_type.is_empty() {
                    "void*".to_string()
                } else {
                    format!("{}*", inner.c_type)
                };
                PdbResolvedType {
                    c_type,
                    size: sz,
                    is_ptr: true,
                    points_to_struct: inner.struct_name.clone(),
                    ..Default::default()
                }
            }
            TypeData::Class(c) => {
                let name = c.name.to_string().into_owned();
                let mut size = c.size;
                let mut resolved_idx = idx;
                if (c.properties.forward_reference() || size == 0)
                    && self.full_structs_by_name.contains_key(&name)
                {
                    let full_idx = self.full_structs_by_name[&name];
                    resolved_idx = full_idx;
                    if let Ok(full_item) = self.finder.find(full_idx) {
                        if let Ok(TypeData::Class(fc)) = full_item.parse() {
                            size = fc.size;
                        }
                    }
                }
                PdbResolvedType {
                    c_type: name.clone(),
                    size,
                    is_aggregate: true,
                    struct_name: Some(name),
                    struct_idx: Some(resolved_idx),
                    ..Default::default()
                }
            }
            TypeData::Union(u) => {
                let name = u.name.to_string().into_owned();
                let mut size = u.size;
                let mut resolved_idx = idx;
                if (u.properties.forward_reference() || size == 0)
                    && self.full_structs_by_name.contains_key(&name)
                {
                    let full_idx = self.full_structs_by_name[&name];
                    resolved_idx = full_idx;
                    if let Ok(full_item) = self.finder.find(full_idx) {
                        if let Ok(TypeData::Union(fu)) = full_item.parse() {
                            size = fu.size;
                        }
                    }
                }
                PdbResolvedType {
                    c_type: name.clone(),
                    size,
                    is_aggregate: true,
                    struct_name: Some(name),
                    struct_idx: Some(resolved_idx),
                    ..Default::default()
                }
            }
            TypeData::Enumeration(e) => {
                let underlying = self.resolve_type(e.underlying_type);
                let name = e.name.to_string().into_owned();
                PdbResolvedType {
                    c_type: if name.is_empty() { underlying.c_type } else { name },
                    size: if underlying.size > 0 { underlying.size } else { 4 },
                    ..Default::default()
                }
            }
            TypeData::Array(a) => {
                let elem = self.resolve_type(a.element_type);
                let total_bytes = a.dimensions.iter().copied().max().unwrap_or(0) as u64;
                let arr_len = if elem.size > 0 && total_bytes >= elem.size {
                    (total_bytes / elem.size).max(1)
                } else {
                    elem.arr_len.max(1)
                };
                PdbResolvedType {
                    c_type: elem.c_type,
                    size: if total_bytes > 0 { total_bytes } else { elem.size },
                    is_ptr: elem.is_ptr,
                    is_float: elem.is_float,
                    is_aggregate: elem.is_aggregate,
                    arr_len,
                    points_to_struct: elem.points_to_struct,
                    struct_name: elem.struct_name,
                    struct_idx: elem.struct_idx,
                    ..Default::default()
                }
            }
            TypeData::Bitfield(bf) => self.resolve_type(bf.underlying_type),
            TypeData::Procedure(_) | TypeData::MemberFunction(_) => PdbResolvedType {
                c_type: "void*".to_string(),
                size: self.ptr_bytes,
                is_ptr: true,
                ..Default::default()
            },
            _ => PdbResolvedType::default(),
        }
    }

    fn collect_field_list(&mut self, list_idx: TypeIndex, out: &mut Vec<TypeData<'a>>) {
        let mut cur = Some(list_idx);
        let mut seen = HashSet::new();
        while let Some(idx) = cur {
            if !seen.insert(idx) {
                break;
            }
            let Ok(item) = self.finder.find(idx) else {
                break;
            };
            let Ok(TypeData::FieldList(fl)) = item.parse() else {
                break;
            };
            out.extend(fl.fields);
            cur = fl.continuation;
        }
    }

    fn extract_struct(&mut self, idx: TypeIndex, visited: &mut HashSet<TypeIndex>) -> Option<GtStruct> {
        if !visited.insert(idx) {
            return None;
        }
        let item = self.finder.find(idx).ok()?;
        let parsed = item.parse().ok()?;
        let (name, size, is_union, fields_idx, has_vtable_shape) = match parsed {
            TypeData::Class(c) => {
                if c.properties.forward_reference() || c.size == 0 {
                    return None;
                }
                (
                    c.name.to_string().into_owned(),
                    c.size,
                    false,
                    c.fields,
                    c.vtable_shape.is_some(),
                )
            }
            TypeData::Union(u) => {
                if u.properties.forward_reference() || u.size == 0 {
                    return None;
                }
                (u.name.to_string().into_owned(), u.size, true, Some(u.fields), false)
            }
            _ => return None,
        };

        let mut raw_fields = Vec::new();
        if let Some(fidx) = fields_idx {
            self.collect_field_list(fidx, &mut raw_fields);
        }

        let mut has_vtable = has_vtable_shape;
        let mut fields = Vec::new();

        for rf in raw_fields {
            match rf {
                TypeData::BaseClass(bc) => {
                    let base_rt = self.resolve_type(bc.base_class);
                    let base_off = bc.offset as u64;
                    if let Some(full_base_idx) = base_rt.struct_idx {
                        if let Some(base_st) = self.extract_struct(full_base_idx, visited) {
                            if base_st.has_vtable && base_off == 0 {
                                has_vtable = true;
                            }
                            for bf in base_st.fields {
                                let abs_off = base_off + bf.offset;
                                fields.push(GtField {
                                    off: hex_u64(abs_off),
                                    offset: abs_off,
                                    sz: bf.sz,
                                    kind: bf.kind,
                                    ty: bf.ty,
                                    ptr_to: bf.ptr_to,
                                    arr: bf.arr,
                                    name: bf.name,
                                });
                            }
                        }
                    }
                }
                TypeData::VirtualFunctionTablePointer(_) => {
                    has_vtable = true;
                    if !fields.iter().any(|f| f.offset == 0 && f.kind == "vtbl") {
                        fields.push(GtField {
                            off: "0x0".to_string(),
                            offset: 0,
                            sz: self.ptr_bytes,
                            kind: "vtbl".to_string(),
                            ty: "void**".to_string(),
                            ptr_to: None,
                            arr: 1,
                            name: "vptr".to_string(),
                        });
                    }
                }
                TypeData::Member(m) => {
                    let off = m.offset as u64;
                    let mname = m.name.to_string().into_owned();
                    let rt = self.resolve_type(m.field_type);
                    // Skip Rust/C++ zero-sized fields (e.g. PhantomData<T>, ()).
                    if rt.size == 0 {
                        continue;
                    }
                    if name.contains("dyn$")
                        && (mname == "vtable" || mname == "vtable_ptr")
                        && rt.size == self.ptr_bytes
                    {
                        has_vtable = true;
                        fields.push(GtField {
                            off: hex_u64(off),
                            offset: off,
                            sz: self.ptr_bytes,
                            kind: "vtbl".to_string(),
                            ty: "void**".to_string(),
                            ptr_to: None,
                            arr: 1,
                            name: "vptr".to_string(),
                        });
                        continue;
                    }
                    let elem_sz = if rt.arr_len > 1 && rt.size >= rt.arr_len {
                        rt.size / rt.arr_len
                    } else if rt.size > 0 {
                        rt.size
                    } else {
                        1
                    };

                    let kind = if rt.is_ptr {
                        "ptr".to_string()
                    } else if rt.is_aggregate && rt.struct_name.is_some() {
                        "struct".to_string()
                    } else {
                        "data".to_string()
                    };

                    let ptr_to = if kind == "ptr" {
                        rt.points_to_struct.clone()
                    } else {
                        None
                    };

                    fields.push(GtField {
                        off: hex_u64(off),
                        offset: off,
                        sz: elem_sz,
                        kind,
                        ty: rt.c_type,
                        ptr_to,
                        arr: rt.arr_len.max(1),
                        name: mname,
                    });
                }
                _ => {}
            }
        }

        if has_vtable && !fields.iter().any(|f| f.kind == "vtbl") && size >= self.ptr_bytes {
            if !fields.iter().any(|f| f.offset == 0) {
                fields.push(GtField {
                    off: "0x0".to_string(),
                    offset: 0,
                    sz: self.ptr_bytes,
                    kind: "vtbl".to_string(),
                    ty: "void**".to_string(),
                    ptr_to: None,
                    arr: 1,
                    name: "vptr".to_string(),
                });
            }
        }

        fields.sort_by(|a, b| a.offset.cmp(&b.offset).then(a.sz.cmp(&b.sz)).then(a.name.cmp(&b.name)));
        visited.remove(&idx);
        Some(GtStruct {
            name,
            size,
            is_union,
            has_vtable,
            fields,
            flat_fields: Vec::new(),
        })
    }

    fn resolve_arg_list(&mut self, arg_list_idx: TypeIndex) -> Vec<TypeIndex> {
        let Ok(item) = self.finder.find(arg_list_idx) else {
            return Vec::new();
        };
        let Ok(TypeData::ArgumentList(al)) = item.parse() else {
            return Vec::new();
        };
        al.arguments
    }
}

pub fn extract_pe_pdb(
    binary_path: &str,
    data: &[u8],
    explicit_pdb: Option<&Path>,
) -> Result<GroundTruthBinary> {
    let obj = object::File::parse(data).context("Failed to parse PE object")?;
    let (arch, bitness) = match obj.architecture() {
        Architecture::X86_64 => ("x64", 64u8),
        Architecture::Aarch64 => ("arm64", 64u8),
        Architecture::I386 => ("x86", 32u8),
        other => anyhow::bail!("Unsupported PE architecture: {other:?}"),
    };
    let ptr_bytes = (bitness / 8) as u64;
    let image_base = obj.relative_address_base();

    let mut sec_rvas: HashMap<u16, u64> = HashMap::new();
    for (idx, sec) in obj.sections().enumerate() {
        let sec_num = (idx + 1) as u16;
        sec_rvas.insert(sec_num, sec.address().saturating_sub(image_base));
    }

    let pdb_path = resolve_pdb_path(Path::new(binary_path), &obj, explicit_pdb)?;
    let pdb_file = File::open(&pdb_path)
        .with_context(|| format!("Failed to open PDB at {}", pdb_path.display()))?;
    let mut pdb = pdb::PDB::open(pdb_file).context("Failed to parse PDB")?;

    let type_info = pdb.type_information()?;
    let mut finder = type_info.finder();
    let mut type_iter = type_info.iter();
    let mut full_structs_by_name: HashMap<String, TypeIndex> = HashMap::new();
    let mut struct_indices: Vec<TypeIndex> = Vec::new();

    while let Some(item) = type_iter.next()? {
        finder.update(&type_iter);
        if let Ok(parsed) = item.parse() {
            match parsed {
                TypeData::Class(c) if !c.properties.forward_reference() && c.size > 0 => {
                    let name = c.name.to_string().into_owned();
                    if !name.is_empty() {
                        full_structs_by_name.entry(name).or_insert(item.index());
                        struct_indices.push(item.index());
                    }
                }
                TypeData::Union(u) if !u.properties.forward_reference() && u.size > 0 => {
                    let name = u.name.to_string().into_owned();
                    if !name.is_empty() {
                        full_structs_by_name.entry(name).or_insert(item.index());
                        struct_indices.push(item.index());
                    }
                }
                _ => {}
            }
        }
    }

    let mut ctx = PdbCtx::new(&finder, ptr_bytes, full_structs_by_name);
    let mut structs = BTreeMap::new();
    for s_idx in struct_indices {
        let mut visited = HashSet::new();
        if let Some(st) = ctx.extract_struct(s_idx, &mut visited) {
            structs.entry(st.name.clone()).or_insert(st);
        }
    }
    populate_flat_fields(&mut structs);

    let mut fn_by_rva: BTreeMap<u64, GtFunction> = BTreeMap::new();
    let dbi = pdb.debug_information()?;
    let mut modules = dbi.modules()?;
    while let Some(m) = modules.next()? {
        let Some(info) = pdb.module_info(&m)? else {
            continue;
        };
        let mut syms = info.symbols()?;
        let mut active_proc: Option<PendingProc> = None;
        let mut scope_depth: usize = 0;

        while let Some(sym) = syms.next()? {
            let Ok(sdata) = sym.parse() else {
                continue;
            };
            match sdata {
                SymbolData::Procedure(proc) => {
                    if let Some(done) = active_proc.take() {
                        insert_pdb_fn(&mut ctx, done, &sec_rvas, image_base, bitness, &mut fn_by_rva);
                    }
                    active_proc = Some(PendingProc {
                        name: proc.name.to_string().into_owned(),
                        type_index: proc.type_index,
                        section: proc.offset.section,
                        offset: proc.offset.offset as u64,
                        len: proc.len as u64,
                        param_names: Vec::new(),
                    });
                    scope_depth = 1;
                }
                SymbolData::Block(_) | SymbolData::Thunk(_) | SymbolData::InlineSite(_) => {
                    if active_proc.is_some() {
                        scope_depth += 1;
                    }
                }
                SymbolData::ScopeEnd => {
                    if active_proc.is_some() {
                        scope_depth = scope_depth.saturating_sub(1);
                        if scope_depth == 0 {
                            if let Some(done) = active_proc.take() {
                                insert_pdb_fn(
                                    &mut ctx,
                                    done,
                                    &sec_rvas,
                                    image_base,
                                    bitness,
                                    &mut fn_by_rva,
                                );
                            }
                        }
                    }
                }
                SymbolData::Local(loc) if scope_depth == 1 => {
                    if loc.flags.isparam {
                        if let Some(ref mut p) = active_proc {
                            p.param_names.push(loc.name.to_string().into_owned());
                        }
                    }
                }
                SymbolData::RegisterVariable(rv) if scope_depth == 1 => {
                    if let Some(ref mut p) = active_proc {
                        let name = rv.name.to_string().into_owned();
                        if !p.param_names.contains(&name) {
                            p.param_names.push(name);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(done) = active_proc.take() {
            insert_pdb_fn(&mut ctx, done, &sec_rvas, image_base, bitness, &mut fn_by_rva);
        }
    }

    Ok(GroundTruthBinary {
        binary_path: binary_path.to_string(),
        format: "pe".to_string(),
        arch: arch.to_string(),
        abi: "msvc".to_string(),
        bitness,
        image_base,
        is_pie: false,
        structs,
        functions: fn_by_rva.into_values().collect(),
    })
}

struct PendingProc {
    name: String,
    type_index: TypeIndex,
    section: u16,
    offset: u64,
    len: u64,
    param_names: Vec<String>,
}

fn insert_pdb_fn(
    ctx: &mut PdbCtx<'_>,
    proc: PendingProc,
    sec_rvas: &HashMap<u16, u64>,
    image_base: u64,
    bitness: u8,
    fn_by_rva: &mut BTreeMap<u64, GtFunction>,
) {
    if proc.len == 0 {
        return;
    }
    let Some(&sec_rva) = sec_rvas.get(&proc.section) else {
        return;
    };
    let rva = sec_rva + proc.offset;
    let va = image_base + rva;

    let mut has_this = false;
    let mut ret_ty = "void".to_string();
    let mut ret_size = 0u64;
    let mut param_types: Vec<(TypeIndex, bool)> = Vec::new();

    if let Ok(item) = ctx.finder.find(proc.type_index) {
        if let Ok(parsed) = item.parse() {
            match parsed {
                TypeData::Procedure(p) => {
                    if let Some(rt_idx) = p.return_type {
                        let rt = ctx.resolve_type(rt_idx);
                        ret_ty = rt.c_type;
                        ret_size = rt.size;
                    }
                    for arg_idx in ctx.resolve_arg_list(p.argument_list) {
                        param_types.push((arg_idx, false));
                    }
                }
                TypeData::MemberFunction(mf) => {
                    let rt = ctx.resolve_type(mf.return_type);
                    ret_ty = rt.c_type;
                    ret_size = rt.size;
                    if let Some(this_idx) = mf.this_pointer_type {
                        has_this = true;
                        param_types.push((this_idx, true));
                    }
                    for arg_idx in ctx.resolve_arg_list(mf.argument_list) {
                        param_types.push((arg_idx, false));
                    }
                }
                _ => {}
            }
        }
    }

    let mut params = Vec::new();
    for (idx, (tidx, is_this)) in param_types.into_iter().enumerate() {
        let rt = ctx.resolve_type(tidx);
        let pname = if is_this {
            "this".to_string()
        } else if let Some(n) = proc.param_names.get(idx) {
            n.clone()
        } else {
            format!("arg{idx}")
        };
        let eff_is_this = is_this || (idx == 0 && pname == "self" && rt.is_ptr);
        if eff_is_this {
            has_this = true;
        }
        let reg_class = if rt.is_ptr {
            "int".to_string()
        } else if rt.is_float {
            "float".to_string()
        } else if rt.is_aggregate && rt.size > 8 {
            "other".to_string()
        } else {
            "int".to_string()
        };
        params.push(GtParam {
            index: idx,
            name: pname,
            ty: rt.c_type,
            size: rt.size,
            reg_class,
            is_ptr: rt.is_ptr,
            is_this: eff_is_this,
            points_to_struct: rt.points_to_struct.map(|s| strip_struct_prefix(&s).to_string()),
        });
    }

    let cc = if bitness == 32 {
        if has_this {
            "__thiscall"
        } else {
            "__cdecl"
        }
    } else {
        "__fastcall"
    }
    .to_string();

    fn_by_rva.entry(rva).or_insert(GtFunction {
        va: hex_u64(va),
        rva: hex_u64(rva),
        size: proc.len,
        name: proc.name.clone(),
        demangled_name: proc.name,
        ret: ret_ty,
        ret_size,
        cc,
        has_this,
        params,
    });
}

fn resolve_pdb_path(
    bin_path: &Path,
    obj: &object::File<'_>,
    explicit_pdb: Option<&Path>,
) -> Result<std::path::PathBuf> {
    if let Some(p) = explicit_pdb {
        return Ok(p.to_path_buf());
    }
    if let Ok(Some(cv)) = obj.pdb_info() {
        let raw_path = String::from_utf8_lossy(cv.path()).into_owned();
        let p = Path::new(&raw_path);
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        if let Some(fname) = p.file_name() {
            let sibling = bin_path.with_file_name(fname);
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    let sibling = bin_path.with_extension("pdb");
    if sibling.is_file() {
        return Ok(sibling);
    }
    anyhow::bail!(
        "Could not locate PDB for {}. Pass --pdb <path>.",
        bin_path.display()
    );
}

fn resolve_primitive(kind: PrimitiveKind, indirection: Option<Indirection>, ptr_bytes: u64) -> PdbResolvedType {
    let (base_ty, base_sz, is_float) = match kind {
        PrimitiveKind::Void => ("void", 0, false),
        PrimitiveKind::Char | PrimitiveKind::RChar => ("char", 1, false),
        PrimitiveKind::UChar => ("uint8_t", 1, false),
        PrimitiveKind::I8 => ("int8_t", 1, false),
        PrimitiveKind::U8 => ("uint8_t", 1, false),
        PrimitiveKind::Short | PrimitiveKind::I16 => ("int16_t", 2, false),
        PrimitiveKind::UShort | PrimitiveKind::U16 | PrimitiveKind::WChar | PrimitiveKind::RChar16 => {
            ("uint16_t", 2, false)
        }
        PrimitiveKind::Long | PrimitiveKind::I32 => ("int32_t", 4, false),
        PrimitiveKind::ULong | PrimitiveKind::U32 | PrimitiveKind::RChar32 => ("uint32_t", 4, false),
        PrimitiveKind::Quad | PrimitiveKind::I64 => ("int64_t", 8, false),
        PrimitiveKind::UQuad | PrimitiveKind::U64 => ("uint64_t", 8, false),
        PrimitiveKind::F32 => ("float", 4, true),
        PrimitiveKind::F64 => ("double", 8, true),
        PrimitiveKind::Bool8 => ("bool", 1, false),
        PrimitiveKind::Bool16 => ("bool", 2, false),
        PrimitiveKind::Bool32 => ("bool", 4, false),
        PrimitiveKind::Bool64 => ("bool", 8, false),
        _ => ("uint64_t", ptr_bytes, false),
    };

    if let Some(ind) = indirection {
        let ptr_sz = match ind {
            Indirection::Near16 => 2,
            Indirection::Near32 | Indirection::Far16 | Indirection::Huge16 => 4,
            Indirection::Near64 => 8,
            _ => ptr_bytes,
        };
        return PdbResolvedType {
            c_type: format!("{base_ty}*"),
            size: ptr_sz,
            is_ptr: true,
            ..Default::default()
        };
    }

    PdbResolvedType {
        c_type: base_ty.to_string(),
        size: base_sz,
        is_float,
        ..Default::default()
    }
}
