use crate::model::{
    hex_u64, populate_flat_fields, strip_struct_prefix, GroundTruthBinary, GtField, GtFunction,
    GtParam, GtStruct,
};
use anyhow::{Context, Result};
use cpp_demangle::Symbol as CppSymbol;
use gimli::{
    AttributeValue, Dwarf, EndianSlice, Operation, RunTimeEndian, Unit, UnitOffset,
};
use object::{Architecture, Object, ObjectKind, ObjectSection, ObjectSegment};
use rustc_demangle::try_demangle as rust_try_demangle;
use std::collections::{BTreeMap, HashMap, HashSet};

type Reader<'a> = EndianSlice<'a, RunTimeEndian>;

#[derive(Debug, Clone)]
struct ResolvedType {
    c_type: String,
    size: u64,
    is_ptr: bool,
    is_float: bool,
    is_aggregate: bool,
    arr_len: u64,
    points_to_struct: Option<String>,
    struct_name: Option<String>,
    struct_key: Option<(usize, UnitOffset<usize>)>,
}

impl Default for ResolvedType {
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
            struct_key: None,
        }
    }
}

struct DwarfCtx<'a> {
    dwarf: &'a Dwarf<Reader<'a>>,
    units: Vec<Unit<Reader<'a>, usize>>,
    ptr_bytes: u64,
    qual_names: HashMap<(usize, UnitOffset<usize>), String>,
    full_structs_by_name: HashMap<String, (usize, UnitOffset<usize>)>,
    type_cache: HashMap<(usize, UnitOffset<usize>), ResolvedType>,
    visiting_types: HashSet<(usize, UnitOffset<usize>)>,
}

impl<'a> DwarfCtx<'a> {
    fn new(dwarf: &'a Dwarf<Reader<'a>>, ptr_bytes: u64) -> Result<Self> {
        let mut units = Vec::new();
        let mut iter = dwarf.units();
        while let Some(header) = iter.next()? {
            units.push(dwarf.unit(header)?);
        }

        let mut qual_names = HashMap::new();
        let mut full_structs_by_name = HashMap::new();

        for (u_idx, unit) in units.iter().enumerate() {
            let mut scope_stack: Vec<(isize, String)> = Vec::new();
            let mut depth: isize = 0;
            let mut entries = unit.entries();
            while let Some((delta_depth, entry)) = entries.next_dfs()? {
                depth += delta_depth;
                while let Some((d, _)) = scope_stack.last() {
                    if *d >= depth {
                        scope_stack.pop();
                    } else {
                        break;
                    }
                }

                let tag = entry.tag();
                let own_name = attr_string(dwarf, unit, entry, gimli::DW_AT_name);

                let is_scope_tag = matches!(
                    tag,
                    gimli::DW_TAG_namespace
                        | gimli::DW_TAG_structure_type
                        | gimli::DW_TAG_class_type
                        | gimli::DW_TAG_union_type
                );

                let qname = if let Some(ref name) = own_name {
                    if scope_stack.is_empty() {
                        name.clone()
                    } else {
                        let prefix: Vec<&str> =
                            scope_stack.iter().map(|(_, s)| s.as_str()).collect();
                        format!("{}::{name}", prefix.join("::"))
                    }
                } else {
                    String::new()
                };

                if !qname.is_empty() {
                    qual_names.insert((u_idx, entry.offset()), qname.clone());
                }

                if matches!(
                    tag,
                    gimli::DW_TAG_structure_type
                        | gimli::DW_TAG_class_type
                        | gimli::DW_TAG_union_type
                ) && !qname.is_empty()
                {
                    let is_decl = attr_flag(entry, gimli::DW_AT_declaration);
                    let byte_size = attr_u64(entry, gimli::DW_AT_byte_size).unwrap_or(0);
                    if !is_decl && byte_size > 0 {
                        full_structs_by_name
                            .entry(qname.clone())
                            .or_insert((u_idx, entry.offset()));
                    }
                }

                if is_scope_tag && !qname.is_empty() {
                    if let Some(ref name) = own_name {
                        scope_stack.push((depth, name.clone()));
                    }
                }
            }
        }

        Ok(Self {
            dwarf,
            units,
            ptr_bytes,
            qual_names,
            full_structs_by_name,
            type_cache: HashMap::new(),
            visiting_types: HashSet::new(),
        })
    }

    fn resolve_die_ref(
        &self,
        unit_idx: usize,
        val: &AttributeValue<Reader<'a>, usize>,
    ) -> Option<(usize, UnitOffset<usize>)> {
        match val {
            AttributeValue::UnitRef(off) => Some((unit_idx, *off)),
            AttributeValue::DebugInfoRef(di_off) => {
                for (idx, u) in self.units.iter().enumerate() {
                    if let Some(uo) = di_off.to_unit_offset(&u.header) {
                        return Some((idx, uo));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn attr_ref(
        &self,
        unit_idx: usize,
        offset: UnitOffset<usize>,
        attr: gimli::DwAt,
    ) -> Option<(usize, UnitOffset<usize>)> {
        let unit = &self.units[unit_idx];
        let entry = unit.entry(offset).ok()?;
        let val = entry.attr_value(attr).ok()??;
        self.resolve_die_ref(unit_idx, &val)
    }

    fn resolve_type(&mut self, unit_idx: usize, offset: UnitOffset<usize>) -> ResolvedType {
        let key = (unit_idx, offset);
        if let Some(cached) = self.type_cache.get(&key) {
            return cached.clone();
        }
        if self.visiting_types.contains(&key) {
            let fallback_name = self
                .qual_names
                .get(&key)
                .cloned()
                .unwrap_or_else(|| "void".to_string());
            return ResolvedType {
                c_type: fallback_name,
                ..Default::default()
            };
        }
        self.visiting_types.insert(key);
        let res = self.resolve_type_uncached(unit_idx, offset);
        self.visiting_types.remove(&key);
        self.type_cache.insert(key, res.clone());
        res
    }

    fn resolve_type_uncached(&mut self, unit_idx: usize, offset: UnitOffset<usize>) -> ResolvedType {
        let unit = &self.units[unit_idx];
        let Ok(entry) = unit.entry(offset) else {
            return ResolvedType::default();
        };

        let tag = entry.tag();
        match tag {
            gimli::DW_TAG_base_type => {
                let raw_name = attr_string(self.dwarf, unit, &entry, gimli::DW_AT_name)
                    .unwrap_or_else(|| "int".to_string());
                let size = attr_u64(&entry, gimli::DW_AT_byte_size).unwrap_or(4);
                let encoding = entry
                    .attr_value(gimli::DW_AT_encoding)
                    .ok()
                    .flatten()
                    .and_then(|v| match v {
                        AttributeValue::Encoding(e) => Some(e),
                        _ => None,
                    });
                let is_float = matches!(
                    encoding,
                    Some(gimli::DW_ATE_float | gimli::DW_ATE_complex_float)
                );
                let c_type = normalize_dwarf_base_type(&raw_name, size, encoding, self.ptr_bytes);
                ResolvedType {
                    c_type,
                    size,
                    is_float,
                    ..Default::default()
                }
            }
            gimli::DW_TAG_pointer_type
            | gimli::DW_TAG_reference_type
            | gimli::DW_TAG_rvalue_reference_type => {
                let ptr_sz = attr_u64(&entry, gimli::DW_AT_byte_size).unwrap_or(self.ptr_bytes);
                if let Some((t_u, t_off)) = self.attr_ref(unit_idx, offset, gimli::DW_AT_type) {
                    let target = self.resolve_type(t_u, t_off);
                    let pts_struct = target.struct_name.clone();
                    let c_type = if target.c_type == "void" || target.c_type.is_empty() {
                        "void*".to_string()
                    } else if target.c_type.ends_with('*') {
                        format!("{}*", target.c_type)
                    } else {
                        format!("{}*", target.c_type)
                    };
                    ResolvedType {
                        c_type,
                        size: ptr_sz,
                        is_ptr: true,
                        points_to_struct: pts_struct,
                        ..Default::default()
                    }
                } else {
                    ResolvedType {
                        c_type: "void*".to_string(),
                        size: ptr_sz,
                        is_ptr: true,
                        ..Default::default()
                    }
                }
            }
            gimli::DW_TAG_const_type
            | gimli::DW_TAG_volatile_type
            | gimli::DW_TAG_restrict_type
            | gimli::DW_TAG_atomic_type => {
                if let Some((t_u, t_off)) = self.attr_ref(unit_idx, offset, gimli::DW_AT_type) {
                    self.resolve_type(t_u, t_off)
                } else {
                    ResolvedType {
                        c_type: "void".to_string(),
                        size: 0,
                        ..Default::default()
                    }
                }
            }
            gimli::DW_TAG_typedef => {
                let td_name = attr_string(self.dwarf, unit, &entry, gimli::DW_AT_name);
                if let Some((t_u, t_off)) = self.attr_ref(unit_idx, offset, gimli::DW_AT_type) {
                    let mut inner = self.resolve_type(t_u, t_off);
                    if let Some(ref name) = td_name {
                        if inner.struct_name.is_some()
                            && (inner.c_type.starts_with("anon_") || inner.c_type == "struct")
                        {
                            inner.c_type = name.clone();
                            inner.struct_name = Some(name.clone());
                        }
                    }
                    inner
                } else {
                    ResolvedType {
                        c_type: td_name.unwrap_or_else(|| "void".to_string()),
                        ..Default::default()
                    }
                }
            }
            gimli::DW_TAG_enumeration_type => {
                let size = attr_u64(&entry, gimli::DW_AT_byte_size).unwrap_or(4);
                let name = self
                    .qual_names
                    .get(&(unit_idx, offset))
                    .cloned()
                    .or_else(|| attr_string(self.dwarf, unit, &entry, gimli::DW_AT_name));
                let c_type = name.unwrap_or_else(|| format!("int{}_t", size * 8));
                ResolvedType {
                    c_type,
                    size,
                    ..Default::default()
                }
            }
            gimli::DW_TAG_structure_type | gimli::DW_TAG_class_type | gimli::DW_TAG_union_type => {
                let qname = self
                    .qual_names
                    .get(&(unit_idx, offset))
                    .cloned()
                    .unwrap_or_else(|| format!("anon_{unit_idx}_{}", offset.0));
                let is_decl = attr_flag(&entry, gimli::DW_AT_declaration);
                let mut byte_size = attr_u64(&entry, gimli::DW_AT_byte_size).unwrap_or(0);
                let mut resolved_key = (unit_idx, offset);
                if (is_decl || byte_size == 0) && self.full_structs_by_name.contains_key(&qname) {
                    let full_key = self.full_structs_by_name[&qname];
                    resolved_key = full_key;
                    if let Ok(full_entry) = self.units[full_key.0].entry(full_key.1) {
                        byte_size = attr_u64(&full_entry, gimli::DW_AT_byte_size).unwrap_or(0);
                    }
                }
                ResolvedType {
                    c_type: qname.clone(),
                    size: byte_size,
                    is_aggregate: true,
                    struct_name: Some(qname),
                    struct_key: Some(resolved_key),
                    ..Default::default()
                }
            }
            gimli::DW_TAG_array_type => {
                let count = array_count(&self.units[unit_idx], offset).unwrap_or(1).max(1);
                if let Some((t_u, t_off)) = self.attr_ref(unit_idx, offset, gimli::DW_AT_type) {
                    let elem = self.resolve_type(t_u, t_off);
                    let total_sz = elem.size.saturating_mul(count);
                    let total_arr = elem.arr_len.max(1).saturating_mul(count);
                    ResolvedType {
                        c_type: elem.c_type,
                        size: total_sz,
                        is_ptr: elem.is_ptr,
                        is_float: elem.is_float,
                        is_aggregate: elem.is_aggregate,
                        arr_len: total_arr,
                        points_to_struct: elem.points_to_struct,
                        struct_name: elem.struct_name,
                        struct_key: elem.struct_key,
                        ..Default::default()
                    }
                } else {
                    ResolvedType::default()
                }
            }
            gimli::DW_TAG_subroutine_type => ResolvedType {
                c_type: "void*".to_string(),
                size: self.ptr_bytes,
                is_ptr: true,
                ..Default::default()
            },
            gimli::DW_TAG_ptr_to_member_type => ResolvedType {
                c_type: "void*".to_string(),
                size: self.ptr_bytes,
                is_ptr: true,
                ..Default::default()
            },
            _ => ResolvedType::default(),
        }
    }

    fn extract_struct(&mut self, unit_idx: usize, offset: UnitOffset<usize>) -> Option<GtStruct> {
        let (is_union, qname, byte_size) = {
            let unit = &self.units[unit_idx];
            let entry = unit.entry(offset).ok()?;
            let is_decl = attr_flag(&entry, gimli::DW_AT_declaration);
            let byte_size = attr_u64(&entry, gimli::DW_AT_byte_size).unwrap_or(0);
            if is_decl || byte_size == 0 {
                return None;
            }
            let is_union = entry.tag() == gimli::DW_TAG_union_type;
            let qname = self
                .qual_names
                .get(&(unit_idx, offset))
                .cloned()
                .unwrap_or_else(|| format!("anon_{unit_idx}_{}", offset.0));
            (is_union, qname, byte_size)
        };

        // Gather direct children at depth 1 under this struct DIE.
        #[derive(Clone)]
        struct RawChild {
            tag: gimli::DwTag,
            name: Option<String>,
            type_ref: Option<(usize, UnitOffset<usize>)>,
            member_loc: Option<u64>,
            bit_size: Option<u64>,
            data_bit_offset: Option<u64>,
            artificial: bool,
            has_vtable_method: bool,
        }

        let mut children: Vec<RawChild> = Vec::new();
        let mut variant_parts: Vec<UnitOffset<usize>> = Vec::new();
        let addr_sz = self.ptr_bytes as u8;
        {
            let unit = &self.units[unit_idx];
            if let Ok(mut tree) = unit.entries_tree(Some(offset)) {
                if let Ok(root) = tree.root() {
                    let mut iter = root.children();
                    while let Ok(Some(child)) = iter.next() {
                        let e = child.entry();
                        let tag = e.tag();
                        if tag == gimli::DW_TAG_variant_part {
                            variant_parts.push(e.offset());
                            continue;
                        }
                        let name = attr_string(self.dwarf, unit, e, gimli::DW_AT_name);
                        let type_ref = e
                            .attr_value(gimli::DW_AT_type)
                            .ok()
                            .flatten()
                            .and_then(|v| self.resolve_die_ref(unit_idx, &v));
                        let member_loc = attr_member_offset(e, addr_sz);
                        let bit_size = attr_u64(e, gimli::DW_AT_bit_size);
                        let data_bit_offset = attr_u64(e, gimli::DW_AT_data_bit_offset);
                        let artificial = attr_flag(e, gimli::DW_AT_artificial);
                        let has_vtable_method = tag == gimli::DW_TAG_subprogram
                            && (e.attr_value(gimli::DW_AT_vtable_elem_location)
                                .ok()
                                .flatten()
                                .is_some()
                                || e.attr_value(gimli::DW_AT_virtuality)
                                    .ok()
                                    .flatten()
                                    .is_some());
                        children.push(RawChild {
                            tag,
                            name,
                            type_ref,
                            member_loc,
                            bit_size,
                            data_bit_offset,
                            artificial,
                            has_vtable_method,
                        });
                    }
                }
            }
        }

        let mut is_union = is_union;
        let mut has_vtable = false;
        let mut fields: Vec<GtField> = Vec::new();

        for ch in &children {
            if ch.has_vtable_method {
                has_vtable = true;
            }
            match ch.tag {
                gimli::DW_TAG_inheritance => {
                    let base_off = ch.member_loc.unwrap_or(0);
                    if let Some((bu, boff)) = ch.type_ref {
                        let base_rt = self.resolve_type(bu, boff);
                        if let Some((fu, foff)) = base_rt.struct_key {
                            if let Some(base_st) = self.extract_struct(fu, foff) {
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
                }
                gimli::DW_TAG_member => {
                    let byte_off = if let Some(loc) = ch.member_loc {
                        loc
                    } else if let Some(dbo) = ch.data_bit_offset {
                        dbo / 8
                    } else {
                        0
                    };
                    self.push_dwarf_member(
                        &qname,
                        ch.name.as_deref(),
                        ch.type_ref,
                        byte_off,
                        ch.bit_size,
                        ch.artificial,
                        &mut has_vtable,
                        &mut fields,
                    );
                }
                _ => {}
            }
        }

        for vp_off in variant_parts {
            self.extract_variant_part(unit_idx, vp_off, &qname, &mut is_union, &mut has_vtable, &mut fields);
        }

        if has_vtable && !fields.iter().any(|f| f.kind == "vtbl") && byte_size >= self.ptr_bytes {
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
        Some(GtStruct {
            name: qname,
            size: byte_size,
            is_union,
            has_vtable,
            fields,
            flat_fields: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn push_dwarf_member(
        &mut self,
        struct_name: &str,
        raw_mname: Option<&str>,
        type_ref: Option<(usize, UnitOffset<usize>)>,
        byte_off: u64,
        bit_size: Option<u64>,
        artificial: bool,
        has_vtable: &mut bool,
        fields: &mut Vec<GtField>,
    ) {
        let mname = raw_mname
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("m_{byte_off:x}"));
        let is_vptr = (artificial && mname.starts_with("_vptr"))
            || mname.starts_with("_vptr$")
            || ((mname == "vtable" || mname == "vtable_ptr")
                && (struct_name.contains("dyn ") || struct_name.contains("dyn$")));

        if is_vptr {
            *has_vtable = true;
            fields.push(GtField {
                off: hex_u64(byte_off),
                offset: byte_off,
                sz: self.ptr_bytes,
                kind: "vtbl".to_string(),
                ty: "void**".to_string(),
                ptr_to: None,
                arr: 1,
                name: "vptr".to_string(),
            });
            return;
        }

        let rt = if let Some((tu, toff)) = type_ref {
            self.resolve_type(tu, toff)
        } else {
            ResolvedType {
                c_type: format!("uint{}_t", self.ptr_bytes * 8),
                size: self.ptr_bytes,
                ..Default::default()
            }
        };

        // Skip Rust/C++ zero-sized types (e.g. PhantomData, ()).
        if rt.size == 0 && bit_size.is_none() {
            return;
        }

        let elem_sz = if rt.arr_len > 1 && rt.size >= rt.arr_len {
            rt.size / rt.arr_len
        } else if rt.size > 0 {
            rt.size
        } else if bit_size.is_some() {
            4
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
            off: hex_u64(byte_off),
            offset: byte_off,
            sz: elem_sz,
            kind,
            ty: rt.c_type,
            ptr_to,
            arr: rt.arr_len.max(1),
            name: mname,
        });
    }

    fn extract_variant_part(
        &mut self,
        unit_idx: usize,
        vp_off: UnitOffset<usize>,
        struct_name: &str,
        is_union: &mut bool,
        has_vtable: &mut bool,
        fields: &mut Vec<GtField>,
    ) {
        let addr_sz = self.ptr_bytes as u8;
        struct VariantMember {
            name: Option<String>,
            type_ref: Option<(usize, UnitOffset<usize>)>,
            byte_off: u64,
            bit_size: Option<u64>,
            artificial: bool,
        }
        let mut collected: Vec<VariantMember> = Vec::new();
        let mut variant_count = 0usize;
        {
            let unit = &self.units[unit_idx];
            if let Ok(mut tree) = unit.entries_tree(Some(vp_off)) {
                if let Ok(root) = tree.root() {
                    let mut iter = root.children();
                    while let Ok(Some(child)) = iter.next() {
                        let e = child.entry();
                        let tag = e.tag();
                        if tag == gimli::DW_TAG_member {
                            let off = attr_member_offset(e, addr_sz)
                                .or_else(|| attr_u64(e, gimli::DW_AT_data_bit_offset).map(|b| b / 8))
                                .unwrap_or(0);
                            collected.push(VariantMember {
                                name: attr_string(self.dwarf, unit, e, gimli::DW_AT_name),
                                type_ref: e
                                    .attr_value(gimli::DW_AT_type)
                                    .ok()
                                    .flatten()
                                    .and_then(|v| self.resolve_die_ref(unit_idx, &v)),
                                byte_off: off,
                                bit_size: attr_u64(e, gimli::DW_AT_bit_size),
                                artificial: attr_flag(e, gimli::DW_AT_artificial),
                            });
                        } else if tag == gimli::DW_TAG_variant {
                            variant_count += 1;
                            let mut v_iter = child.children();
                            while let Ok(Some(v_child)) = v_iter.next() {
                                let ve = v_child.entry();
                                if ve.tag() == gimli::DW_TAG_member {
                                    let off = attr_member_offset(ve, addr_sz)
                                        .or_else(|| {
                                            attr_u64(ve, gimli::DW_AT_data_bit_offset)
                                                .map(|b| b / 8)
                                        })
                                        .unwrap_or(0);
                                    collected.push(VariantMember {
                                        name: attr_string(self.dwarf, unit, ve, gimli::DW_AT_name),
                                        type_ref: ve
                                            .attr_value(gimli::DW_AT_type)
                                            .ok()
                                            .flatten()
                                            .and_then(|v| self.resolve_die_ref(unit_idx, &v)),
                                        byte_off: off,
                                        bit_size: attr_u64(ve, gimli::DW_AT_bit_size),
                                        artificial: attr_flag(ve, gimli::DW_AT_artificial),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        if variant_count > 1 {
            *is_union = true;
        }
        for vm in collected {
            self.push_dwarf_member(
                struct_name,
                vm.name.as_deref(),
                vm.type_ref,
                vm.byte_off,
                vm.bit_size,
                vm.artificial,
                has_vtable,
                fields,
            );
        }
    }

    fn extract_functions(&mut self, image_base: u64, abi: &str) -> Vec<GtFunction> {
        let mut by_rva: BTreeMap<u64, GtFunction> = BTreeMap::new();
        let cc = match abi {
            "msvc" => "__fastcall",
            "aapcs64" => "__aapcs64",
            "eabi" => "__aapcs",
            "o32" => "__o32",
            "n64" => "__n64",
            _ => "__sysv",
        }
        .to_string();

        let num_units = self.units.len();
        for u_idx in 0..num_units {
            let subprograms: Vec<UnitOffset<usize>> = {
                let unit = &self.units[u_idx];
                let mut list = Vec::new();
                let mut entries = unit.entries();
                while let Ok(Some((_, entry))) = entries.next_dfs() {
                    if entry.tag() == gimli::DW_TAG_subprogram {
                        list.push(entry.offset());
                    }
                }
                list
            };

            for sp_off in subprograms {
                let Some(func) = self.extract_one_function(u_idx, sp_off, image_base, &cc) else {
                    continue;
                };
                let rva_val = func.va_u64.saturating_sub(image_base);
                by_rva.entry(rva_val).or_insert(func.gt);
            }
        }

        by_rva.into_values().collect()
    }

    fn extract_one_function(
        &mut self,
        unit_idx: usize,
        sp_off: UnitOffset<usize>,
        image_base: u64,
        cc: &str,
    ) -> Option<ExtractedFn> {
        let (low_pc, high_pc_size, is_decl, inline_attr) = {
            let unit = &self.units[unit_idx];
            let entry = unit.entry(sp_off).ok()?;
            let is_decl = attr_flag(&entry, gimli::DW_AT_declaration);
            let inline_attr = entry
                .attr_value(gimli::DW_AT_inline)
                .ok()
                .flatten()
                .and_then(|v| match v {
                    AttributeValue::Inline(i) => Some(i),
                    _ => None,
                });
            let low_pc = match entry.attr_value(gimli::DW_AT_low_pc).ok().flatten() {
                Some(AttributeValue::Addr(a)) => a,
                _ => return None,
            };
            let high_pc_size = match entry.attr_value(gimli::DW_AT_high_pc).ok().flatten() {
                Some(AttributeValue::Addr(hi)) => hi.saturating_sub(low_pc),
                Some(AttributeValue::Udata(sz)) => sz,
                Some(AttributeValue::Data1(sz)) => sz as u64,
                Some(AttributeValue::Data2(sz)) => sz as u64,
                Some(AttributeValue::Data4(sz)) => sz as u64,
                Some(AttributeValue::Data8(sz)) => sz,
                _ => 0,
            };
            (low_pc, high_pc_size, is_decl, inline_attr)
        };

        if is_decl || low_pc == 0 || high_pc_size == 0 {
            return None;
        }
        // Clear Thumb mode LSB on 32-bit ARM EABI so RVAs match Ghidra even entrypoints.
        let low_pc = if self.ptr_bytes == 4 && cc == "__aapcs" {
            low_pc & !1u64
        } else {
            low_pc
        };
        // Skip abstract inline-only definitions.
        if matches!(
            inline_attr,
            Some(gimli::DW_INL_inlined | gimli::DW_INL_declared_inlined)
        ) {
            return None;
        }

        // Collect origin chain (concrete -> abstract_origin -> specification).
        let mut chain = vec![(unit_idx, sp_off)];
        let mut cur = (unit_idx, sp_off);
        for _ in 0..4 {
            let next = self
                .attr_ref(cur.0, cur.1, gimli::DW_AT_abstract_origin)
                .or_else(|| self.attr_ref(cur.0, cur.1, gimli::DW_AT_specification));
            if let Some(nxt) = next {
                if chain.contains(&nxt) {
                    break;
                }
                chain.push(nxt);
                cur = nxt;
            } else {
                break;
            }
        }

        let mut raw_name = None;
        let mut linkage_name = None;
        let mut ret_ref = None;
        let mut obj_ptr_ref = None;

        for &(cu, co) in &chain {
            let unit = &self.units[cu];
            let Ok(entry) = unit.entry(co) else { continue };
            if raw_name.is_none() {
                raw_name = attr_string(self.dwarf, unit, &entry, gimli::DW_AT_name);
            }
            if linkage_name.is_none() {
                linkage_name = attr_string(self.dwarf, unit, &entry, gimli::DW_AT_linkage_name)
                    .or_else(|| attr_string(self.dwarf, unit, &entry, gimli::DW_AT_MIPS_linkage_name));
            }
            if ret_ref.is_none() {
                ret_ref = entry
                    .attr_value(gimli::DW_AT_type)
                    .ok()
                    .flatten()
                    .and_then(|v| self.resolve_die_ref(cu, &v));
            }
            if obj_ptr_ref.is_none() {
                obj_ptr_ref = entry
                    .attr_value(gimli::DW_AT_object_pointer)
                    .ok()
                    .flatten()
                    .and_then(|v| self.resolve_die_ref(cu, &v));
            }
        }

        let (ret_ty, ret_size) = if let Some((ru, ro)) = ret_ref {
            let rt = self.resolve_type(ru, ro);
            (rt.c_type, rt.size)
        } else {
            ("void".to_string(), 0)
        };

        let name = linkage_name
            .clone()
            .or_else(|| raw_name.clone())
            .unwrap_or_else(|| format!("sub_{low_pc:x}"));
        let demangled_name = linkage_name
            .as_deref()
            .and_then(demangle_symbol)
            .or(raw_name)
            .unwrap_or_else(|| name.clone());

        // Gather formal parameters from concrete DIE; if none, fall back to origin chain.
        let mut raw_params = self.collect_formal_params(unit_idx, sp_off);
        if raw_params.is_empty() {
            for &(cu, co) in chain.iter().skip(1) {
                raw_params = self.collect_formal_params(cu, co);
                if !raw_params.is_empty() {
                    break;
                }
            }
        }

        let mut params = Vec::new();
        let mut has_this = obj_ptr_ref.is_some();
        for (idx, rp) in raw_params.into_iter().enumerate() {
            let rt = if let Some((tu, to)) = rp.type_ref {
                self.resolve_type(tu, to)
            } else {
                ResolvedType {
                    c_type: format!("uint{}_t", self.ptr_bytes * 8),
                    size: self.ptr_bytes,
                    ..Default::default()
                }
            };
            let is_this = rp.is_this
                || obj_ptr_ref == Some(rp.die_key)
                || (idx == 0 && (rp.name == "this" || (rp.name == "self" && rt.is_ptr)));
            if is_this {
                has_this = true;
            }
            let reg_class = if rt.is_ptr {
                "int".to_string()
            } else if rt.is_float {
                "float".to_string()
            } else if rt.is_aggregate && rt.size > 16 {
                "other".to_string()
            } else {
                "int".to_string()
            };
            params.push(GtParam {
                index: idx,
                name: rp.name,
                ty: rt.c_type,
                size: rt.size,
                reg_class,
                is_ptr: rt.is_ptr,
                is_this,
                points_to_struct: rt.points_to_struct.map(|s| strip_struct_prefix(&s).to_string()),
            });
        }

        let rva = low_pc.saturating_sub(image_base);
        Some(ExtractedFn {
            va_u64: low_pc,
            gt: GtFunction {
                va: hex_u64(low_pc),
                rva: hex_u64(rva),
                size: high_pc_size,
                name,
                demangled_name,
                ret: ret_ty,
                ret_size,
                cc: cc.to_string(),
                has_this,
                params,
            },
        })
    }

    fn collect_formal_params(
        &self,
        unit_idx: usize,
        sp_off: UnitOffset<usize>,
    ) -> Vec<RawFormalParam> {
        let mut out = Vec::new();
        let unit = &self.units[unit_idx];
        let Ok(mut tree) = unit.entries_tree(Some(sp_off)) else {
            return out;
        };
        let Ok(root) = tree.root() else {
            return out;
        };
        let mut iter = root.children();
        let mut param_idx = 0usize;
        while let Ok(Some(child)) = iter.next() {
            let e = child.entry();
            if e.tag() != gimli::DW_TAG_formal_parameter {
                continue;
            }
            let origin = e
                .attr_value(gimli::DW_AT_abstract_origin)
                .ok()
                .flatten()
                .and_then(|v| self.resolve_die_ref(unit_idx, &v));

            let mut pname = attr_string(self.dwarf, unit, e, gimli::DW_AT_name);
            let mut type_ref = e
                .attr_value(gimli::DW_AT_type)
                .ok()
                .flatten()
                .and_then(|v| self.resolve_die_ref(unit_idx, &v));
            let mut artificial = attr_flag(e, gimli::DW_AT_artificial);

            if let Some((ou, oo)) = origin {
                if let Ok(oe) = self.units[ou].entry(oo) {
                    if pname.is_none() {
                        pname = attr_string(self.dwarf, &self.units[ou], &oe, gimli::DW_AT_name);
                    }
                    if type_ref.is_none() {
                        type_ref = oe
                            .attr_value(gimli::DW_AT_type)
                            .ok()
                            .flatten()
                            .and_then(|v| self.resolve_die_ref(ou, &v));
                    }
                    if !artificial {
                        artificial = attr_flag(&oe, gimli::DW_AT_artificial);
                    }
                }
            }

            let final_name = pname.unwrap_or_else(|| {
                if artificial && param_idx == 0 {
                    "this".to_string()
                } else {
                    format!("arg{param_idx}")
                }
            });
            let is_this = (artificial && param_idx == 0) || final_name == "this";
            out.push(RawFormalParam {
                die_key: (unit_idx, e.offset()),
                name: final_name,
                type_ref,
                is_this,
            });
            param_idx += 1;
        }
        out
    }
}

struct RawFormalParam {
    die_key: (usize, UnitOffset<usize>),
    name: String,
    type_ref: Option<(usize, UnitOffset<usize>)>,
    is_this: bool,
}

struct ExtractedFn {
    va_u64: u64,
    gt: GtFunction,
}

pub fn extract_elf_dwarf(binary_path: &str, data: &[u8]) -> Result<GroundTruthBinary> {
    let obj = object::File::parse(data).context("Failed to parse ELF object")?;
    let (arch, abi, bitness) = match obj.architecture() {
        Architecture::X86_64 => ("x64", "sysv", 64u8),
        Architecture::Aarch64 => ("arm64", "aapcs64", 64u8),
        Architecture::Arm => ("arm32", "eabi", 32u8),
        Architecture::I386 => ("x86", "sysv", 32u8),
        Architecture::Mips => ("mips32", "o32", 32u8),
        Architecture::Mips64 => ("mips64", "n64", 64u8),
        Architecture::PowerPc => ("ppc32", "sysv", 32u8),
        Architecture::PowerPc64 => ("ppc64", "sysv", 64u8),
        Architecture::Riscv32 => ("riscv32", "sysv", 32u8),
        Architecture::Riscv64 => ("riscv64", "sysv", 64u8),
        other => anyhow::bail!("Unsupported ELF architecture: {other:?}"),
    };
    let ptr_bytes = (bitness / 8) as u64;
    let is_pie = obj.kind() == ObjectKind::Dynamic;

    let mut min_vaddr: Option<u64> = None;
    for seg in obj.segments() {
        let addr = seg.address();
        min_vaddr = Some(match min_vaddr {
            Some(prev) => prev.min(addr),
            None => addr,
        });
    }
    let image_base = if is_pie { 0 } else { min_vaddr.unwrap_or(0) };

    let endian = if obj.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    let load_section = |id: gimli::SectionId| -> Result<Vec<u8>> {
        if let Some(sec) = obj.section_by_name(id.name()) {
            Ok(sec.uncompressed_data()?.into_owned())
        } else {
            Ok(Vec::new())
        }
    };

    let dwarf_sections = gimli::DwarfSections::load(load_section)?;
    let dwarf = dwarf_sections.borrow(|sec| EndianSlice::new(sec, endian));

    let mut ctx = DwarfCtx::new(&dwarf, ptr_bytes)?;

    let mut structs = BTreeMap::new();
    let struct_keys: Vec<(usize, UnitOffset<usize>)> =
        ctx.full_structs_by_name.values().copied().collect();
    for (u_idx, off) in struct_keys {
        if let Some(st) = ctx.extract_struct(u_idx, off) {
            structs.entry(st.name.clone()).or_insert(st);
        }
    }
    populate_flat_fields(&mut structs);

    let functions = ctx.extract_functions(image_base, abi);

    Ok(GroundTruthBinary {
        binary_path: binary_path.to_string(),
        format: "elf".to_string(),
        arch: arch.to_string(),
        abi: abi.to_string(),
        bitness,
        image_base,
        is_pie,
        structs,
        functions,
    })
}

fn attr_flag<'a>(
    entry: &gimli::DebuggingInformationEntry<'a, 'a, Reader<'a>, usize>,
    attr: gimli::DwAt,
) -> bool {
    matches!(
        entry.attr_value(attr).ok().flatten(),
        Some(AttributeValue::Flag(true))
    )
}

fn attr_string<'a>(
    dwarf: &Dwarf<Reader<'a>>,
    unit: &Unit<Reader<'a>, usize>,
    entry: &gimli::DebuggingInformationEntry<'a, 'a, Reader<'a>, usize>,
    attr: gimli::DwAt,
) -> Option<String> {
    let val = entry.attr_value(attr).ok()??;
    let slice = dwarf.attr_string(unit, val).ok()?;
    Some(slice.to_string_lossy().into_owned())
}

fn attr_u64<'a>(
    entry: &gimli::DebuggingInformationEntry<'a, 'a, Reader<'a>, usize>,
    attr: gimli::DwAt,
) -> Option<u64> {
    let val = entry.attr_value(attr).ok()??;
    match val {
        AttributeValue::Udata(u) => Some(u),
        AttributeValue::Data1(u) => Some(u as u64),
        AttributeValue::Data2(u) => Some(u as u64),
        AttributeValue::Data4(u) => Some(u as u64),
        AttributeValue::Data8(u) => Some(u),
        AttributeValue::Sdata(s) if s >= 0 => Some(s as u64),
        _ => None,
    }
}

fn attr_member_offset<'a>(
    entry: &gimli::DebuggingInformationEntry<'a, 'a, Reader<'a>, usize>,
    addr_size: u8,
) -> Option<u64> {
    let val = entry.attr_value(gimli::DW_AT_data_member_location).ok()??;
    match val {
        AttributeValue::Udata(u) => Some(u),
        AttributeValue::Data1(u) => Some(u as u64),
        AttributeValue::Data2(u) => Some(u as u64),
        AttributeValue::Data4(u) => Some(u as u64),
        AttributeValue::Data8(u) => Some(u),
        AttributeValue::Sdata(s) if s >= 0 => Some(s as u64),
        AttributeValue::Exprloc(expr) => eval_member_expr(expr, addr_size),
        _ => None,
    }
}

fn eval_member_expr<'a>(expr: gimli::Expression<Reader<'a>>, addr_size: u8) -> Option<u64> {
    let mut ops = expr.operations(gimli::Encoding {
        format: gimli::Format::Dwarf32,
        address_size: addr_size.max(4),
        version: 4,
    });
    while let Ok(Some(op)) = ops.next() {
        match op {
            Operation::PlusConstant { value } => return Some(value),
            Operation::UnsignedConstant { value } => return Some(value),
            _ => {}
        }
    }
    None
}

fn array_count<'a>(unit: &Unit<Reader<'a>, usize>, arr_off: UnitOffset<usize>) -> Option<u64> {
    let mut tree = unit.entries_tree(Some(arr_off)).ok()?;
    let root = tree.root().ok()?;
    let mut iter = root.children();
    let mut total = 1u64;
    let mut found = false;
    while let Ok(Some(child)) = iter.next() {
        let e = child.entry();
        if e.tag() != gimli::DW_TAG_subrange_type {
            continue;
        }
        if let Some(cnt) = attr_u64(e, gimli::DW_AT_count) {
            total = total.saturating_mul(cnt.max(1));
            found = true;
        } else if let Some(ub) = attr_u64(e, gimli::DW_AT_upper_bound) {
            total = total.saturating_mul(ub.saturating_add(1));
            found = true;
        }
    }
    if found { Some(total) } else { None }
}

pub(crate) fn demangle_symbol(sym: &str) -> Option<String> {
    if sym.starts_with("_R") {
        return rust_try_demangle(sym).ok().map(|d| d.to_string());
    }
    if sym.starts_with("_ZN") && sym.ends_with('E') && sym.len() > 20 {
        let tail = &sym[sym.len() - 18..];
        if tail.starts_with("17h") {
            if let Ok(d) = rust_try_demangle(sym) {
                return Some(d.to_string());
            }
        }
    }
    CppSymbol::new(sym)
        .ok()
        .map(|s| s.to_string())
        .or_else(|| rust_try_demangle(sym).ok().map(|d| d.to_string()))
}

pub(crate) fn normalize_dwarf_base_type(
    raw: &str,
    size: u64,
    encoding: Option<gimli::DwAte>,
    ptr_bytes: u64,
) -> String {
    let low = raw.trim().to_lowercase();
    if low == "bool" || low == "_bool" || encoding == Some(gimli::DW_ATE_boolean) {
        return "bool".to_string();
    }
    match low.as_str() {
        "u8" => return "uint8_t".to_string(),
        "u16" => return "uint16_t".to_string(),
        "u32" => return "uint32_t".to_string(),
        "u64" => return "uint64_t".to_string(),
        "usize" => return format!("uint{}_t", ptr_bytes * 8),
        "i8" => return "int8_t".to_string(),
        "i16" => return "int16_t".to_string(),
        "i32" => return "int32_t".to_string(),
        "i64" => return "int64_t".to_string(),
        "isize" => return format!("int{}_t", ptr_bytes * 8),
        "f32" => return "float".to_string(),
        "f64" => return "double".to_string(),
        _ => {}
    }
    if encoding == Some(gimli::DW_ATE_float) {
        return match size {
            4 => "float".to_string(),
            8 => "double".to_string(),
            _ => raw.to_string(),
        };
    }
    if low == "char" || low == "signed char" {
        return "char".to_string();
    }
    if low == "unsigned char" {
        return "uint8_t".to_string();
    }
    match encoding {
        Some(gimli::DW_ATE_unsigned | gimli::DW_ATE_unsigned_char) => match size {
            1 => "uint8_t".to_string(),
            2 => "uint16_t".to_string(),
            4 => "uint32_t".to_string(),
            8 => "uint64_t".to_string(),
            _ => raw.to_string(),
        },
        Some(gimli::DW_ATE_signed | gimli::DW_ATE_signed_char) => match size {
            1 => "int8_t".to_string(),
            2 => "int16_t".to_string(),
            4 => "int32_t".to_string(),
            8 => "int64_t".to_string(),
            _ => raw.to_string(),
        },
        _ => raw.to_string(),
    }
}
