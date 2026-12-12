"""Tests for RecStruct Stack-Driven Union-Find struct stitching."""

from __future__ import annotations

from serving.client import InferenceResult
from serving.schema import (
    AccessEntry,
    CallerBinding,
    FunctionInput,
    FunctionSignature,
    GraphContext,
    ParamType,
    StructField,
    StructPatch,
    TypePatchOutput,
    validate_patch,
)
from stitcher.union_find import stitch_binary


def _make_fn(
    addr: str,
    params: list[str],
    accesses: list[AccessEntry],
    code: str = "void fn() {}",
    bindings: list[CallerBinding] | None = None,
) -> FunctionInput:
    return FunctionInput(
        addr=addr,
        name=f"FUN_{addr[2:]}",
        arch="x64",
        abi="sysv",
        bitness=64,
        code=code,
        params=params,
        locals=[],
        accesses=accesses,
        graph=GraphContext(caller_bindings=bindings or []),
    )


def _res(patch: TypePatchOutput) -> InferenceResult:
    return InferenceResult(patch=patch, raw_json=patch.model_dump_json(), latency_s=0.01)


def test_cross_function_caller_binding_merge() -> None:
    f_main = _make_fn(
        addr="0x1000",
        params=["p0"],
        accesses=[],
        bindings=[
            CallerBinding(caller="0x1000", callee="0x2000", src_var="p0", dst_param="p0"),
            CallerBinding(caller="0x1000", callee="0x3000", src_var="p0", dst_param="p0"),
        ],
    )
    f_dmg = _make_fn(
        addr="0x2000",
        params=["p0"],
        accesses=[
            AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p0", offset=0x20, size=1, raw_type="u8", mode="W"),
        ],
    )
    f_heal = _make_fn(
        addr="0x3000",
        params=["p0"],
        accesses=[
            AccessEntry(base="p0", offset=0x18, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p0", offset=0x24, size=4, raw_type="f32", mode="R"),
        ],
    )

    results = {
        "0x1000": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=False,
                    params=[ParamType(id="p0", ty="uint64_t")],
                ),
            )
        ),
        "0x2000": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Player*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Player",
                        fields=[
                            StructField(off="0x18", sz=4, kind="data", ty="float"),
                            StructField(off="0x20", sz=1, kind="data", ty="bool"),
                        ],
                    )
                ],
            )
        ),
        "0x3000": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="unknown*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="unknown",
                        fields=[
                            StructField(off="0x18", sz=4, kind="data", ty="float"),
                            StructField(off="0x24", sz=4, kind="data", ty="float"),
                        ],
                    )
                ],
            )
        ),
    }

    plan = stitch_binary([f_main, f_dmg, f_heal], results, arch="x64", abi="sysv", bitness=64)
    assert len(plan.structs) == 1
    st = plan.structs[0]
    assert st.name == "Player"
    assert [f.off for f in st.fields] == ["0x18", "0x20", "0x24"]
    assert plan.functions["0x1000"].patch.sig.params[0].ty == "Player*"
    assert plan.functions["0x3000"].patch.sig.params[0].ty == "Player*"


def test_transitive_link_dref_propagation() -> None:
    # 0x10 passes p0 to 0x20; both point at +0x28 to Inventory vs Bag -> merges Inventory+Bag,
    # which in turn point at +0x8 to Weapon vs Armament -> merges Weapon+Armament!
    fns = [
        _make_fn(
            "0x10",
            ["p0"],
            [AccessEntry(base="p0", offset=0x28, size=8, raw_type="ptr", mode="R")],
            bindings=[CallerBinding(caller="0x10", callee="0x20", src_var="p0", dst_param="p0")],
        ),
        _make_fn(
            "0x20", ["p0"], [AccessEntry(base="p0", offset=0x28, size=8, raw_type="ptr", mode="R")]
        ),
        _make_fn(
            "0x30",
            ["p0"],
            [
                AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="R"),
                AccessEntry(base="p0", offset=0x8, size=8, raw_type="ptr", mode="R"),
            ],
        ),
        _make_fn(
            "0x40",
            ["p0"],
            [
                AccessEntry(base="p0", offset=0x8, size=8, raw_type="ptr", mode="R"),
                AccessEntry(base="p0", offset=0x10, size=4, raw_type="u32", mode="W"),
            ],
        ),
        _make_fn(
            "0x50", ["p0"], [AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="R")]
        ),
        _make_fn(
            "0x60", ["p0"], [AccessEntry(base="p0", offset=0x4, size=4, raw_type="f32", mode="R")]
        ),
    ]
    results = {
        "0x10": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Player*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Player",
                        fields=[
                            StructField(
                                off="0x28", sz=8, kind="ptr", ty="Inventory*", ptr_to="Inventory"
                            )
                        ],
                    )
                ],
            )
        ),
        "0x20": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Player*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Player",
                        fields=[StructField(off="0x28", sz=8, kind="ptr", ty="Bag*", ptr_to="Bag")],
                    )
                ],
            )
        ),
        "0x30": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Inventory*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Inventory",
                        fields=[
                            StructField(off="0x0", sz=4, kind="data", ty="uint32_t"),
                            StructField(off="0x8", sz=8, kind="ptr", ty="Weapon*", ptr_to="Weapon"),
                        ],
                    )
                ],
            )
        ),
        "0x40": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void", cc="__sysv", has_this=True, params=[ParamType(id="p0", ty="Bag*")]
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Bag",
                        fields=[
                            StructField(
                                off="0x8", sz=8, kind="ptr", ty="Armament*", ptr_to="Armament"
                            ),
                            StructField(off="0x10", sz=4, kind="data", ty="uint32_t"),
                        ],
                    )
                ],
            )
        ),
        "0x50": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Weapon*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Weapon",
                        fields=[StructField(off="0x0", sz=4, kind="data", ty="uint32_t")],
                    )
                ],
            )
        ),
        "0x60": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Armament*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Armament",
                        fields=[StructField(off="0x4", sz=4, kind="data", ty="float")],
                    )
                ],
            )
        ),
    }

    plan = stitch_binary(fns, results, arch="x64", abi="sysv", bitness=64)
    # 6 function patches collapse to 3 stitched structs: Player, Inventory/Bag, Weapon/Armament.
    assert len(plan.structs) == 3
    by_size_and_offs = {tuple(f.off for f in s.fields): s for s in plan.structs}
    inv = by_size_and_offs[("0x0", "0x8", "0x10")]
    weap = by_size_and_offs[("0x0", "0x4")]
    assert inv.fields[1].ptr_to == weap.name


def test_recursive_linked_list_terminates_cleanly() -> None:
    fn = _make_fn(
        "0x100",
        ["p0"],
        [
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="ptr", mode="R"),
            AccessEntry(base="p0", offset=0x8, size=4, raw_type="i32", mode="RW"),
        ],
    )
    res = {
        "0x100": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void", cc="__sysv", has_this=True, params=[ParamType(id="p0", ty="Node*")]
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Node",
                        fields=[
                            StructField(off="0x0", sz=8, kind="ptr", ty="Node*", ptr_to="Node"),
                            StructField(off="0x8", sz=4, kind="data", ty="int32_t"),
                        ],
                    )
                ],
            )
        )
    }
    plan = stitch_binary([fn], res, arch="x64", abi="sysv", bitness=64)
    assert len(plan.structs) == 1
    assert plan.structs[0].name == "Node"
    assert plan.structs[0].fields[0].ptr_to == "Node"
    assert plan.structs[0].fields[0].ty == "Node*"


def test_overlap_conflict_resolution_and_unknown_isolation() -> None:
    fn1 = _make_fn(
        "0x200",
        ["p0"],
        [
            AccessEntry(base="p0", offset=0x10, size=8, raw_type="ptr", mode="R"),
            AccessEntry(base="p0", offset=0x14, size=4, raw_type="u32", mode="R"),
        ],
    )
    fn2 = _make_fn(
        "0x300",
        ["p0"],
        [AccessEntry(base="p0", offset=0x0, size=4, raw_type="u32", mode="R")],
    )
    res = {
        "0x200": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="unknown*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="unknown",
                        fields=[
                            StructField(
                                off="0x10", sz=8, kind="ptr", ty="Target*", ptr_to="Target"
                            ),
                            StructField(off="0x14", sz=4, kind="data", ty="uint32_t"),
                        ],
                    )
                ],
            )
        ),
        "0x300": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="unknown*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="unknown",
                        fields=[StructField(off="0x0", sz=4, kind="data", ty="uint32_t")],
                    )
                ],
            )
        ),
    }
    plan = stitch_binary([fn1, fn2], res, arch="x64", abi="sysv", bitness=64)
    # Two unrelated "unknown" structs must stay isolated as AutoStruct_001 and AutoStruct_002!
    assert len(plan.structs) == 2
    assert {s.name for s in plan.structs} == {"AutoStruct_001", "AutoStruct_002"}

    # Overlapping 0x10 (8B ptr) and 0x14 (4B data) must resolve cleanly with conflict recorded.
    st1 = next(s for s in plan.structs if s.name == "AutoStruct_001")
    assert [f.off for f in st1.fields] == ["0x10"]
    assert len(st1.conflicts) == 1
    assert len(plan.diagnostics["conflicts"]) == 1


def test_same_name_unrelated_structs_do_not_merge_by_default() -> None:
    fn1 = _make_fn(
        "0x400",
        ["p0"],
        [AccessEntry(base="p0", offset=0x0, size=8, raw_type="ptr", mode="R")],
    )
    fn2 = _make_fn(
        "0x500",
        ["p0"],
        [
            AccessEntry(base="p0", offset=0x4, size=4, raw_type="u32", mode="RW"),
            AccessEntry(base="p0", offset=0x20, size=8, raw_type="ptr", mode="R"),
        ],
    )
    res = {
        "0x400": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Holder*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Holder",
                        fields=[StructField(off="0x0", sz=8, kind="vtbl", ty="void**")],
                    )
                ],
            )
        ),
        "0x500": _res(
            TypePatchOutput(
                sig=FunctionSignature(
                    ret="void",
                    cc="__sysv",
                    has_this=True,
                    params=[ParamType(id="p0", ty="Holder*")],
                ),
                structs=[
                    StructPatch(
                        base="p0",
                        name="Holder",
                        fields=[
                            StructField(off="0x4", sz=4, kind="data", ty="uint32_t"),
                            StructField(off="0x20", sz=8, kind="data", ty="uint64_t"),
                        ],
                    )
                ],
            )
        ),
    }

    plan = stitch_binary([fn1, fn2], res, arch="x64", abi="sysv", bitness=64)
    # Without a caller_binding or LinkDref edge, same-named structs stay isolated with 0 conflicts.
    assert len(plan.structs) == 2
    assert {s.name for s in plan.structs} == {"Holder", "Holder_2"}
    assert plan.diagnostics["conflicts"] == []


def test_o2_observed_overlap_prefers_aligned_field_in_stitcher() -> None:
    fn = _make_fn(
        "0x600",
        ["p0"],
        [
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x1, size=4, raw_type="u32", mode="R"),
        ],
    )
    patch = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=True,
            params=[ParamType(id="p0", ty="Packet*")],
        ),
        structs=[
            StructPatch(
                base="p0",
                name="Packet",
                fields=[
                    StructField(off="0x0", sz=8, kind="data", ty="uint64_t"),
                    StructField(off="0x1", sz=4, kind="data", ty="uint32_t"),
                ],
            )
        ],
    )
    assert validate_patch(fn, patch) == []
    plan = stitch_binary([fn], {"0x600": _res(patch)}, arch="x64", abi="sysv", bitness=64)
    assert len(plan.structs) == 1
    st = plan.structs[0]
    assert [f.off for f in st.fields] == ["0x0"]
    assert len(st.conflicts) == 1
