"""Unit tests for Pass-2 interprocedural & stitcher-to-function propagation."""

from __future__ import annotations

from serving.client import InferenceResult
from serving.daemon import analyze_extracted_payload
from serving.schema import (
    AccessEntry,
    FunctionInput,
    FunctionSignature,
    LocalType,
    ParamType,
    StructField,
    StructPatch,
    TypePatchOutput,
)
from stitcher.interprocedural import propagate_interprocedural
from stitcher.union_find import stitch_binary


def _fn(
    addr: str,
    name: str,
    code: str,
    params: list[str],
    locals_: list[str],
    accesses: list[AccessEntry],
) -> FunctionInput:
    return FunctionInput(
        addr=addr,
        name=name,
        arch="x86_64",
        abi="sysv",
        bitness=64,
        code=code,
        params=params,
        locals=locals_,
        accesses=accesses,
    )


def _res(patch: TypePatchOutput) -> InferenceResult:
    return InferenceResult(patch=patch, raw_json=patch.model_dump_json(), mean_logprob=-0.02)


def test_pass2_promotes_dereferenced_field_arg_and_rejects_addressof() -> None:
    # Caller loads *(p0 + 0x10) into v0 and passes v0 to callee FUN_2000 (deref -> pointer),
    # while passing (p0 + 0x20) (address-of embedded sub-field) to FUN_3000 (must stay data!).
    caller = _fn(
        "0x1000",
        "FUN_1000",
        (
            "void FUN_1000(long long *p0) {\n"
            "  long long v0 = *(long long *)(p0 + 0x10);\n"
            "  FUN_2000(v0);\n"
            "  FUN_3000(p0 + 0x20);\n"
            "}\n"
        ),
        params=["p0"],
        locals_=["v0"],
        accesses=[
            AccessEntry(base="p0", offset=0x10, size=8, mode="R", raw_type="long long"),
            AccessEntry(base="p0", offset=0x20, size=8, mode="R", raw_type="long long"),
        ],
    )
    callee_ptr = _fn(
        "0x2000",
        "FUN_2000",
        "float FUN_2000(long long *p0) { return *(float *)(p0 + 0x4); }\n",
        params=["p0"],
        locals_=[],
        accesses=[AccessEntry(base="p0", offset=0x4, size=4, mode="R", raw_type="float")],
    )
    callee_sub = _fn(
        "0x3000",
        "FUN_3000",
        "int FUN_3000(long long *p0) { return *(int *)p0; }\n",
        params=["p0"],
        locals_=[],
        accesses=[AccessEntry(base="p0", offset=0x0, size=4, mode="R", raw_type="int")],
    )

    # Pass-1 abstained on p0+0x10 and p0+0x20 in caller.
    r_caller = _res(
        TypePatchOutput(
            sig=FunctionSignature(
                ret="void",
                cc="sysv",
                has_this=False,
                params=[ParamType(id="p0", ty="AutoStruct_A*")],
            ),
            locals=[LocalType(id="v0", ty="uint64_t")],
            structs=[
                StructPatch(
                    base="p0",
                    name="AutoStruct_A",
                    fields=[
                        StructField(off="0x10", sz=8, kind="data", ty="uint64_t"),
                        StructField(off="0x20", sz=8, kind="data", ty="uint64_t"),
                    ],
                )
            ],
            names=[],
        )
    )
    r_callee_ptr = _res(
        TypePatchOutput(
            sig=FunctionSignature(
                ret="float",
                cc="sysv",
                has_this=False,
                params=[ParamType(id="p0", ty="ChildObj*")],
            ),
            locals=[],
            structs=[
                StructPatch(
                    base="p0",
                    name="ChildObj",
                    fields=[StructField(off="0x4", sz=4, kind="data", ty="float")],
                )
            ],
            names=[],
        )
    )
    r_callee_sub = _res(
        TypePatchOutput(
            sig=FunctionSignature(
                ret="int32_t",
                cc="sysv",
                has_this=False,
                params=[ParamType(id="p0", ty="SubObj*")],
            ),
            locals=[],
            structs=[
                StructPatch(
                    base="p0",
                    name="SubObj",
                    fields=[StructField(off="0x0", sz=4, kind="data", ty="int32_t")],
                )
            ],
            names=[],
        )
    )

    results = {"0x1000": r_caller, "0x2000": r_callee_ptr, "0x3000": r_callee_sub}
    plan1 = stitch_binary(
        functions=[caller, callee_ptr, callee_sub],
        results=results,
        arch="x86_64",
        abi="sysv",
        bitness=64,
    )
    plan2, updated = propagate_interprocedural(
        functions=[caller, callee_ptr, callee_sub],
        results_by_addr=results,
        plan=plan1,
        arch="x86_64",
        abi="sysv",
        bitness=64,
    )

    c_fields = {f.off: f for f in updated["0x1000"].patch.structs[0].fields}
    assert c_fields["0x10"].kind == "ptr"
    assert c_fields["0x10"].ptr_to == "ChildObj"
    assert c_fields["0x10"].ty == "ChildObj*"
    assert c_fields["0x20"].kind == "data"  # address-of must NOT become ptr!
    assert "p0:0x10" in updated["0x1000"].propagated_fields
    assert plan2.diagnostics["pass2_promoted_ptrs"] >= 1


def test_pass2_bidirectional_param_return_and_stitcher_consensus() -> None:
    fn_caller = _fn(
        "0x4000",
        "FUN_4000",
        "void FUN_4000(long p0, long p1) { long v0 = FUN_5000(p0, p1); }\n",
        params=["p0", "p1"],
        locals_=["v0"],
        accesses=[AccessEntry(base="p0", offset=0x0, size=8, mode="R", raw_type="long")],
    )
    fn_callee = _fn(
        "0x5000",
        "FUN_5000",
        "long FUN_5000(long p0, char *p1) { return *(long *)p0; }\n",
        params=["p0", "p1"],
        locals_=[],
        accesses=[AccessEntry(base="p0", offset=0x0, size=8, mode="R", raw_type="long")],
    )

    r_caller = _res(
        TypePatchOutput(
            sig=FunctionSignature(
                ret="void",
                cc="sysv",
                has_this=False,
                params=[ParamType(id="p0", ty="Widget*"), ParamType(id="p1", ty="uint64_t")],
            ),
            locals=[LocalType(id="v0", ty="uint64_t")],
            structs=[
                StructPatch(
                    base="p0",
                    name="Widget",
                    fields=[StructField(off="0x0", sz=8, kind="vtbl", ty="void**")],
                )
            ],
            names=[],
        )
    )
    # Callee shares Widget via stitched caller_binding, but Pass-1 abstained on p0+0x0 as uint64_t
    # and had weak return type + specific p1=char* to propagate back to caller p1!
    r_callee = _res(
        TypePatchOutput(
            sig=FunctionSignature(
                ret="char*",
                cc="sysv",
                has_this=False,
                params=[ParamType(id="p0", ty="uint64_t"), ParamType(id="p1", ty="char*")],
            ),
            locals=[],
            structs=[
                StructPatch(
                    base="p0",
                    name="unknown",
                    fields=[StructField(off="0x0", sz=8, kind="data", ty="uint64_t")],
                )
            ],
            names=[],
        )
    )
    results = {"0x4000": r_caller, "0x5000": r_callee}
    plan1 = stitch_binary(
        functions=[fn_caller, fn_callee],
        results=results,
        arch="x86_64",
        abi="sysv",
        bitness=64,
    )
    plan2, updated = propagate_interprocedural(
        functions=[fn_caller, fn_callee],
        results_by_addr=results,
        plan=plan1,
        arch="x86_64",
        abi="sysv",
        bitness=64,
    )

    # Callee p0+0x0 promoted from data->vtbl via stitched consensus; callee p0 upgraded to Widget*;
    # caller p1 upgraded to char*; caller v0 upgraded from return type char*.
    callee_f0 = updated["0x5000"].patch.structs[0].fields[0]
    assert callee_f0.kind == "vtbl" and callee_f0.ty == "void**"
    assert updated["0x5000"].patch.sig.params[0].ty == "Widget*"
    assert updated["0x4000"].patch.sig.params[1].ty == "char*"
    assert updated["0x4000"].patch.locals[0].ty == "char*"
    assert "p0:0x0" in updated["0x5000"].propagated_fields
    assert plan2.diagnostics["pass2_promoted_vtbls"] == 1


def test_analyze_extracted_payload_two_pass_toggle() -> None:
    class _FakeBackend:
        def __init__(self, patches: dict[str, TypePatchOutput]) -> None:
            self.patches = patches

        def infer_one(self, fn: FunctionInput) -> InferenceResult:
            return _res(self.patches[fn.addr])

        def infer_batch(
            self, fns: list[FunctionInput], max_workers: int = 8
        ) -> list[InferenceResult]:
            return [self.infer_one(fn) for fn in fns]

        def run_canary(self) -> dict[str, object]:
            return {"ok": True}

    fn1 = _fn(
        "0x10",
        "FUN_10",
        "void FUN_10(long p0) { long v0 = *(long *)(p0 + 0x8); FUN_20(v0); }",
        ["p0"],
        ["v0"],
        [AccessEntry(base="p0", offset=0x8, size=8, mode="R", raw_type="long")],
    )
    fn2 = _fn(
        "0x20",
        "FUN_20",
        "int FUN_20(long p0) { return *(int *)p0; }",
        ["p0"],
        [],
        [AccessEntry(base="p0", offset=0x0, size=4, mode="R", raw_type="int")],
    )
    patches = {
        "0x10": TypePatchOutput(
            sig=FunctionSignature(
                ret="void", cc="sysv", has_this=False, params=[ParamType(id="p0", ty="A*")]
            ),
            locals=[LocalType(id="v0", ty="uint64_t")],
            structs=[
                StructPatch(
                    base="p0",
                    name="A",
                    fields=[StructField(off="0x8", sz=8, kind="data", ty="uint64_t")],
                )
            ],
            names=[],
        ),
        "0x20": TypePatchOutput(
            sig=FunctionSignature(
                ret="int32_t", cc="sysv", has_this=False, params=[ParamType(id="p0", ty="B*")]
            ),
            locals=[],
            structs=[
                StructPatch(
                    base="p0",
                    name="B",
                    fields=[StructField(off="0x0", sz=4, kind="data", ty="int32_t")],
                )
            ],
            names=[],
        ),
    }
    payload = {
        "arch": "x86_64",
        "abi": "sysv",
        "bitness": 64,
        "functions": [fn1.model_dump(by_alias=True), fn2.model_dump(by_alias=True)],
    }
    plan_off, res_off = analyze_extracted_payload(payload, _FakeBackend(patches), two_pass=False)
    plan_on, res_on = analyze_extracted_payload(payload, _FakeBackend(patches), two_pass=True)
    assert res_off["0x10"].patch.structs[0].fields[0].kind == "data"
    assert res_on["0x10"].patch.structs[0].fields[0].kind == "ptr"
    assert "pass2_promoted_ptrs" not in plan_off.diagnostics
    assert plan_on.diagnostics["pass2_promoted_ptrs"] == 1
