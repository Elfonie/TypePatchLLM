"""Unit tests for eval.scorer ground-truth normalization, matching, and metrics."""

from __future__ import annotations

from eval.benchmark import compute_roundtrip_deref_metrics
from eval.calibrate import (
    classify_calibration_bucket,
    fit_field_correctness_probe,
    fit_multiarch_conformal,
    predict_field_prob,
    predict_multiarch_prob_and_gate,
    solve_conformal_tau_apply,
)
from eval.scorer import (
    aggregate_split_scores,
    align_params_to_gt,
    canonicalize_c_type,
    compute_selective_prediction_metrics,
    is_valid_c_type_syntax,
    match_bases_to_gt,
    score_benchmark_split,
    types_equivalent,
)
from serving.client import InferenceResult
from serving.schema import (
    AccessEntry,
    BinaryPatchPlan,
    FunctionInput,
    FunctionPatchRecord,
    FunctionSignature,
    GraphContext,
    NameEntry,
    ParamType,
    StitchedStruct,
    StructField,
    StructPatch,
    TypePatchOutput,
)


def test_c_type_syntax_and_abi_normalization() -> None:
    assert is_valid_c_type_syntax("float")
    assert is_valid_c_type_syntax("const b2Body*")
    assert is_valid_c_type_syntax("void**")
    assert not is_valid_c_type_syntax("(long) long")
    assert not is_valid_c_type_syntax("")

    # long is 64-bit on x64 SysV and 32-bit on x64 MSVC
    assert canonicalize_c_type("long", abi="sysv", bitness=64) == "int64_t"
    assert canonicalize_c_type("long", abi="msvc", bitness=64) == "int32_t"
    assert types_equivalent("f32", "float", abi="sysv", bitness=64)
    assert types_equivalent("XMLNode*", "tinyxml2::XMLNode*", abi="msvc", bitness=64)
    assert not types_equivalent("bool", "uint8_t", abi="sysv", bitness=64)


def test_sysv_param_reordering_and_base_matching() -> None:
    # In x64 SysV, C++ apply_damage(Player* p, float dmg) -> Ghidra (float param_1, long param_2)
    fn = FunctionInput(
        addr="0x1012e0",
        name="FUN_001012e0",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void FUN_001012e0(float param_1, long param_2);",
        code="void fn_1012e0(f32 p0, long p1) {}",
        params=["p0", "p1"],
        locals=[],
        accesses=[
            AccessEntry(base="p1", offset=0x14, size=4, raw_type="f32", mode="RW"),
            AccessEntry(base="p1", offset=0x1C, size=1, raw_type="u8", mode="W"),
        ],
        graph=GraphContext(strings=["player_death_sfx"]),
    )

    gt_structs = {
        "Player": {
            "name": "Player",
            "size": 40,
            "is_union": False,
            "has_vtable": False,
            "fields": [],
            "flat_fields": [
                {
                    "off": "0x14",
                    "offset": 0x14,
                    "sz": 4,
                    "kind": "data",
                    "ty": "float",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "health",
                },
                {
                    "off": "0x1c",
                    "offset": 0x1C,
                    "sz": 1,
                    "kind": "data",
                    "ty": "bool",
                    "ptr_to": None,
                    "arr": 1,
                    "name": "is_dead",
                },
                {
                    "off": "0x20",
                    "offset": 0x20,
                    "sz": 8,
                    "kind": "ptr",
                    "ty": "Inventory*",
                    "ptr_to": "Inventory",
                    "arr": 1,
                    "name": "inventory",
                },
            ],
        }
    }
    gt_fn = {
        "rva": "0x12e0",
        "demangled_name": "apply_damage(Player*, float)",
        "ret": "void",
        "cc": "__sysv",
        "has_this": False,
        "params": [
            {
                "index": 0,
                "name": "player",
                "ty": "Player*",
                "size": 8,
                "reg_class": "int",
                "is_ptr": True,
                "is_this": False,
                "points_to_struct": "Player",
            },
            {
                "index": 1,
                "name": "damage",
                "ty": "float",
                "size": 4,
                "reg_class": "float",
                "is_ptr": False,
                "is_this": False,
                "points_to_struct": None,
            },
        ],
    }

    matches = match_bases_to_gt(fn, gt_fn, gt_structs)
    assert "p1" in matches
    assert matches["p1"][1]["name"] == "Player"

    pairs = align_params_to_gt(fn, gt_fn, matches)
    pair_map = {g: gp["name"] for g, gp in pairs}
    assert pair_map == {"p0": "damage", "p1": "player"}


def test_score_benchmark_split_and_ece() -> None:
    fn1 = FunctionInput(
        addr="0x101000",
        name="FUN_00101000",
        arch="x64",
        abi="sysv",
        bitness=64,
        raw_signature="void FUN_00101000(long param_1);",
        code="void fn_101000(long p0) {}",
        params=["p0"],
        locals=[],
        accesses=[
            AccessEntry(base="p0", offset=0x0, size=8, raw_type="u64", mode="R"),
            AccessEntry(base="p0", offset=0x8, size=4, raw_type="f32", mode="RW"),
        ],
        graph=GraphContext(strings=["entity_tick"]),
    )
    gt_payload = {
        "arch": "x64",
        "abi": "sysv",
        "bitness": 64,
        "structs": {
            "Entity": {
                "name": "Entity",
                "size": 16,
                "fields": [],
                "flat_fields": [
                    {
                        "off": "0x0",
                        "offset": 0,
                        "sz": 8,
                        "kind": "vtbl",
                        "ty": "void**",
                        "ptr_to": None,
                        "arr": 1,
                        "name": "vptr",
                    },
                    {
                        "off": "0x8",
                        "offset": 8,
                        "sz": 4,
                        "kind": "data",
                        "ty": "float",
                        "ptr_to": None,
                        "arr": 1,
                        "name": "armor",
                    },
                ],
            }
        },
        "functions": [
            {
                "rva": "0x1000",
                "demangled_name": "Entity::tick()",
                "ret": "void",
                "cc": "__sysv",
                "has_this": True,
                "params": [
                    {
                        "index": 0,
                        "name": "this",
                        "ty": "Entity*",
                        "size": 8,
                        "reg_class": "int",
                        "is_ptr": True,
                        "is_this": True,
                        "points_to_struct": "Entity",
                    },
                ],
            }
        ],
    }

    perfect_patch = TypePatchOutput(
        sig=FunctionSignature(
            ret="void",
            cc="__sysv",
            has_this=True,
            params=[ParamType(id="p0", ty="Entity*")],
        ),
        locals=[],
        structs=[
            StructPatch(
                base="p0",
                name="Entity",
                fields=[
                    StructField(off="0x0", sz=8, kind="vtbl", ty="void**", ptr_to=None, arr=1),
                    StructField(off="0x8", sz=4, kind="data", ty="float", ptr_to=None, arr=1),
                ],
            )
        ],
        names=[NameEntry(id="fn", name="entity_tick")],
    )
    res = InferenceResult(patch=perfect_patch, raw_json="{}", mean_logprob=0.0, latency_s=0.5)
    sc = score_benchmark_split(
        functions=[fn1],
        results_by_addr={fn1.addr: res},
        gt_payload=gt_payload,
        rva_map={"0x101000": "0x1000"},
    )
    assert sc["clean_apply_rate"] == 1.0
    assert sc["offset_f1"] == 1.0
    assert sc["kind_acc_all"] == 1.0
    assert sc["vtbl_recall"] == 1.0
    assert sc["sig_exact_acc"] == 1.0
    assert sc["ece_10bin"] == 0.0

    agg = aggregate_split_scores({"s1": sc})
    assert agg["offset_f1"] == 1.0


def test_stitcher_merge_prf1_and_roundtrip_deref_metrics() -> None:
    def _mk_fn(addr: str, ptr_base: str = "p0") -> FunctionInput:
        return FunctionInput(
            addr=addr,
            name=f"FUN_{addr[2:]}",
            arch="x64",
            abi="sysv",
            bitness=64,
            raw_signature="void fn(long p0);",
            code="void fn(long p0) { *(int *)(p0 + 0x4) = 1; }",
            params=[ptr_base],
            locals=[],
            accesses=[AccessEntry(base=ptr_base, offset=0x4, size=4, raw_type="i32", mode="W")],
        )

    fn1 = _mk_fn("0x101000")
    fn2 = _mk_fn("0x101040")
    fn3 = _mk_fn("0x101080")
    gt_payload = {
        "arch": "x64",
        "abi": "sysv",
        "bitness": 64,
        "structs": {
            "Alpha": {
                "name": "Alpha",
                "size": 16,
                "fields": [],
                "flat_fields": [
                    {
                        "off": "0x4",
                        "offset": 4,
                        "sz": 4,
                        "kind": "data",
                        "ty": "int32_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                ],
            },
            "Beta": {
                "name": "Beta",
                "size": 16,
                "fields": [],
                "flat_fields": [
                    {
                        "off": "0x4",
                        "offset": 4,
                        "sz": 4,
                        "kind": "data",
                        "ty": "int32_t",
                        "ptr_to": None,
                        "arr": 1,
                    }
                ],
            },
        },
        "functions": [
            {
                "rva": "0x1000",
                "demangled_name": "a1(Alpha*)",
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [
                    {
                        "index": 0,
                        "name": "a",
                        "ty": "Alpha*",
                        "size": 8,
                        "reg_class": "int",
                        "is_ptr": True,
                        "is_this": False,
                        "points_to_struct": "Alpha",
                    }
                ],
            },
            {
                "rva": "0x1040",
                "demangled_name": "a2(Alpha*)",
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [
                    {
                        "index": 0,
                        "name": "a",
                        "ty": "Alpha*",
                        "size": 8,
                        "reg_class": "int",
                        "is_ptr": True,
                        "is_this": False,
                        "points_to_struct": "Alpha",
                    }
                ],
            },
            {
                "rva": "0x1080",
                "demangled_name": "b1(Beta*)",
                "ret": "void",
                "cc": "__sysv",
                "has_this": False,
                "params": [
                    {
                        "index": 0,
                        "name": "b",
                        "ty": "Beta*",
                        "size": 8,
                        "reg_class": "int",
                        "is_ptr": True,
                        "is_this": False,
                        "points_to_struct": "Beta",
                    }
                ],
            },
        ],
    }

    def _mk_res(st_name: str) -> InferenceResult:
        patch = TypePatchOutput(
            sig=FunctionSignature(
                ret="void",
                cc="__sysv",
                has_this=False,
                params=[ParamType(id="p0", ty=f"{st_name}*")],
            ),
            locals=[],
            structs=[
                StructPatch(
                    base="p0",
                    name=st_name,
                    fields=[
                        StructField(off="0x4", sz=4, kind="data", ty="int32_t", ptr_to=None, arr=1)
                    ],
                )
            ],
            names=[],
        )
        return InferenceResult(patch=patch, raw_json="{}", mean_logprob=0.0, latency_s=0.1)

    results = {fn1.addr: _mk_res("Alpha"), fn2.addr: _mk_res("Alpha"), fn3.addr: _mk_res("Beta")}
    # Over-merge fn1(Alpha)+fn3(Beta) -> cluster 0, fn2(Alpha) -> cluster 1 => TP=0, FP=1, FN=1
    plan = BinaryPatchPlan(
        arch="x64",
        abi="sysv",
        bitness=64,
        structs=[
            StitchedStruct(
                name="Cluster0", size=16, fields=[], source_bases=["0x101000:p0", "0x101080:p0"]
            ),
            StitchedStruct(name="Cluster1", size=16, fields=[], source_bases=["0x101040:p0"]),
        ],
        functions={
            addr: FunctionPatchRecord(addr=addr, orig_name="fn", patch=res.patch)
            for addr, res in results.items()
        },
    )
    sc = score_benchmark_split(
        functions=[fn1, fn2, fn3],
        results_by_addr=results,
        gt_payload=gt_payload,
        plan=plan,
        rva_map={"0x101000": "0x1000", "0x101040": "0x1040", "0x101080": "0x1080"},
    )
    assert sc["stitch_merge_tp"] == 0
    assert sc["stitch_merge_fp"] == 1
    assert sc["stitch_merge_fn"] == 1
    assert sc["stitch_merge_precision"] == 0.0
    assert sc["stitch_merge_recall"] == 0.0

    # Exact clustering -> TP=1, FP=0, FN=0 => P=R=F1=1.0
    plan_exact = BinaryPatchPlan(
        arch="x64",
        abi="sysv",
        bitness=64,
        structs=[
            StitchedStruct(
                name="Alpha", size=16, fields=[], source_bases=["0x101000:p0", "0x101040:p0"]
            ),
            StitchedStruct(name="Beta", size=16, fields=[], source_bases=["0x101080:p0"]),
        ],
        functions=plan.functions,
    )
    sc_ok = score_benchmark_split(
        functions=[fn1, fn2, fn3],
        results_by_addr=results,
        gt_payload=gt_payload,
        plan=plan_exact,
        rva_map={"0x101000": "0x1000", "0x101040": "0x1040", "0x101080": "0x1080"},
    )
    assert sc_ok["stitch_merge_precision"] == 1.0
    assert sc_ok["stitch_merge_recall"] == 1.0
    assert sc_ok["stitch_merge_f1"] == 1.0

    extracted_rt = {
        "functions": [
            {"addr": "0x101000", "before_c": "*(int *)(p0 + 0x4) = *(int *)(p0 + 0x8);"},
            {"addr": "0x101040", "before_c": "*(float *)(p0 + 0xc) = 1.0f;"},
        ]
    }
    after_rt = {
        "after_c": {
            "0x101000": "p0->field_0x4 = p0->field_0x8;",
            "0x101040": "*(float *)(p0 + 0xc) = 1.0f;",
        },
        "stats": {"applied_structs": 2, "applied_vars": 4},
    }
    rt = compute_roundtrip_deref_metrics(extracted_rt, after_rt)
    assert rt["roundtrip_before_raw_derefs"] == 3
    assert rt["roundtrip_after_raw_derefs"] == 1
    assert rt["raw_deref_elimination_rate"] == 0.6667

    agg = aggregate_split_scores({"s1": sc_ok})
    assert agg["stitch_merge_precision"] == 1.0
    assert agg["stitch_merge_recall"] == 1.0
    assert agg["stitch_merge_f1"] == 1.0


def test_selective_metrics_field_probe_and_conformal_gating() -> None:
    sel = compute_selective_prediction_metrics(
        confidences=[0.95, 0.85, 0.40, 0.15],
        accuracies=[1.0, 1.0, 0.0, 0.0],
    )
    assert abs(sel["aurc"] - 0.2083) < 1e-4
    assert sel["e_aurc"] == 0.0
    assert sel["prec_at_50"] == 1.0
    assert sel["prec_at_70"] == 0.6667
    assert sel["prec_at_80"] == 0.5

    # Synthetic 150-field validation set: observable + high-logprob fields are reliable (~99%),
    # unobservable ptr guesses + negative logprobs fail -> probe + Split-Conformal hits >= 95% prec.
    rows = []
    for i in range(150):
        good = i < 90
        rows.append(
            {
                "pred_kind": "ptr" if good else "ptr",
                "field_mean_logprob": -0.05 if good else -1.8,
                "field_min_margin": 3.0 if good else 0.1,
                "has_deref_chain": good,
                "has_vtable_call": False,
                "has_float_op": False,
                "aligned_offset": True,
                "has_string_or_api_clue": good,
                "base_access_count": 4 if good else 1,
                "correct": 1 if good else 0,
            }
        )
    probe = fit_field_correctness_probe(rows)
    assert "is_vtbl_or_anon_ptr" in probe["feature_names"]
    assert "has_interproc_support" in probe["feature_names"]
    assert all(w >= 0.0 for w in probe["weights"])
    probs = [predict_field_prob(r, probe) for r in rows]
    labels = [int(r["correct"]) for r in rows]
    assert probs[0] > 0.85 and probs[-1] < 0.25

    gate = solve_conformal_tau_apply(probs, labels, target_precision=0.95, alpha=0.05)
    assert gate["guarantee_met"] is True
    assert gate["val_precision"] >= 0.95
    assert gate["val_coverage"] >= 0.55


def test_multiarch_conformal_buckets_and_bundle() -> None:
    assert classify_calibration_bucket("box2d_arm64_elf_o2") == "arm64"
    assert classify_calibration_bucket("lua_arm32_elf_o2") == "arm32"
    assert classify_calibration_bucket("tinyxml2_msvc_x86_o2") == "x86_32"
    assert classify_calibration_bucket("rust_miniz_oxide_x64_msvc_o2") == "rust"
    assert classify_calibration_bucket("pugixml_x64_sysv") == "x64"

    good_row = {
        "pred_kind": "ptr",
        "pred_ty": "void*",
        "field_mean_logprob": -0.04,
        "field_min_margin": 4.0,
        "has_deref_chain": True,
        "has_interproc_support": True,
        "correct": 1,
    }
    bad_row = {
        "pred_kind": "ptr",
        "pred_ty": "char*",
        "field_mean_logprob": -1.5,
        "field_min_margin": 0.1,
        "has_deref_chain": False,
        "has_interproc_support": False,
        "correct": 0,
    }
    split_rows = {
        "calib_pugixml_x64_msvc": [good_row] * 80 + [bad_row] * 10,
        "calib_arm64": [good_row] * 80 + [bad_row] * 10,
        "calib_rust": [good_row] * 80 + [bad_row] * 10,
    }
    bundle = fit_multiarch_conformal(split_rows, target_precision=0.95, alpha=0.05)
    assert bundle["unified"]["split_conformal"]["guarantee_met"] is True
    assert bundle["per_regime"]["arm64"]["split_conformal"]["guarantee_met"] is True
    p, tau, acc = predict_multiarch_prob_and_gate(good_row, "box2d_arm64_elf_o2", bundle)
    assert p >= tau and acc is True
