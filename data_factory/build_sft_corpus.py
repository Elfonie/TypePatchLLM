"""Build repo-disjoint ELF + PE SFT corpus across -O1/-O2/-O3 using Ghidra + Rust oracle."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data_factory.build_benchmark import (
    ORACLE_BIN,
    _to_wsl_path,
    run_oracle,
    strip_pe_debug_directory,
)
from serving.cli import _default_scripts_dir, _find_analyze_headless, _ghidra_env

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CORPUS_SRC_DIR = TOOLS_DIR / "corpus_src"
CORPUS_BUILD_DIR = TOOLS_DIR / "corpus_build"

EXCLUDED_BENCHMARK_REPOS = {"box2d", "tinyxml2"}
FORBIDDEN_SEED_SUBSTRINGS = (
    "box2d",
    "b2world",
    "b2body",
    "b2fixture",
    "tinyxml2",
    "pugixml",
    "pugi::",
)
VENV_CMAKE_BIN = REPO_ROOT / ".venv" / "Scripts" / "cmake.exe"
VS_CMAKE_BIN = Path(
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
)
VS_NINJA_BIN = Path(
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
    r"\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
)
VCVARS64_BAT = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\18"
    r"\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
)
OPT_ELF_FLAG = {"O1": "-O1", "O2": "-O2", "O3": "-O3"}
OPT_MSVC_FLAG = {"O1": "/O1", "O2": "/O2", "O3": "/Ox"}
LEGACY_REUSE_REPOS = {"pugixml", "sqlite3", "cjson", "zlib", "zstd", "imgui"}


@dataclass
class RepoSpec:
    name: str
    split_role: str  # "train" or "val_calib"
    lang: str  # "cpp" or "c"
    git_url: str | None
    git_branch: str | None
    include_dirs: list[str]
    source_globs: list[str]
    exclude_patterns: list[str]
    defines: list[str]
    extra_linux_libs: list[str]
    symbol_allow_prefixes: tuple[str, ...]
    build_mode: str = "direct"  # "direct" or "cmake"
    exclude_patterns_win: list[str] = field(default_factory=list)
    exclude_patterns_linux: list[str] = field(default_factory=list)
    extra_win_libs: list[str] = field(default_factory=list)
    cmake_args: list[str] = field(default_factory=list)
    cmake_targets: list[str] = field(default_factory=list)
    cmake_targets_linux: list[str] = field(default_factory=list)
    cmake_lib_globs: list[str] = field(default_factory=list)
    cmake_dep_lib_globs: list[str] = field(default_factory=list)
    cpp_std: str = "17"


def get_repo_specs() -> list[RepoSpec]:
    return [
        RepoSpec(
            name="pugixml",
            split_role="val_calib",
            lang="cpp",
            git_url="https://github.com/zeux/pugixml.git",
            git_branch=None,
            include_dirs=["src"],
            source_globs=["src/pugixml.cpp"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=("pugi::",),
        ),
        RepoSpec(
            name="sqlite3",
            split_role="train",
            lang="c",
            git_url=None,
            git_branch=None,
            include_dirs=["."],
            source_globs=["sqlite3.c"],
            exclude_patterns=[],
            defines=["SQLITE_THREADSAFE=1", "SQLITE_OMIT_LOAD_EXTENSION=1"],
            extra_linux_libs=["-lpthread", "-ldl", "-lm"],
            symbol_allow_prefixes=("sqlite3",),
        ),
        RepoSpec(
            name="cjson",
            split_role="train",
            lang="c",
            git_url="https://github.com/DaveGamble/cJSON.git",
            git_branch=None,
            include_dirs=["."],
            source_globs=["cJSON.c", "cJSON_Utils.c"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=["-lm"],
            symbol_allow_prefixes=(
                "cJSON",
                "parse_",
                "print_",
                "create_",
                "suffix_",
                "add_",
                "get_",
                "compare_",
            ),
        ),
        RepoSpec(
            name="zlib",
            split_role="train",
            lang="c",
            git_url="https://github.com/madler/zlib.git",
            git_branch=None,
            include_dirs=["."],
            source_globs=[
                "adler32.c",
                "compress.c",
                "crc32.c",
                "deflate.c",
                "infback.c",
                "inffast.c",
                "inflate.c",
                "inftrees.c",
                "trees.c",
                "uncompr.c",
                "zutil.c",
            ],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=(
                "adler32",
                "compress",
                "crc32",
                "deflate",
                "inflate",
                "uncompress",
                "zError",
                "bi_",
                "send_",
                "init_block",
                "pqdownheap",
                "gen_",
                "build_tree",
                "scan_tree",
                "compress_block",
                "longest_match",
                "fill_window",
                "flush_pending",
                "tr_",
            ),
        ),
        RepoSpec(
            name="zstd",
            split_role="train",
            lang="c",
            git_url="https://github.com/facebook/zstd.git",
            git_branch=None,
            include_dirs=["lib", "lib/common", "lib/compress", "lib/decompress"],
            source_globs=["lib/common/*.c", "lib/compress/*.c", "lib/decompress/*.c"],
            exclude_patterns=["_asm", "pool.c", "threading.c", "zstdmt_compress.c"],
            defines=["ZSTD_DISABLE_ASM", "XXH_NAMESPACE=ZSTD_"],
            extra_linux_libs=[],
            symbol_allow_prefixes=("ZSTD_", "FSE_", "HUF_", "HIST_", "ERR_", "XXH"),
        ),
        RepoSpec(
            name="imgui",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/ocornut/imgui.git",
            git_branch=None,
            include_dirs=["."],
            source_globs=["imgui.cpp", "imgui_draw.cpp", "imgui_tables.cpp", "imgui_widgets.cpp"],
            exclude_patterns=[],
            defines=["IMGUI_DISABLE_OBSOLETE_FUNCTIONS"],
            extra_linux_libs=[],
            symbol_allow_prefixes=(
                "ImGui",
                "ImDraw",
                "ImFont",
                "ImVec",
                "ImRect",
                "ImBit",
                "ImPool",
                "ImText",
            ),
        ),
        RepoSpec(
            name="recast",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/recastnavigation/recastnavigation.git",
            git_branch=None,
            include_dirs=[
                "Recast/Include",
                "Detour/Include",
                "DetourCrowd/Include",
                "DetourTileCache/Include",
                "DebugUtils/Include",
            ],
            source_globs=[
                "Recast/Source/*.cpp",
                "Detour/Source/*.cpp",
                "DetourCrowd/Source/*.cpp",
                "DetourTileCache/Source/*.cpp",
                "DebugUtils/Source/*.cpp",
            ],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=("rc", "dt", "du"),
        ),
        RepoSpec(
            name="bullet3",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/bulletphysics/bullet3.git",
            git_branch=None,
            include_dirs=["src"],
            source_globs=[
                "src/LinearMath/*.cpp",
                "src/BulletCollision/**/*.cpp",
                "src/BulletDynamics/**/*.cpp",
                "src/BulletSoftBody/**/*.cpp",
            ],
            exclude_patterns=[
                "TaskScheduler",
                "btThreads",
                "MultiThreaded",
                "OpenCL",
                "Mt.cpp",
                "btBatchedConstraints.cpp",
            ],
            defines=[],
            extra_linux_libs=["-lm"],
            symbol_allow_prefixes=("bt", "b3", "GIM_"),
        ),
        RepoSpec(
            name="yaml-cpp",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/jbeder/yaml-cpp.git",
            git_branch=None,
            include_dirs=["include", "src"],
            source_globs=["src/**/*.cpp"],
            exclude_patterns=["contrib/"],
            defines=["YAML_CPP_STATIC_DEFINE"],
            extra_linux_libs=[],
            symbol_allow_prefixes=("YAML::",),
        ),
        RepoSpec(
            name="jsoncpp",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/open-source-parsers/jsoncpp.git",
            git_branch=None,
            include_dirs=["include"],
            source_globs=["src/lib_json/*.cpp"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=("Json::",),
        ),
        RepoSpec(
            name="flatbuffers",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/google/flatbuffers.git",
            git_branch=None,
            include_dirs=["include", "grpc"],
            source_globs=[
                "src/idl_parser.cpp",
                "src/idl_gen_text.cpp",
                "src/idl_gen_binary.cpp",
                "src/idl_gen_json_schema.cpp",
                "src/idl_gen_fbs.cpp",
                "src/binary_annotator.cpp",
                "src/annotated_binary_text_gen.cpp",
                "src/reflection.cpp",
                "src/util.cpp",
                "src/code_generators.cpp",
            ],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=("flatbuffers::",),
        ),
        RepoSpec(
            name="fmt",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/fmtlib/fmt.git",
            git_branch=None,
            include_dirs=["include"],
            source_globs=["src/format.cc", "src/os.cc"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=[],
            symbol_allow_prefixes=("fmt::",),
        ),
        RepoSpec(
            name="leveldb",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/google/leveldb.git",
            git_branch=None,
            include_dirs=["include"],
            source_globs=["CMakeLists.txt"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=["-lpthread"],
            symbol_allow_prefixes=("leveldb::",),
            build_mode="cmake",
            cmake_args=[
                "-DBUILD_SHARED_LIBS=OFF",
                "-DLEVELDB_BUILD_TESTS=OFF",
                "-DLEVELDB_BUILD_BENCHMARKS=OFF",
            ],
            cmake_targets=["leveldb"],
            cmake_lib_globs=["**/leveldb.lib", "**/libleveldb.a"],
        ),
        RepoSpec(
            name="cpp_templates_driver",
            split_role="train",
            lang="cpp",
            git_url=None,
            git_branch=None,
            include_dirs=[".", "../nlohmann_json/include", "../entt/src", "../fmt/include"],
            source_globs=["driver.cpp"],
            exclude_patterns=[],
            defines=["FMT_HEADER_ONLY=1"],
            extra_linux_libs=[],
            symbol_allow_prefixes=("tp::", "nlohmann::", "entt::", "fmt::"),
            cpp_std="20",
        ),
        RepoSpec(
            name="draco",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/google/draco.git",
            git_branch=None,
            include_dirs=["src"],
            source_globs=["CMakeLists.txt"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=["-lpthread", "-lm"],
            symbol_allow_prefixes=("draco::",),
            build_mode="cmake",
            cmake_args=[
                "-DBUILD_SHARED_LIBS=OFF",
                "-DDRACO_TESTS=OFF",
                "-DDRACO_UNITY_PLUGIN=OFF",
                "-DDRACO_MAYA_PLUGIN=OFF",
                "-DDRACO_JS_GLUE=OFF",
                "-DDRACO_WASM=OFF",
                "-DDRACO_TRANSCODER_SUPPORTED=OFF",
            ],
            cmake_targets=["draco"],
            cmake_targets_linux=["draco_static"],
            cmake_lib_globs=["**/draco.lib", "**/libdraco.a"],
        ),
        RepoSpec(
            name="assimp",
            split_role="train",
            lang="cpp",
            git_url="https://github.com/assimp/assimp.git",
            git_branch=None,
            include_dirs=["include"],
            source_globs=["CMakeLists.txt"],
            exclude_patterns=[],
            defines=[],
            extra_linux_libs=["-lpthread", "-lm", "-ldl"],
            symbol_allow_prefixes=("Assimp::", "ai"),
            build_mode="cmake",
            cmake_args=[
                "-DBUILD_SHARED_LIBS=OFF",
                "-DASSIMP_BUILD_TESTS=OFF",
                "-DASSIMP_BUILD_ASSIMP_TOOLS=OFF",
                "-DASSIMP_BUILD_SAMPLES=OFF",
                "-DASSIMP_BUILD_ZLIB=ON",
                "-DASSIMP_INSTALL=OFF",
                "-DASSIMP_WARNINGS_AS_ERRORS=OFF",
                "-DASSIMP_NO_EXPORT=OFF",
            ],
            cmake_targets=["assimp"],
            cmake_lib_globs=["**/assimp*.lib", "**/libassimp*.a"],
            cmake_dep_lib_globs=[
                "**/zlib*.lib",
                "**/libzlib*.a",
                "**/pugixml*.lib",
                "**/libpugixml*.a",
                "**/minizip*.lib",
                "**/libminizip*.a",
                "**/poly2tri*.lib",
                "**/libpoly2tri*.a",
                "**/clipper*.lib",
                "**/libclipper*.a",
                "**/openddlparser*.lib",
                "**/libopenddlparser*.a",
            ],
        ),
    ]


CPP_TEMPLATES_DRIVER_SRC = r'''#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <entt/entt.hpp>

#ifdef _MSC_VER
#define TP_NOINLINE __declspec(noinline)
#else
#define TP_NOINLINE __attribute__((noinline))
#endif

namespace tp {

struct Vec3 {
    float x;
    float y;
    float z;
    float w;
};

struct MaterialBase {
    uint32_t flags;
    float opacity;
    const char* tag;
    virtual ~MaterialBase() = default;
    virtual float evaluateRoughness(float factor) const = 0;
    virtual uint32_t packFlags(uint32_t mask) const = 0;
};

struct PbrMaterial : public MaterialBase {
    float metallic;
    float roughness;
    uint64_t texture_hash;
    void* albedo_srv;
    TP_NOINLINE ~PbrMaterial() override = default;
    TP_NOINLINE float evaluateRoughness(float factor) const override {
        return roughness * factor + (1.0f - opacity) * metallic;
    }
    TP_NOINLINE uint32_t packFlags(uint32_t mask) const override {
        return (flags & mask) | (texture_hash != 0 ? 0x10u : 0u);
    }
};

struct UnlitMaterial : public MaterialBase {
    Vec3 tint;
    int32_t layer_index;
    TP_NOINLINE ~UnlitMaterial() override = default;
    TP_NOINLINE float evaluateRoughness(float factor) const override {
        return (tint.w + opacity) * factor;
    }
    TP_NOINLINE uint32_t packFlags(uint32_t mask) const override {
        return (flags ^ static_cast<uint32_t>(layer_index)) & mask;
    }
};

struct ResourceNode {
    uint64_t guid;
    uint32_t ref_count;
    int32_t status;
    ResourceNode* next;
    virtual ~ResourceNode() = default;
    virtual uint64_t computeDigest() const = 0;
};

struct MeshData : public ResourceNode {
    uint32_t vertex_count;
    uint32_t index_count;
    Vec3 bounds_min;
    Vec3 bounds_max;
    MaterialBase* default_material;
    TP_NOINLINE ~MeshData() override = default;
    TP_NOINLINE uint64_t computeDigest() const override {
        uint64_t acc = guid ^ (static_cast<uint64_t>(vertex_count) << 16) ^ index_count;
        if (default_material) {
            acc ^= default_material->packFlags(0xFFu);
        }
        return acc;
    }
};

struct SceneNode;

struct AuditVisitor {
    uint32_t visited_nodes;
    uint32_t active_meshes;
    float total_roughness;
    virtual ~AuditVisitor() = default;
    virtual void onNode(SceneNode* node) = 0;
    virtual void onMesh(MeshData* mesh, MaterialBase* mat) = 0;
};

struct SceneNode {
    uint32_t node_id;
    bool visible;
    Vec3 local_pos;
    Vec3 local_scale;
    SceneNode* parent;
    SceneNode* first_child;
    SceneNode* next_sibling;
    MeshData* mesh;
    MaterialBase* override_mat;
    virtual ~SceneNode() = default;
    TP_NOINLINE virtual void accept(AuditVisitor* v) {
        if (!v) return;
        v->onNode(this);
        if (mesh) {
            v->onMesh(mesh, override_mat ? override_mat : mesh->default_material);
        }
        for (SceneNode* c = first_child; c != nullptr; c = c->next_sibling) {
            c->accept(v);
        }
    }
    TP_NOINLINE virtual float worldHeight() const {
        return local_pos.y + (parent ? parent->worldHeight() : 0.0f);
    }
};

struct PhysicsSceneNode : public SceneNode {
    float mass;
    float inv_mass;
    Vec3 linear_vel;
    void* collider_body;
    TP_NOINLINE ~PhysicsSceneNode() override = default;
    TP_NOINLINE void accept(AuditVisitor* v) override {
        if (!v) return;
        v->onNode(this);
        if (mesh && inv_mass > 0.0f) {
            v->onMesh(mesh, override_mat ? override_mat : mesh->default_material);
        }
    }
    TP_NOINLINE float worldHeight() const override {
        return local_pos.y + linear_vel.y * 0.016f;
    }
};

struct MetricsVisitor : public AuditVisitor {
    uint64_t checksum;
    TP_NOINLINE ~MetricsVisitor() override = default;
    TP_NOINLINE void onNode(SceneNode* node) override {
        if (!node || !node->visible) return;
        visited_nodes += 1;
        checksum ^= node->node_id;
    }
    TP_NOINLINE void onMesh(MeshData* mesh, MaterialBase* mat) override {
        if (!mesh) return;
        active_meshes += 1;
        checksum ^= mesh->computeDigest();
        if (mat) {
            total_roughness += mat->evaluateRoughness(1.25f);
        }
    }
};

struct RigidComp {
    Vec3 pos;
    Vec3 vel;
    float mass;
    uint32_t mask;
};

struct HealthComp {
    int32_t hp;
    int32_t max_hp;
    bool alive;
};

struct TickEvent {
    float dt;
    uint32_t step_idx;
};

struct DispatcherSink {
    float accum_dt = 0.0f;
    uint32_t total_steps = 0;
    TP_NOINLINE void onTick(const TickEvent& ev) {
        accum_dt += ev.dt;
        total_steps += ev.step_idx;
    }
};

TP_NOINLINE void stepPhysicsNodes(PhysicsSceneNode* nodes, uint32_t count, float dt) {
    for (uint32_t i = 0; i < count; ++i) {
        PhysicsSceneNode* n = &nodes[i];
        if (!n->visible || n->inv_mass <= 0.0f) continue;
        n->local_pos.x += n->linear_vel.x * dt;
        n->local_pos.y += n->linear_vel.y * dt;
        n->local_pos.z += n->linear_vel.z * dt;
    }
}

TP_NOINLINE uint64_t serializeNodeGraph(
    SceneNode* root, AuditVisitor* vis, char* out_buf, size_t cap
) {
    if (!root || !vis) return 0;
    root->accept(vis);
    nlohmann::json j;
    j["id"] = root->node_id;
    j["height"] = root->worldHeight();
    j["visited"] = vis->visited_nodes;
    j["meshes"] = vis->active_meshes;
    j["roughness"] = vis->total_roughness;
    fmt::memory_buffer mb;
    fmt::format_to(
        std::back_inserter(mb),
        "node={} visited={} h={:.2f}",
        root->node_id,
        vis->visited_nodes,
        root->worldHeight()
    );
    if (out_buf && cap > 0) {
        size_t n = mb.size() < (cap - 1) ? mb.size() : (cap - 1);
        std::memcpy(out_buf, mb.data(), n);
        out_buf[n] = '\0';
    }
    return static_cast<uint64_t>(j.dump().size() + mb.size());
}

TP_NOINLINE int32_t runEcsAndJsonPipeline(int32_t entity_count, float dt) {
    entt::registry reg;
    entt::dispatcher disp;
    DispatcherSink sink;
    disp.sink<TickEvent>().connect<&DispatcherSink::onTick>(sink);

    std::vector<entt::entity> entities;
    entities.reserve(static_cast<size_t>(entity_count > 0 ? entity_count : 1));
    for (int32_t i = 0; i < entity_count; ++i) {
        auto e = reg.create();
        reg.emplace<RigidComp>(
            e, Vec3{float(i), 1.0f, 0.0f, 1.0f}, Vec3{0.5f, -0.1f, 0.2f, 0.0f}, 2.0f, 0x3u
        );
        reg.emplace<HealthComp>(e, 100 + i, 200, true);
        entities.push_back(e);
    }

    auto view = reg.view<RigidComp, HealthComp>();
    int32_t alive_cnt = 0;
    for (auto e : view) {
        auto& r = view.get<RigidComp>(e);
        auto& h = view.get<HealthComp>(e);
        if (h.alive) {
            r.pos.x += r.vel.x * dt;
            r.pos.y += r.vel.y * dt;
            alive_cnt += 1;
        }
    }
    disp.trigger(TickEvent{dt, static_cast<uint32_t>(alive_cnt)});
    disp.update();
    return alive_cnt + static_cast<int32_t>(sink.total_steps);
}

}  // namespace tp

TP_NOINLINE int tp_driver_entry() {
    tp::PbrMaterial pbr;
    pbr.flags = 7;
    pbr.opacity = 0.9f;
    pbr.tag = "steel";
    pbr.metallic = 0.8f;
    pbr.roughness = 0.25f;
    pbr.texture_hash = 0x12345678ULL;
    pbr.albedo_srv = nullptr;

    tp::UnlitMaterial unlit;
    unlit.flags = 1;
    unlit.opacity = 1.0f;
    unlit.tag = "glow";
    unlit.tint = tp::Vec3{1.0f, 0.5f, 0.2f, 1.0f};
    unlit.layer_index = 2;

    tp::MeshData mesh{};
    mesh.guid = 42;
    mesh.vertex_count = 128;
    mesh.index_count = 384;
    mesh.default_material = &pbr;

    tp::PhysicsSceneNode pnode{};
    pnode.node_id = 10;
    pnode.visible = true;
    pnode.mesh = &mesh;
    pnode.override_mat = &unlit;
    pnode.mass = 5.0f;
    pnode.inv_mass = 0.2f;
    pnode.linear_vel = tp::Vec3{0.0f, 2.0f, 0.0f, 0.0f};

    tp::MetricsVisitor vis{};
    char buf[128]{};
    tp::stepPhysicsNodes(&pnode, 1, 0.016f);
    volatile uint64_t s = tp::serializeNodeGraph(&pnode, &vis, buf, sizeof(buf));
    volatile int32_t r = tp::runEcsAndJsonPipeline(8, 0.016f);
    return (s > 0 && r > 0) ? 0 : 1;
}
'''


def _run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 900) -> None:
    res = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2500:]}\nSTDERR:\n{res.stderr[-2500:]}"
        )


def _git_clone_once(url: str, dest: Path, branch: str | None = None) -> Path:
    if (dest / ".git").exists():
        return dest
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([url, str(dest)])
    print(f"[build_sft_corpus] Cloning {dest.name}...", flush=True)
    _run_cmd(cmd)
    return dest


def _fetch_repo(spec: RepoSpec) -> Path:
    if spec.name.lower() in EXCLUDED_BENCHMARK_REPOS:
        raise RuntimeError(f"Benchmark repo {spec.name} cannot appear in SFT corpus!")
    CORPUS_SRC_DIR.mkdir(parents=True, exist_ok=True)
    dest = CORPUS_SRC_DIR / spec.name

    if spec.name == "sqlite3":
        if (dest / "sqlite3.c").is_file():
            return dest
        dest.mkdir(parents=True, exist_ok=True)
        html = (
            urllib.request.urlopen("https://sqlite.org/download.html", timeout=20)
            .read()
            .decode("utf-8", errors="ignore")
        )
        m = re.search(r"(\d{4}/sqlite-amalgamation-\d+\.zip)", html)
        if not m:
            raise RuntimeError("Could not find SQLite amalgamation zip URL on sqlite.org")
        url = f"https://sqlite.org/{m.group(1)}"
        zip_path = CORPUS_SRC_DIR / "sqlite_amalg.zip"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                fname = Path(member).name
                if fname in {"sqlite3.c", "sqlite3.h", "sqlite3ext.h"}:
                    (dest / fname).write_bytes(zf.read(member))
        zip_path.unlink(missing_ok=True)
        return dest

    if spec.name == "cpp_templates_driver":
        _git_clone_once("https://github.com/nlohmann/json.git", CORPUS_SRC_DIR / "nlohmann_json")
        _git_clone_once("https://github.com/skypjack/entt.git", CORPUS_SRC_DIR / "entt")
        _git_clone_once("https://github.com/fmtlib/fmt.git", CORPUS_SRC_DIR / "fmt")
        dest.mkdir(parents=True, exist_ok=True)
        drv = dest / "driver.cpp"
        drv.write_text(CPP_TEMPLATES_DRIVER_SRC, encoding="utf-8")
        return dest

    assert spec.git_url is not None
    return _git_clone_once(spec.git_url, dest, branch=spec.git_branch)


def _collect_sources(spec: RepoSpec, src_dir: Path, target_os: str = "common") -> list[Path]:
    excludes = list(spec.exclude_patterns)
    if target_os == "win":
        excludes.extend(spec.exclude_patterns_win)
    elif target_os == "linux":
        excludes.extend(spec.exclude_patterns_linux)

    files: list[Path] = []
    seen: set[Path] = set()
    for pat in spec.source_globs:
        for p in sorted(src_dir.glob(pat)):
            if not p.is_file():
                continue
            p_posix = p.as_posix()
            if any(ex in p_posix for ex in excludes):
                continue
            if p not in seen:
                seen.add(p)
                files.append(p)
    return files


def _build_elf(
    spec: RepoSpec, src_dir: Path, sources: list[Path], out_dir: Path, opt: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj_elf"
    obj_dir.mkdir(parents=True, exist_ok=True)
    driver = out_dir / "driver.cpp"
    driver.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped = out_dir / f"{spec.name}_elf"
    stripped = out_dir / f"{spec.name}_elf_stripped"
    if unstripped.is_file() and stripped.is_file():
        return unstripped, stripped

    opt_flag = OPT_ELF_FLAG[opt]
    inc_flags = " ".join(f"-I'{_to_wsl_path(src_dir / d)}'" for d in spec.include_dirs)
    def_flags = " ".join(f"-D{d}" for d in spec.defines)

    cmds: list[str] = []
    objs: list[str] = []
    has_cpp = any(s.suffix in {".cpp", ".cc", ".cxx"} for s in sources)
    for idx, src in enumerate(sources):
        is_cpp = src.suffix in {".cpp", ".cc", ".cxx"}
        cc = f"g++ -std=c++{spec.cpp_std}" if is_cpp else "gcc"
        obj_p = _to_wsl_path(obj_dir / f"{idx:04d}_{src.stem}.o")
        objs.append(f"'{obj_p}'")
        cmds.append(
            f"{cc} {opt_flag} -g -c {inc_flags} {def_flags} -w '{_to_wsl_path(src)}' -o '{obj_p}'"
        )

    compile_list = out_dir / "compile_elf.sh"
    compile_list.write_text("\n".join(cmds) + "\n", encoding="utf-8", newline="\n")

    lib_a = _to_wsl_path(out_dir / f"lib{spec.name}.a")
    linker = "g++" if has_cpp else "gcc"
    libs = " ".join(spec.extra_linux_libs)
    bash = (
        f"set -e; "
        f"cat '{_to_wsl_path(compile_list)}' | xargs -P8 -I{{}} bash -c '{{}}' && "
        f"rm -f '{lib_a}' && "
        f"ar rcs '{lib_a}' {' '.join(objs)} && "
        f"{linker} {opt_flag} -g '{_to_wsl_path(driver)}' -Wl,--whole-archive '{lib_a}' "
        f"-Wl,--no-whole-archive {libs} -o '{_to_wsl_path(unstripped)}' && "
        f"strip --strip-all '{_to_wsl_path(unstripped)}' -o '{_to_wsl_path(stripped)}'"
    )
    res = subprocess.run(
        ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", bash],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=900,
    )
    if res.returncode != 0 or not stripped.is_file():
        raise RuntimeError(
            f"ELF build failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    return unstripped, stripped


def _build_pe(
    spec: RepoSpec, src_dir: Path, sources: list[Path], out_dir: Path, opt: str
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "obj_pe"
    stripped_dir = out_dir / "stripped_pe"
    obj_dir.mkdir(parents=True, exist_ok=True)
    stripped_dir.mkdir(parents=True, exist_ok=True)

    driver = out_dir / "driver.cpp"
    driver.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped = out_dir / f"{spec.name}_pe.exe"
    pdb_path = out_dir / f"{spec.name}_pe.pdb"
    stripped = stripped_dir / f"{spec.name}_pe_stripped.exe"
    if unstripped.is_file() and pdb_path.is_file() and stripped.is_file():
        return unstripped, pdb_path, stripped

    opt_flag = OPT_MSVC_FLAG[opt]
    inc_flags = " ".join(f'/I "{src_dir / d}"' for d in spec.include_dirs)
    def_flags = " ".join(f"/D{d}" for d in spec.defines) + " /D_CRT_SECURE_NO_WARNINGS"

    c_files = [s for s in sources if s.suffix == ".c"]
    cpp_files = [s for s in sources if s.suffix != ".c"]

    bat_lines = [
        "@echo off",
        f'call "{VCVARS64_BAT}"',
        "if %errorlevel% neq 0 exit /b %errorlevel%",
    ]
    obj_paths: list[Path] = []

    def _add_compile_batches(files: list[Path], lang_flag: str, tag: str) -> None:
        # Split chunks whenever >20 files OR duplicate stem within chunk so /Fo never collides.
        chunks: list[list[Path]] = []
        cur: list[Path] = []
        stems: set[str] = set()
        for f in files:
            if len(cur) >= 20 or f.stem.lower() in stems:
                chunks.append(cur)
                cur = []
                stems = set()
            cur.append(f)
            stems.add(f.stem.lower())
        if cur:
            chunks.append(cur)

        std_flag = f"/std:c++{spec.cpp_std} " if tag == "cpp" else ""
        for b_idx, chunk in enumerate(chunks):
            sub_obj = obj_dir / f"{tag}_{b_idx}"
            sub_obj.mkdir(parents=True, exist_ok=True)
            srcs_str = " ".join(f'"{p}"' for p in chunk)
            bat_lines.append(
                f"cl /nologo {opt_flag} /Zi /MD /EHsc /MP /FS /utf-8 /w {std_flag}{lang_flag} "
                f'{inc_flags} {def_flags} /Fd:"{pdb_path}" /Fo:"{sub_obj}\\\\" /c {srcs_str}'
            )
            bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")
            for p in chunk:
                obj_paths.append(sub_obj / f"{p.stem}.obj")

    if c_files:
        _add_compile_batches(c_files, "/TC", "c")
    if cpp_files:
        _add_compile_batches(cpp_files, "/TP", "cpp")

    drv_obj = obj_dir / "driver.obj"
    bat_lines.append(
        f"cl /nologo {opt_flag} /Zi /MD /EHsc /utf-8 /std:c++{spec.cpp_std} "
        f'/Fd:"{pdb_path}" /Fo:"{drv_obj}" /c "{driver}"'
    )
    bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")
    obj_paths.append(drv_obj)

    rsp_path = out_dir / "link_objs.rsp"
    rsp_path.write_text("\n".join(f'"{p}"' for p in obj_paths) + "\n", encoding="utf-8")
    win_libs = " ".join(spec.extra_win_libs)

    bat_lines.append(
        f'link /nologo /OPT:NOREF /OPT:NOICF /DEBUG:FULL /PDB:"{pdb_path}" '
        f'/OUT:"{unstripped}" @"{rsp_path}" {win_libs}'
    )
    bat_lines.append("if %errorlevel% neq 0 exit /b %errorlevel%")

    bat_path = out_dir / "build_pe.bat"
    bat_path.write_text("\n".join(bat_lines) + "\n", encoding="utf-8")

    res = subprocess.run(
        ["cmd", "/c", str(bat_path)],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=900,
    )
    if res.returncode != 0 or not unstripped.is_file() or not pdb_path.is_file():
        raise RuntimeError(
            f"MSVC PE build failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    strip_pe_debug_directory(unstripped, stripped)
    return unstripped, pdb_path, stripped


def _collect_built_libs(build_dir: Path, globs: list[str]) -> list[Path]:
    libs: list[Path] = []
    seen: set[Path] = set()
    for pat in globs:
        for p in sorted(build_dir.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                libs.append(p)
    return libs


def _build_cmake_elf(
    spec: RepoSpec, src_dir: Path, out_dir: Path, opt: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmake_build = out_dir / "cmake_elf"
    driver = out_dir / "driver.cpp"
    driver.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped = out_dir / f"{spec.name}_elf"
    stripped = out_dir / f"{spec.name}_elf_stripped"
    if unstripped.is_file() and stripped.is_file():
        return unstripped, stripped

    opt_flag = OPT_ELF_FLAG[opt]
    wsl_src = _to_wsl_path(src_dir)
    wsl_bld = _to_wsl_path(cmake_build)
    extra_cmake = " ".join(spec.cmake_args)
    elf_targets = spec.cmake_targets_linux or spec.cmake_targets
    targets = " ".join(elf_targets)
    cfg_cmd = (
        f"set -e; "
        f"cmake -S '{wsl_src}' -B '{wsl_bld}' -G Ninja -DCMAKE_BUILD_TYPE=Release "
        f"-DCMAKE_C_FLAGS='{opt_flag} -g -DNDEBUG -w' "
        f"-DCMAKE_CXX_FLAGS='{opt_flag} -g -DNDEBUG -w' "
        f"-DCMAKE_C_FLAGS_RELEASE='' -DCMAKE_CXX_FLAGS_RELEASE='' {extra_cmake} && "
        f"cmake --build '{wsl_bld}' --target {targets} -j8"
    )
    res_cfg = subprocess.run(
        ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cfg_cmd],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=1200,
    )
    if res_cfg.returncode != 0:
        raise RuntimeError(
            f"CMake ELF build failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_cfg.stdout[-2000:]}\nSTDERR:\n{res_cfg.stderr[-2000:]}"
        )

    primary_libs = _collect_built_libs(
        cmake_build, [g for g in spec.cmake_lib_globs if g.endswith(".a")]
    )
    if not primary_libs:
        raise RuntimeError(
            f"No primary .a found in {cmake_build} matching {spec.cmake_lib_globs}"
        )
    dep_libs = _collect_built_libs(
        cmake_build, [g for g in spec.cmake_dep_lib_globs if g.endswith(".a")]
    )
    dep_libs = [d for d in dep_libs if d not in primary_libs]

    whole_str = " ".join(f"'{_to_wsl_path(p)}'" for p in primary_libs)
    dep_str = " ".join(f"'{_to_wsl_path(p)}'" for p in dep_libs)
    ext_libs = " ".join(spec.extra_linux_libs)
    link_cmd = (
        f"set -e; "
        f"g++ {opt_flag} -g '{_to_wsl_path(driver)}' "
        f"-Wl,--whole-archive {whole_str} -Wl,--no-whole-archive {dep_str} {ext_libs} "
        f"-o '{_to_wsl_path(unstripped)}' && "
        f"strip --strip-all '{_to_wsl_path(unstripped)}' -o '{_to_wsl_path(stripped)}'"
    )
    res_lnk = subprocess.run(
        ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", link_cmd],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=600,
    )
    if res_lnk.returncode != 0 or not stripped.is_file():
        raise RuntimeError(
            f"CMake ELF link failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_lnk.stdout[-2000:]}\nSTDERR:\n{res_lnk.stderr[-2000:]}"
        )
    return unstripped, stripped


def _build_cmake_pe(
    spec: RepoSpec, src_dir: Path, out_dir: Path, opt: str
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmake_build = out_dir / "cmake_pe"
    stripped_dir = out_dir / "stripped_pe"
    stripped_dir.mkdir(parents=True, exist_ok=True)
    driver = out_dir / "driver.cpp"
    driver.write_text("int main() { return 0; }\n", encoding="utf-8")

    unstripped = out_dir / f"{spec.name}_pe.exe"
    pdb_path = out_dir / f"{spec.name}_pe.pdb"
    stripped = stripped_dir / f"{spec.name}_pe_stripped.exe"
    if unstripped.is_file() and pdb_path.is_file() and stripped.is_file():
        return unstripped, pdb_path, stripped

    opt_flag = OPT_MSVC_FLAG[opt]
    extra_cmake = " ".join(spec.cmake_args)
    elf_targets = spec.cmake_targets_linux or spec.cmake_targets
    targets = " ".join(elf_targets)
    ninja_dir = str(VS_NINJA_BIN.parent)
    cmake_exe = str(VENV_CMAKE_BIN if VENV_CMAKE_BIN.is_file() else VS_CMAKE_BIN)
    ninja_exe = str(VS_NINJA_BIN)

    # /Z7 embeds CodeView into each static .obj so Ninja parallel builds have zero .pdb locks,
    # then link /DEBUG:FULL merges all types & symbols into a single PDB cleanly.
    bat_cfg = out_dir / "build_cmake_cfg.bat"
    bat_cfg.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{VCVARS64_BAT}"',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                f'set "PATH={ninja_dir};%PATH%"',
                (
                    f'"{cmake_exe}" -S "{src_dir}" -B "{cmake_build}" -G Ninja '
                    f'-DCMAKE_MAKE_PROGRAM="{ninja_exe}" '
                    f"-DCMAKE_BUILD_TYPE=Release "
                    f'-DCMAKE_C_FLAGS="{opt_flag} /Z7 /MD /utf-8 /DNDEBUG /w" '
                    f'-DCMAKE_CXX_FLAGS="{opt_flag} /Z7 /MD /EHsc /utf-8 /DNDEBUG /w" '
                    f'-DCMAKE_C_FLAGS_RELEASE="" -DCMAKE_CXX_FLAGS_RELEASE="" {extra_cmake}'
                ),
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                f'"{cmake_exe}" --build "{cmake_build}" --target {targets} -j8',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_cfg = subprocess.run(
        ["cmd", "/c", str(bat_cfg)],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=1200,
    )
    if res_cfg.returncode != 0:
        raise RuntimeError(
            f"CMake PE build failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_cfg.stdout[-2000:]}\nSTDERR:\n{res_cfg.stderr[-2000:]}"
        )

    primary_libs = _collect_built_libs(
        cmake_build, [g for g in spec.cmake_lib_globs if g.endswith(".lib")]
    )
    if not primary_libs:
        raise RuntimeError(
            f"No primary .lib found in {cmake_build} matching {spec.cmake_lib_globs}"
        )
    dep_libs = _collect_built_libs(
        cmake_build, [g for g in spec.cmake_dep_lib_globs if g.endswith(".lib")]
    )
    dep_libs = [d for d in dep_libs if d not in primary_libs]

    drv_obj = out_dir / "cmake_pe_driver.obj"
    whole_args = " ".join(f'/WHOLEARCHIVE:"{p}"' for p in primary_libs)
    dep_args = " ".join(f'"{p}"' for p in dep_libs)
    win_libs = " ".join(spec.extra_win_libs)

    bat_lnk = out_dir / "build_cmake_lnk.bat"
    bat_lnk.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{VCVARS64_BAT}"',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                f'cl /nologo {opt_flag} /Z7 /MD /EHsc /utf-8 /Fo:"{drv_obj}" /c "{driver}"',
                "if %errorlevel% neq 0 exit /b %errorlevel%",
                (
                    f'link /nologo /OPT:NOREF /OPT:NOICF /DEBUG:FULL /PDB:"{pdb_path}" '
                    f'/OUT:"{unstripped}" "{drv_obj}" {whole_args} {dep_args} {win_libs}'
                ),
                "if %errorlevel% neq 0 exit /b %errorlevel%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_lnk = subprocess.run(
        ["cmd", "/c", str(bat_lnk)],
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=600,
    )
    if res_lnk.returncode != 0 or not unstripped.is_file() or not pdb_path.is_file():
        raise RuntimeError(
            f"CMake PE link failed for {spec.name}/{opt}:\n"
            f"STDOUT:\n{res_lnk.stdout[-2000:]}\nSTDERR:\n{res_lnk.stderr[-2000:]}"
        )
    strip_pe_debug_directory(unstripped, stripped)
    return unstripped, pdb_path, stripped


def _write_seed_rvas(
    spec: RepoSpec, gt_payload: dict[str, Any], seed_path: Path, max_rvas: int = 15000
) -> int:
    rvas: list[str] = []
    for gf in gt_payload.get("functions") or []:
        dm = str(gf.get("demangled_name") or "")
        raw = str(gf.get("name") or "")
        if dm.startswith("std::") or raw.startswith("__"):
            continue
        if spec.split_role != "val_calib":
            low_both = f"{dm} {raw}".lower()
            if any(bad in low_both for bad in FORBIDDEN_SEED_SUBSTRINGS):
                continue
        if any(
            dm.startswith(p) or raw.startswith(p) or f"::{p}" in dm
            for p in spec.symbol_allow_prefixes
        ):
            rvas.append(str(gf["rva"]))
    if len(rvas) > max_rvas:
        rvas = rvas[:max_rvas]
    seed_path.write_text(json.dumps({"rvas": rvas}, indent=2), encoding="utf-8")
    return len(rvas)


def _run_ghidra_seeded(
    binary_path: Path,
    seed_path: Path,
    out_json: Path,
    worker_tag: str = "default",
    max_functions: int = 16000,
) -> dict[str, Any]:
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    analyze_headless = _find_analyze_headless()
    scripts_dir = _default_scripts_dir()
    proj_dir = out_json.parent / f"ghidra_proj_{out_json.stem}"
    shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True, exist_ok=True)
    env = _ghidra_env()
    worker_appdata = TOOLS_DIR / "ghidra_appdata" / f"w_{worker_tag}"
    worker_appdata.mkdir(parents=True, exist_ok=True)
    env["APPDATA"] = str(worker_appdata)

    try:
        cmd = [
            str(analyze_headless),
            str(proj_dir),
            f"corp_{out_json.stem}",
            "-import",
            str(binary_path),
            "-overwrite",
            "-deleteProject",
            "-scriptPath",
            str(scripts_dir),
            "-preScript",
            "SeedStrippedFunctions.java",
            str(seed_path),
            "-postScript",
            "TypePatchExtract.java",
            str(out_json),
            "--max-functions",
            str(max_functions),
        ]
        _run_cmd(cmd, env=env, timeout=900)
        if not out_json.is_file():
            raise RuntimeError(f"Ghidra did not write {out_json}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(proj_dir, ignore_errors=True)


def _process_one_target(
    spec: RepoSpec,
    opt: str,
    target_kind: str,  # "elf" or "pe"
    src_dir: Path,
) -> dict[str, Any]:
    # Reuse legacy -O2 builds/extractions cleanly when source globs are unchanged.
    if opt == "O2" and spec.name in LEGACY_REUSE_REPOS:
        legacy_dir = CORPUS_BUILD_DIR / spec.name
        leg_gt = legacy_dir / f"{spec.name}_{target_kind}_gt.json"
        leg_seed = legacy_dir / f"{spec.name}_{target_kind}_seed.json"
        leg_ext = legacy_dir / f"{spec.name}_{target_kind}_ext.json"
        if leg_gt.is_file() and leg_ext.is_file():
            gt = json.loads(leg_gt.read_text(encoding="utf-8"))
            ext = json.loads(leg_ext.read_text(encoding="utf-8"))
            seed_cnt = (
                len(json.loads(leg_seed.read_text(encoding="utf-8")).get("rvas") or [])
                if leg_seed.is_file()
                else 0
            )
            leaked = sum(
                1
                for fn in (ext.get("functions") or [])
                if not str(fn.get("name", "")).startswith("FUN_")
            )
            print(
                f"[build_sft_corpus] {spec.name}/{opt}/{target_kind} (reused): "
                f"gt_fns={len(gt.get('functions') or [])}, "
                f"ghidra_extracted={len(ext.get('functions') or [])}",
                flush=True,
            )
            return {
                "repo": spec.name,
                "opt": opt,
                "lang": spec.lang,
                "split_role": spec.split_role,
                "target": target_kind,
                "gt_json": str(leg_gt),
                "ext_json": str(leg_ext),
                "gt_functions": len(gt.get("functions") or []),
                "seeded_rvas": seed_cnt,
                "ghidra_extracted": len(ext.get("functions") or []),
                "non_fun_names": leaked,
            }

    out_dir = CORPUS_BUILD_DIR / spec.name / opt
    gt_json = out_dir / f"{spec.name}_{target_kind}_gt.json"
    seed_json = out_dir / f"{spec.name}_{target_kind}_seed.json"
    ext_json = out_dir / f"{spec.name}_{target_kind}_ext.json"

    if target_kind == "elf":
        if spec.build_mode == "cmake":
            unstripped, stripped = _build_cmake_elf(spec, src_dir, out_dir, opt)
        else:
            sources = _collect_sources(spec, src_dir, target_os="linux")
            if not sources:
                raise RuntimeError(f"No Linux sources matched for {spec.name}")
            unstripped, stripped = _build_elf(spec, src_dir, sources, out_dir, opt)
        gt = (
            json.loads(gt_json.read_text(encoding="utf-8"))
            if gt_json.is_file()
            else run_oracle(unstripped, gt_json)
        )
    else:
        if spec.build_mode == "cmake":
            unstripped, pdb_path, stripped = _build_cmake_pe(spec, src_dir, out_dir, opt)
        else:
            sources = _collect_sources(spec, src_dir, target_os="win")
            if not sources:
                raise RuntimeError(f"No Windows sources matched for {spec.name}")
            unstripped, pdb_path, stripped = _build_pe(spec, src_dir, sources, out_dir, opt)
        gt = (
            json.loads(gt_json.read_text(encoding="utf-8"))
            if gt_json.is_file()
            else run_oracle(unstripped, gt_json, pdb_path=pdb_path)
        )

    n_seed = _write_seed_rvas(spec, gt, seed_json, max_rvas=15000)
    ext = _run_ghidra_seeded(
        stripped,
        seed_json,
        ext_json,
        worker_tag=f"{spec.name}_{opt}_{target_kind}",
        max_functions=16000,
    )
    n_ext = len(ext.get("functions") or [])
    leaked = sum(
        1 for fn in (ext.get("functions") or []) if not str(fn.get("name", "")).startswith("FUN_")
    )
    print(
        f"[build_sft_corpus] {spec.name}/{opt}/{target_kind}: "
        f"gt_fns={len(gt.get('functions') or [])}, seeded={n_seed}, "
        f"ghidra_extracted={n_ext}, non_fun_names={leaked}",
        flush=True,
    )
    return {
        "repo": spec.name,
        "opt": opt,
        "lang": spec.lang,
        "split_role": spec.split_role,
        "target": target_kind,
        "gt_json": str(gt_json),
        "ext_json": str(ext_json),
        "gt_functions": len(gt.get("functions") or []),
        "seeded_rvas": n_seed,
        "ghidra_extracted": n_ext,
        "non_fun_names": leaked,
    }


def build_corpus(
    max_workers: int = 4,
    repos_filter: list[str] | None = None,
    opt_levels: list[str] | None = None,
) -> dict[str, Any]:
    if not ORACLE_BIN.is_file():
        raise FileNotFoundError(f"Rust oracle missing at {ORACLE_BIN}")

    specs = get_repo_specs()
    if repos_filter:
        wanted = {r.strip().lower() for r in repos_filter}
        specs = [s for s in specs if s.name.lower() in wanted]
        if not specs:
            raise ValueError(f"No matching repos for filter {repos_filter}")

    opts = list(opt_levels or ["O1", "O2", "O3"])
    CORPUS_BUILD_DIR.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[RepoSpec, str, str, Path]] = []
    for spec in specs:
        src_dir = _fetch_repo(spec)
        repo_opts = ["O2"] if spec.split_role == "val_calib" else opts
        for opt in repo_opts:
            jobs.append((spec, opt, "elf", src_dir))
            jobs.append((spec, opt, "pe", src_dir))

    manifest_path = CORPUS_BUILD_DIR / "corpus_manifest.json"
    existing_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for e in prev.get("entries") or []:
            key = (str(e["repo"]), str(e.get("opt") or "O2"), str(e["target"]))
            # If bullet3/recast are re-built at O2, drop stale capped legacy entry.
            if key[0] in {"bullet3", "recast"} and key[1] == "O2" and "recast_elf_ext.json" in str(
                e.get("ext_json", "")
            ):
                continue
            if key[0] == "bullet3" and key[1] == "O2":
                ext_s = str(e.get("ext_json", ""))
                if f"{os.path.sep}O2{os.path.sep}" not in ext_s:
                    continue
            existing_by_key[key] = e

    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {
            pool.submit(_process_one_target, spec, opt, kind, sdir): (spec, opt, kind)
            for spec, opt, kind, sdir in jobs
        }
        for fut, (spec, opt, kind) in fut_map.items():
            try:
                entry = fut.result()
                existing_by_key[(spec.name, opt, kind)] = entry
            except Exception as exc:
                msg = f"{spec.name}/{opt}/{kind}: {exc}"
                print(f"[build_sft_corpus] WARNING target failed: {msg}", flush=True)
                errors.append({"repo": spec.name, "opt": opt, "target": kind, "error": str(exc)})
                if spec.split_role == "val_calib":
                    raise

    merged_entries = [existing_by_key[k] for k in sorted(existing_by_key)]
    manifest = {"entries": merged_entries, "errors": errors}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build repo-disjoint ELF+PE SFT corpus")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repos", nargs="*", default=None)
    parser.add_argument(
        "--opt-levels", nargs="+", choices=["O1", "O2", "O3"], default=["O1", "O2", "O3"]
    )
    args = parser.parse_args()
    manifest = build_corpus(
        max_workers=args.workers,
        repos_filter=args.repos,
        opt_levels=args.opt_levels,
    )
    tot_ext = sum(e["ghidra_extracted"] for e in manifest["entries"])
    print(
        json.dumps(
            {
                "targets": len(manifest["entries"]),
                "total_ghidra_extracted": tot_ext,
                "errors": len(manifest["errors"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
