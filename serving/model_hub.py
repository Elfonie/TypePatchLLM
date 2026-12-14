"""Model, calibration, and llama-server discovery plus Hugging Face auto-download."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "Elfonie/typepatch-lfm3-1.7b-v2"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "typepatch"

QUANT_FILENAMES: dict[str, str] = {
    "Q4_K_M": "typepatch-lfm3-1.7b-v2-Q4_K_M.gguf",
    "Q8_0": "typepatch-lfm3-1.7b-v2-Q8_0.gguf",
}
CALIBRATION_FILENAME = "typepatch_v1_calibration.json"
SHA256_FILENAME = "sha256.json"


def get_cache_dir() -> Path:
    env_dir = os.environ.get("TYPEPATCH_CACHE_DIR")
    return Path(env_dir).expanduser() if env_dir else (Path.home() / ".cache" / "typepatch")


def get_hf_repo() -> str:
    return os.environ.get("TYPEPATCH_HF_REPO", DEFAULT_HF_REPO)


def llama_install_one_liner() -> str:
    """Return a single copy-paste install command for llama-server on this OS."""
    if os.name == "nt":
        return "winget install --id ggml.llama.cpp --exact"
    if sys.platform == "darwin":
        return "brew install llama.cpp"
    return (
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp && "
        "cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON && "
        "cmake --build llama.cpp/build --target llama-server -j"
    )


def find_llama_server(extra_dirs: list[Path] | None = None) -> Path | None:
    """Locate llama-server binary in repo, env override, PATH, or common install folders."""
    env_bin = os.environ.get("TYPEPATCH_LLAMA_SERVER")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p

    local_candidates = [
        Path("llama.cpp/llama-server.exe"),
        Path("llama.cpp/llama-server"),
        Path("llama.cpp/build/bin/llama-server"),
        Path("llama.cpp/build/bin/Release/llama-server.exe"),
        Path("llama-server.exe"),
        Path("llama-server"),
    ]
    for d in extra_dirs or []:
        local_candidates.extend([d / "llama-server.exe", d / "llama-server"])
    for cand in local_candidates:
        if cand.is_file():
            return cand.resolve()

    which_bin = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if which_bin:
        return Path(which_bin)

    # Respect empty PATH in isolated environments/tests.
    if not os.environ.get("PATH"):
        return None

    common_candidates: list[Path] = []
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        prog_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        common_candidates.extend(
            [
                local_app / "Microsoft" / "WinGet" / "Links" / "llama-server.exe",
                prog_files / "llama.cpp" / "llama-server.exe",
                Path.home() / "scoop" / "shims" / "llama-server.exe",
            ]
        )
    else:
        common_candidates.extend(
            [
                Path("/opt/homebrew/bin/llama-server"),
                Path("/usr/local/bin/llama-server"),
                Path.home() / ".local" / "bin" / "llama-server",
            ]
        )
    for cand in common_candidates:
        if cand.is_file():
            return cand
    return None


def _rank_gguf(p: Path) -> tuple[int, float]:
    nm = p.name.lower()
    tier = 0
    if "v2" in nm and "q4_k_m" in nm:
        tier = 8
    elif "v2" in nm and "q8_0" in nm:
        tier = 7
    elif ("final" in nm or "v1" in nm or "rlcr" in nm or "grpo" in nm) and "q4_k_m" in nm:
        tier = 6
    elif ("final" in nm or "v1" in nm or "rlcr" in nm or "grpo" in nm) and "q8_0" in nm:
        tier = 5
    elif "cooldown" in nm and "q8_0" in nm:
        tier = 4
    elif "q8_0" in nm:
        tier = 3
    elif "q4" in nm:
        tier = 2
    elif "f16" in nm:
        tier = 1
    return (tier, p.stat().st_mtime)


def find_best_gguf(
    explicit: Path | None = None,
    search_dirs: list[Path] | None = None,
) -> Path | None:
    """Resolve the best local TypePatch GGUF across explicit path, ./models, and cache."""
    if explicit is not None:
        return explicit if explicit.is_file() else None

    dirs = (
        list(search_dirs)
        if search_dirs is not None
        else [Path("models"), get_cache_dir()]
    )
    ggufs: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for item in d.glob("*.gguf"):
            resolved = item.resolve()
            if resolved not in seen and "imatrix.gguf" not in resolved.name.lower():
                seen.add(resolved)
                ggufs.append(item)

    if not ggufs:
        return None
    ggufs.sort(key=_rank_gguf, reverse=True)
    return ggufs[0]


def find_calibration_file(search_dirs: list[Path] | None = None) -> Path | None:
    """Locate typepatch_v1_calibration.json in ./models, repo root, or cache directory."""
    dirs = (
        list(search_dirs)
        if search_dirs is not None
        else [Path("models"), Path("."), get_cache_dir()]
    )
    for d in dirs:
        cand = d / CALIBRATION_FILENAME
        if cand.is_file():
            return cand
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def download_v1_artifacts(
    quant: str = "Q4_K_M",
    dest_dir: Path | None = None,
    repo_id: str | None = None,
    verify_sha: bool = True,
    *,
    download_gguf: bool = True,
    download_calib: bool = True,
    force: bool = False,
) -> dict[str, Path]:
    """Download TypePatch v1.0 GGUF + calibration JSON from Hugging Face and verify SHA-256."""
    from huggingface_hub import hf_hub_download

    q_key = quant.upper()
    if q_key not in QUANT_FILENAMES:
        raise ValueError(f"Unsupported quant {quant!r}; expected one of {sorted(QUANT_FILENAMES)}")

    target_dir = (dest_dir or get_cache_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    repo = repo_id or get_hf_repo()
    token = os.environ.get("HF_TOKEN") or None

    gguf_name = QUANT_FILENAMES[q_key]
    out: dict[str, Path] = {}

    sha_path = Path(
        hf_hub_download(
            repo_id=repo,
            filename=SHA256_FILENAME,
            local_dir=str(target_dir),
            force_download=force,
            token=token,
        )
    )
    out["sha256"] = sha_path

    manifest: dict[str, Any] = {}
    if sha_path.is_file():
        try:
            manifest = json.loads(sha_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    if download_calib:
        cal_path = Path(
            hf_hub_download(
                repo_id=repo,
                filename=CALIBRATION_FILENAME,
                local_dir=str(target_dir),
                force_download=force,
                token=token,
            )
        )
        if verify_sha and isinstance(manifest.get(CALIBRATION_FILENAME), dict):
            expected_cal = str(manifest[CALIBRATION_FILENAME].get("sha256") or "").lower()
            if expected_cal:
                actual_cal = sha256_file(cal_path).lower()
                if actual_cal != expected_cal:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {cal_path}: expected {expected_cal}, "
                        f"got {actual_cal}"
                    )
        out["calibration"] = cal_path

    if download_gguf:
        print(
            f"[typepatch] Downloading {repo}/{gguf_name} into {target_dir}...",
            file=sys.stderr,
            flush=True,
        )
        gguf_path = Path(
            hf_hub_download(
                repo_id=repo,
                filename=gguf_name,
                local_dir=str(target_dir),
                force_download=force,
                token=token,
            )
        )
        if verify_sha:
            meta = manifest.get(gguf_name)
            if isinstance(meta, dict) and meta.get("sha256"):
                expected = str(meta["sha256"]).lower()
                actual = sha256_file(gguf_path).lower()
                if actual != expected:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {gguf_path}: expected {expected}, got {actual}"
                    )
        out["gguf"] = gguf_path

    return out


def find_cached_ghidra_extension(search_dirs: list[Path] | None = None) -> Path | None:
    """Locate the newest local or cached Ghidra extension zip."""
    dirs = (
        list(search_dirs)
        if search_dirs is not None
        else [get_cache_dir() / "tools", get_cache_dir()]
    )
    zips: list[Path] = []
    for d in dirs:
        if d.is_dir():
            zips.extend(d.glob("*TypePatch*.zip"))
    if not zips:
        return None
    zips.sort(key=lambda p: (p.name, p.stat().st_mtime), reverse=True)
    return zips[0]


def download_ghidra_extension(
    dest_dir: Path | None = None,
    repo_id: str | None = None,
    force: bool = False,
) -> Path | None:
    """Fetch the latest `tools/*TypePatch*.zip` from Hugging Face into local cache."""
    from huggingface_hub import HfApi, hf_hub_download

    target_dir = (dest_dir or get_cache_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    repo = repo_id or get_hf_repo()
    token = os.environ.get("HF_TOKEN") or None

    files = HfApi(token=token).list_repo_files(repo_id=repo)
    candidates = sorted(
        f for f in files if f.startswith("tools/") and f.endswith(".zip") and "TypePatch" in f
    )
    if not candidates:
        return None
    chosen = candidates[-1]
    downloaded = Path(
        hf_hub_download(
            repo_id=repo,
            filename=chosen,
            local_dir=str(target_dir),
            force_download=force,
            token=token,
        )
    )
    return downloaded if downloaded.is_file() else None
