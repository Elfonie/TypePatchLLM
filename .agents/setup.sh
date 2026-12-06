#!/usr/bin/env bash
set -euo pipefail

# Idempotent, non-interactive cloud development environment setup for TypePatchLLM.
# Installs system cross-compilers, xwin (Windows x64 CRT/SDK), Headless Ghidra 12.2 + JDK 25,
# llama.cpp (convert_hf_to_gguf.py + gguf-py), and a repo-local uv .venv with the Python ML/RE stack.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DIR="${HOME}/.local"
BIN_DIR="${LOCAL_DIR}/bin"
OPT_DIR="${LOCAL_DIR}/opt"
GHIDRA_HOME="${LOCAL_DIR}/ghidra"
LLAMA_CPP_DIR="${LOCAL_DIR}/llama.cpp"
XWIN_DIR="${LOCAL_DIR}/xwin"
VENV_DIR="${REPO_DIR}/.venv"

XWIN_VERSION="0.10.0"
GHIDRA_RELEASE="Ghidra_12.2_build"
GHIDRA_DIR_NAME="ghidra_12.2_PUBLIC"
GHIDRA_ZIP="ghidra_12.2_PUBLIC_20261016.zip"

mkdir -p "${BIN_DIR}" "${OPT_DIR}"

# 1. Strip non-interactive early-return guard from ~/.bashrc so non-interactive shells load exports.
sed -i '/case \$- in/,/esac/d' "${HOME}/.bashrc" 2>/dev/null || true

# 2. System packages: cross-compilers (x64/arm64 ELF, lld/clang-cl), build tools, OpenJDK 25 for Ghidra 12.2.
APT_PKGS=(
  clang
  lld
  g++-aarch64-linux-gnu
  binutils-aarch64-linux-gnu
  ninja-build
  cmake
  unzip
  pkg-config
  openjdk-25-jdk-headless
)

MISSING_PKGS=()
for pkg in "${APT_PKGS[@]}"; do
  if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
    MISSING_PKGS+=("${pkg}")
  fi
done

if (( ${#MISSING_PKGS[@]} > 0 )); then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
fi

# Ensure `clang-cl` is available on PATH (Ubuntu ships versioned clang-cl-18).
if ! command -v clang-cl >/dev/null 2>&1; then
  CLANG_CL_BIN="$(compgen -G '/usr/bin/clang-cl-*' | sort -V | tail -n 1 || true)"
  if [[ -n "${CLANG_CL_BIN}" ]]; then
    ln -sfn "${CLANG_CL_BIN}" "${BIN_DIR}/clang-cl"
  fi
fi

# 3. xwin + Windows x86_64 CRT/SDK headers & libs (for clang-cl + lld-link PE/PDB compilation).
if [[ ! -x "${BIN_DIR}/xwin" ]]; then
  XWIN_TMP="$(mktemp -d)"
  trap 'rm -rf "${XWIN_TMP}"' EXIT
  curl -fsSL "https://github.com/Jake-Shadle/xwin/releases/download/${XWIN_VERSION}/xwin-${XWIN_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
    | tar -xz -C "${XWIN_TMP}"
  mv "${XWIN_TMP}/xwin-${XWIN_VERSION}-x86_64-unknown-linux-musl/xwin" "${BIN_DIR}/xwin"
  chmod +x "${BIN_DIR}/xwin"
  rm -rf "${XWIN_TMP}"
  trap - EXIT
fi

if [[ ! -d "${XWIN_DIR}/crt" || ! -d "${XWIN_DIR}/sdk" ]]; then
  mkdir -p "${XWIN_DIR}"
  "${BIN_DIR}/xwin" --accept-license --arch x86_64 --cache-dir /tmp/xwin-cache splat --output "${XWIN_DIR}"
  rm -rf /tmp/xwin-cache
fi

# 4. Headless Ghidra 12.2 (Apache-2.0, requires JDK 25).
if [[ ! -x "${GHIDRA_HOME}/support/analyzeHeadless" ]]; then
  GHIDRA_TMP_ZIP="/tmp/${GHIDRA_ZIP}"
  curl -fsSL -o "${GHIDRA_TMP_ZIP}" \
    "https://github.com/NationalSecurityAgency/ghidra/releases/download/${GHIDRA_RELEASE}/${GHIDRA_ZIP}"
  rm -rf "${OPT_DIR}/${GHIDRA_DIR_NAME}"
  unzip -q -o "${GHIDRA_TMP_ZIP}" -d "${OPT_DIR}"
  rm -f "${GHIDRA_TMP_ZIP}"
  ln -sfn "${OPT_DIR}/${GHIDRA_DIR_NAME}" "${GHIDRA_HOME}"
fi

# 5. llama.cpp (convert_hf_to_gguf.py + matching gguf-py).
if [[ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]]; then
  rm -rf "${LLAMA_CPP_DIR}"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
fi

# 6. Python uv .venv (repo-local, excluded locally from git status).
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${BIN_DIR}:${PATH}"
fi

if [[ -d "${REPO_DIR}/.git/info" ]]; then
  grep -qxF '.venv' "${REPO_DIR}/.git/info/exclude" 2>/dev/null || echo '.venv' >> "${REPO_DIR}/.git/info/exclude"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  uv venv --python 3.12 "${VENV_DIR}"
fi

uv pip install --quiet --python "${VENV_DIR}/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch transformers sentencepiece safetensors accelerate huggingface-hub numpy scipy \
  tree-sitter tree-sitter-c tree-sitter-cpp \
  jsonschema pydantic pytest ruff mypy \
  llguidance \
  angr openvino python-docx datasketch

# Sync gguf from the local llama.cpp checkout so convert_hf_to_gguf.py always matches.
uv pip install --quiet --python "${VENV_DIR}/bin/python" "${LLAMA_CPP_DIR}/gguf-py"

# 7. Persist environment variables and PATH idempotently in ~/.bashrc.
add_bashrc() {
  grep -qxF "$1" "${HOME}/.bashrc" || echo "$1" >> "${HOME}/.bashrc"
}

add_bashrc 'export JAVA_HOME="/usr/lib/jvm/java-25-openjdk-amd64"'
add_bashrc "export GHIDRA_HOME=\"${GHIDRA_HOME}\""
add_bashrc "export LLAMA_CPP_DIR=\"${LLAMA_CPP_DIR}\""
add_bashrc "export XWIN_DIR=\"${XWIN_DIR}\""
add_bashrc "export VIRTUAL_ENV=\"${VENV_DIR}\""
add_bashrc "export PATH=\"${VENV_DIR}/bin:${BIN_DIR}:${GHIDRA_HOME}/support:\$PATH\""

if [[ -f "${REPO_DIR}/pyproject.toml" ]]; then
  uv pip install --quiet --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_DIR}"
fi
