#!/usr/bin/env bash
# 请source本文件；复用已安装的Atom环境，不自动安装或升级依赖。
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "请执行：source ./activate.sh"
    exit 1
fi
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    if declare -F deactivate >/dev/null; then deactivate; else
        echo "当前venv未正确激活，请打开新终端后重试。"
        return 1
    fi
fi
drink_demo_conda_root="${DRINK_SORTING_CONDA_ROOT:-$HOME/miniforge3}"
source "$drink_demo_conda_root/etc/profile.d/conda.sh" || return 1
conda activate Atom || return 1
hash -r
python -c 'import sys; print("Python:", sys.executable)'
