#!/bin/bash
# Deploy the current work tree to a K1 board and run the smoke checks there.
#
# Usage (from the repository root on the build host):
#     bash testing/riscv/k1/deploy_k1.sh [user@host] [remote_dir]
#
# Neither rsync nor a git checkout is assumed on the board: the tree is streamed
# as a tar over ssh.  build/, 3rdparty/ and .git are excluded, so the board's
# existing build artefacts (libtilelang.so, tvm_ffi, cython wrapper) and the
# already-synced TVM sources are left untouched.
#
# What it runs on the board, in order:
#   1. tilelang.riscv.doctor            (board/toolchain/python pre-flight)
#   2. the three unit-test files below  (targets, toolchain flags, torch shim)
#   3. run_k1_verify.sh is NOT run here -- it compiles kernels and takes ~10 min
set -euo pipefail

TARGET=${1:-huawei@k1}
REMOTE_DIR=${2:-tilelang-k1}
REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO_ROOT"

echo "== deploy $REPO_ROOT -> $TARGET:$REMOTE_DIR"
tar cf - \
  --exclude='./.git' --exclude='./3rdparty' --exclude='./build' \
  --exclude='__pycache__' --exclude='*.pyc' \
  . | ssh "$TARGET" "mkdir -p ~/$REMOTE_DIR && tar xf - -C ~/$REMOTE_DIR"

echo "== smoke checks on $TARGET"
ssh "$TARGET" "REMOTE_DIR=$REMOTE_DIR bash -s" <<'EOS'
set -e
cd ~/"$REMOTE_DIR"
export LD_LIBRARY_PATH=$HOME/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TL_RISCV_OPENBLAS=$HOME/local/lib/libopenblas.so.0
export PYTHONPATH=$PWD
PY=$HOME/venv/bin/python
$PY -m tilelang.riscv.doctor | tail -n 4
for t in test_riscv_targets.py test_riscv_toolchain.py test_torch_compat.py; do
  echo "-- $t"
  $PY testing/riscv/k1/$t 2>&1 | tail -n 3
done
EOS
echo "== deploy ok"
