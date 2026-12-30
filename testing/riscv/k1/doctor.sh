#!/bin/bash
# Pre-flight wrapper for a RISC-V board that also works when numpy is broken.
#
#     bash testing/riscv/k1/doctor.sh
#
# `python -m tilelang.riscv.doctor` is the real check, but importing the
# package needs numpy, and a board whose numpy cannot find libblas.so.3 fails
# there with a numpy traceback before doctor gets to print its own advice.
# This wrapper isolates that case: if numpy does not import, it says what to
# export and stops; otherwise it hands over to the doctor module.
set -u

PY=${PY:-$HOME/venv/bin/python}
REPO=${REPO:-$HOME/tilelang-k1}
cd "$REPO" || exit 1
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-$HOME/local/lib}
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}

if ! np_err=$("$PY" -c "import numpy" 2>&1); then
  echo "numpy cannot be imported, so TileLang cannot either." >&2
  echo "hint: export LD_LIBRARY_PATH=\$HOME/local/lib   (libblas.so.3 lives there)" >&2
  echo "$np_err" | tail -n 5 >&2
  exit 1
fi

exec "$PY" -m tilelang.riscv.doctor "$@"
