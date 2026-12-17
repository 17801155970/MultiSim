#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /usr/local/Ascend/cann-9.1.0/set_env.sh
set -u
T="${ASCEND_HOME_PATH}"
"${T}/x86_64-linux/ccec_compiler/bin/bisheng" --npu-arch=dav-3510 -xasc -O3 -std=c++17 \
  -I"${T}/include" -I"${T}/compiler/tikcpp/include" \
  -I"${T}/compiler/ascendc/include/basic_api/impl" \
  -I"${T}/compiler/ascendc/include/basic_api/interface" \
  -I"${T}/compiler/ascendc/include/highlevel_api/impl" \
  -I"${T}/compiler/ascendc/include/highlevel_api/tiling" \
  -I"${T}/compiler/ascendc/impl/aicore/basic_api" \
  -c cv_probe_kernel.cpp -o cv_probe_kernel.o
g++ -O2 -std=c++17 -I"${T}/include" cv_probe_host.cpp cv_probe_kernel.o \
  -L"${T}/lib64" -Wl,-rpath,"${T}/lib64" \
  -lascendcl -lascendc_runtime -lunified_dlog -lmmpa -lc_sec -lprofapi -lplatform \
  -lregister -ltiling_api -lruntime -o cv_probe
