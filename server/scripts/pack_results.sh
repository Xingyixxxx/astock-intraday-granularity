#!/bin/bash
# Pack finished experiments for download: one runs/<exp> -> results_<exp>.tar.xz each, plus exports/, into $OUT.
#   bash scripts/pack_results.sh i5_nom d_only_nom lgb_d       # ROOT=/root/autodl-tmp, OUT=$ROOT/pack by default
# Unpack on the other machine inside its data folder:  tar -xJf results_i5_nom.tar.xz   (-> runs/i5_nom/...)
ROOT=${ROOT:-/root/autodl-tmp}; OUT=${OUT:-$ROOT/pack}; mkdir -p "$OUT"
pack() {  # name, paths relative to ROOT
  local n=$1; shift
  tar -C "$ROOT" -cf - "$@" | xz -T6 -4 > "$OUT/$n.tar.xz.tmp" && mv "$OUT/$n.tar.xz.tmp" "$OUT/$n.tar.xz" \
    && echo "$(date '+%T') $n.tar.xz $(du -h "$OUT/$n.tar.xz" | cut -f1)"
}
for e in "$@"; do pack "results_$e" "runs/$e"; done
pack results_exports exports
(cd "$OUT" && sha256sum *.tar.xz > SHA256SUMS)
echo "$(date '+%T') packed into $OUT"
