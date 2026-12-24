#ifndef AURORA_MTX_SIMD_H
#define AURORA_MTX_SIMD_H
/* aleks2 (1.2.2): the 3x4 matrix product a row at a time, with GCC/Clang vector extensions (NEON on the Switch, SSE on
 * the host tests). The same sums as the scalar code, whose compiled form is about 80 instructions of scalar loads and
 * multiplies: the compiler cannot vectorize it, since the output may alias an input. Here everything is read before
 * anything is written, so any aliasing is fine. */
#include <dolphin/mtx.h>

#if defined(__GNUC__)
#define AURORA_MTX_SIMD 1
typedef float MtxV4 __attribute__((vector_size(16)));
typedef float MtxV4U __attribute__((vector_size(16), aligned(4), may_alias));

static inline MtxV4 mtx_load_row(const f32* row) { return *(const MtxV4U*)row; }
static inline void mtx_store_row(f32* row, MtxV4 value) { *(MtxV4U*)row = value; }

static inline MtxV4 mtx_concat_row(const f32* a, MtxV4 b0, MtxV4 b1, MtxV4 b2) {
  const MtxV4 translation = {0.0f, 0.0f, 0.0f, a[3]};
  return translation + (b2 * a[2] + (b0 * a[0] + b1 * a[1]));
}

static inline void mtx_concat(const Mtx a, const Mtx b, Mtx ab) {
  const MtxV4 b0 = mtx_load_row(b[0]);
  const MtxV4 b1 = mtx_load_row(b[1]);
  const MtxV4 b2 = mtx_load_row(b[2]);
  const MtxV4 r0 = mtx_concat_row(a[0], b0, b1, b2);
  const MtxV4 r1 = mtx_concat_row(a[1], b0, b1, b2);
  const MtxV4 r2 = mtx_concat_row(a[2], b0, b1, b2);
  mtx_store_row(ab[0], r0);
  mtx_store_row(ab[1], r1);
  mtx_store_row(ab[2], r2);
}

static inline void mtx_copy(const Mtx src, Mtx dst) {
  const MtxV4 r0 = mtx_load_row(src[0]);
  const MtxV4 r1 = mtx_load_row(src[1]);
  const MtxV4 r2 = mtx_load_row(src[2]);
  mtx_store_row(dst[0], r0);
  mtx_store_row(dst[1], r1);
  mtx_store_row(dst[2], r2);
}
#endif
#endif
