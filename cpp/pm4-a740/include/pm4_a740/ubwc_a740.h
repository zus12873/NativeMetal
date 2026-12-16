/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Adreno 740 (0x43050a01) UBWC 4.0 Macrotile & Flag-Buffer Layout Calculator (C11/C++20/ObjC++ ABI).
 * Exact byte-for-byte match to pinned Mesa 85fda3b36405 (`fd6_layout.c`, `fd6_view.cc`) and
 * real-silicon A740 golden captures (`01_desktop_idle__pid169__sub1.txt:804,995`).
 *
 * BO Layout Convention (zero schema ABI change):
 *   - Flag/metadata plane lives at offset 0 (`flag_va = bo_va`, 4 KiB-aligned)
 *   - Macrotile pixel plane lives immediately after (`pixel_va = bo_va + flag_total_bytes`, 4 KiB-aligned)
 *   - `stride_bytes` equals `pixel_pitch` (macrotile-aligned row pitch)
 *   - `size_bytes >= total_bo_bytes` (`flag_total_bytes + pixel_layer_size * layers`)
 */
#ifndef NATIVE_METAL_UBWC_A740_H
#define NATIVE_METAL_UBWC_A740_H

#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_A740_UBWC_MIN_WIDTH           UINT32_C(16)
#define NM_A740_UBWC_BASE_ALIGN          UINT32_C(4096)
#define NM_A740_UBWC_FLAG_PITCH_ALIGN    UINT32_C(64)
#define NM_A740_UBWC_FLAG_HEIGHT_ALIGN   UINT32_C(16)
#define NM_A740_UBWC_FLAG_MIP_H_ALIGN    UINT32_C(64)
#define NM_A740_UBWC_FLAG_PLANE_ALIGN    UINT32_C(4096)
#define NM_A740_UBWC_UNCOMPRESSED_BYTE   UINT8_C(0xFF)
#define NM_A740_UBWC_MAX_MIP_LEVELS      UINT32_C(15)

typedef struct NmA740Ubwc4Layout {
    uint32_t block_width;
    uint32_t block_height;
    uint32_t cpp;
    uint32_t pitchalign_rel;
    uint32_t pixel_pitch;
    uint32_t pixel_height_aligned;
    uint32_t pixel_layer_size;
    uint64_t pixel_offset;
    uint32_t flag_pitch;
    uint32_t flag_height_aligned;
    uint32_t flag_layer_size;
    uint64_t flag_total_bytes;
    uint32_t flag_logw;
    uint32_t flag_logh;
    uint32_t flag_pitch_reg_val;
    uint64_t total_bo_bytes;
} NmA740Ubwc4Layout;

typedef struct NmA740Ubwc4MipLayout {
    NmA740Ubwc4Layout base;
    uint32_t width0;
    uint32_t height0;
    uint32_t mip_levels;
    uint32_t layers;
    uint32_t pixel_level_offset[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_pitch[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_size[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t pixel_level_height_aligned[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_offset[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_pitch[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t flag_level_size[NM_A740_UBWC_MAX_MIP_LEVELS];
} NmA740Ubwc4MipLayout;

/* Query A740 UBWC 4.0 format geometry (block size, cpp, pitch/height alignments) for any mip width. */
NmEmitStatus nm_a740_ubwc4_format_info(uint16_t pixel_format,
                                       uint32_t sample_count,
                                       uint32_t *out_bw,
                                       uint32_t *out_bh,
                                       uint32_t *out_cpp,
                                       uint32_t *out_pitchalign_rel,
                                       uint32_t *out_height_align);

/* Compute exact Adreno 740/750 UBWC 4.0 multi-mip (TILE_ALL) macrotile + flag layout matching
 * pinned Mesa 85fda3b36405 (`fd6_layout.c:167-396`, `fd6_view.cc:198-339`). */
NmEmitStatus nm_a740_compute_ubwc4_mip_layout(uint32_t width,
                                              uint32_t height,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t mip_levels,
                                              uint32_t layers,
                                              NmA740Ubwc4MipLayout *out_mip_layout);

/* Resolve and validate a UBWC 4.0 render-pass attachment (either explicit per-mip/per-slice
 * `NM_ATT_FLAG_HAS_EXPLICIT_UBWC`, legacy depth-array `NM_ATT_FLAG_HAS_UBWC_SLICE`, or single-mip). */
NmEmitStatus nm_a740_resolve_att_ubwc4(const NmRenderPassAttachmentDesc *att,
                                       uint32_t sample_count,
                                       uint64_t *out_pixel_va,
                                       uint64_t *out_flag_va,
                                       NmA740Ubwc4Layout *out_layout);

/* Compute exact Adreno 740 UBWC 4.0 macrotile + flag metadata layout.
 * Returns NM_EMIT_ERR_UNSUPPORTED_FEATURE for ineligible formats/widths/samples. */
NmEmitStatus nm_a740_compute_ubwc4_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA740Ubwc4Layout *out_layout);

/* Validate an existing UBWC 4.0 surface BO (4 KiB base VA, exact macrotile pitch,
 * and sufficient backing size when check_size != 0) and compute its layout. */
NmEmitStatus nm_a740_validate_ubwc4_surface(uint64_t bo_va,
                                            uint64_t size_bytes,
                                            uint32_t check_size,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t stride_bytes,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t mip_levels,
                                            uint32_t layers,
                                            NmA740Ubwc4Layout *out_layout);

typedef struct NmA740Tiled63Layout {
    uint32_t cpp;
    uint32_t pitchalign_rel;
    uint32_t pitch_align_bytes;
    uint32_t height_align;
    uint32_t pixel_pitch;
    uint32_t pixel_height_aligned;
    uint32_t layer_size;
    uint64_t total_bo_bytes;
} NmA740Tiled63Layout;

/* Compute exact Adreno 740 non-UBWC macrotiled (TILE6_3) layout matching Mesa 85fda3b36405
 * `fd6_layout.c:78-92` (`fdl6_tile_alignment`: base_align=4096, height_align=16/32,
 * pitch_align=64*cpp). Required on A740 HW for non-UBWC Depth/Stencil (TILE6_LINEAR D/S
 * is unsupported by A740 HW per fd6_layout.c:158,163 and tu_cmd_buffer.cc:798). */
NmEmitStatus nm_a740_compute_tiled63_layout(uint32_t width,
                                            uint32_t height,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t layers,
                                            NmA740Tiled63Layout *out_layout);

/* Validate an existing TILE6_3 surface BO (4 KiB base VA, exact macrotile pitch,
 * and sufficient backing size when check_size != 0) and compute its layout. */
NmEmitStatus nm_a740_validate_tiled63_surface(uint64_t bo_va,
                                              uint64_t size_bytes,
                                              uint32_t check_size,
                                              uint32_t width,
                                              uint32_t height,
                                              uint32_t stride_bytes,
                                              uint16_t pixel_format,
                                              uint32_t sample_count,
                                              uint32_t layers,
                                              NmA740Tiled63Layout *out_layout);

/* Compute the separate TILE6_3 1B/px*samples stencil plane offset (4 KiB-aligned after the
 * depth plane) and layout inside a combined NM_FMT_DEPTH32_FLOAT_STENCIL8 TILE6_3 slice. */
NmEmitStatus nm_a740_compute_d32s8_stencil_plane(uint32_t width,
                                                 uint32_t height,
                                                 uint32_t depth_stride_bytes,
                                                 uint32_t sample_count,
                                                 uint64_t *out_stencil_offset,
                                                 NmA740Tiled63Layout *out_stencil_layout);

/* Compute the separate TILE6_3 1B/px*samples stencil plane offset (4 KiB-aligned after the
 * UBWC 4.0 flag + D32F pixel planes) inside a combined NM_FMT_DEPTH32_FLOAT_STENCIL8 UBWC_4 BO. */
NmEmitStatus nm_a740_compute_d32s8_stencil_plane_ubwc(uint32_t width,
                                                      uint32_t height,
                                                      uint32_t sample_count,
                                                      uint64_t *out_stencil_offset,
                                                      NmA740Tiled63Layout *out_stencil_layout);

#define NM_A740_TILED63_MAX_MIP_LEVELS UINT32_C(15)

/* Exact Adreno 740 non-UBWC macrotiled (TILE6_3) depth/stencil mipmap + array-layer layout
 * matching pinned Mesa 85fda3b36405 (`fd6_layout.c:163-348`, `freedreno_layout.h:189-238`,
 * `fd6_view.cc:252-279`). Depth/stencil surfaces set `tile_all = true`, so every mip level
 * `0..mip_levels-1` stays `TILE6_3` (`TEX_MEMOBJ_3_TILE_ALL`). Combined D32F_S8 stores the
 * S8 mip pyramid right after the 4 KiB-aligned D32F mip pyramid inside each array slice,
 * staying 100% bit-identical to single-mip `nm_a740_compute_tiled63_layout` when `mips == 1`. */
typedef struct NmA740Tiled63MipLayout {
    uint32_t width0;
    uint32_t height0;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t sample_count;
    uint32_t cpp;
    uint32_t pitchalign_rel;
    uint32_t pitch_align_bytes;
    uint32_t height_align;
    uint32_t level_offset[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t level_pitch[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t level_size[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t depth_layer_size;
    uint32_t stencil_plane_offset;
    uint32_t stencil_level_offset[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t stencil_level_pitch[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t stencil_level_size[NM_A740_TILED63_MAX_MIP_LEVELS];
    uint32_t stencil_layer_size;
    uint32_t layer_size;
    uint64_t total_bo_bytes;
} NmA740Tiled63MipLayout;

/* Compute exact Adreno 740 TILE6_3 depth/stencil mipmap layout (honoring an optional
 * macrotile-aligned mip-0 pitch0_override when non-zero). Multi-mip (mip_levels > 1) requires
 * 1x depth/stencil formats (D16, D32F, S8, D32F_S8) with TILE_ALL across all levels. */
NmEmitStatus nm_a740_compute_tiled63_ds_mip_layout_ex(uint32_t width0,
                                                      uint32_t height0,
                                                      uint16_t pixel_format,
                                                      uint32_t sample_count,
                                                      uint32_t mip_levels,
                                                      uint32_t layers,
                                                      uint32_t pitch0_override,
                                                      NmA740Tiled63MipLayout *out_layout);

NmEmitStatus nm_a740_compute_tiled63_ds_mip_layout(uint32_t width0,
                                                   uint32_t height0,
                                                   uint16_t pixel_format,
                                                   uint32_t sample_count,
                                                   uint32_t mip_levels,
                                                   uint32_t layers,
                                                   NmA740Tiled63MipLayout *out_layout);

/* Validate an existing mipmapped TILE6_3 depth/stencil surface BO (4 KiB base VA, macrotile-aligned
 * mip-0 stride_bytes, and sufficient backing size when check_size != 0). */
NmEmitStatus nm_a740_validate_tiled63_mip_surface(uint64_t bo_va,
                                                  uint64_t size_bytes,
                                                  uint32_t check_size,
                                                  uint32_t width0,
                                                  uint32_t height0,
                                                  uint32_t stride_bytes,
                                                  uint16_t pixel_format,
                                                  uint32_t sample_count,
                                                  uint32_t mip_levels,
                                                  uint32_t layers,
                                                  NmA740Tiled63MipLayout *out_layout);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_UBWC_A740_H */
