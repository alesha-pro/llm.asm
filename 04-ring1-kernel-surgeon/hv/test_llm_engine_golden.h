// ============================================================================
// hv/test_llm_engine_golden.h -- GENERATED (m129), DO NOT EDIT BY HAND.
// Generator: inline python3 (struct '>e' fp16 unpack; math.sqrt).
// fp16_out_bits: exact IEEE binary16 -> binary32 bits (fp16 values are
//   representable in fp32, so the conversion is exact -- nan/inf included).
// sqrt: input rounded to float32 (the C literal), math.sqrt in double,
//   result rounded to float32 bits.  vsqrt.s (correctly rounded) must match
//   bit-exactly; the test verifies that (no double-rounding for sqrt).
// ============================================================================
#pragma once

#define G_FP16_N 28
static const uint16_t G_FP16_IN[G_FP16_N] = { 0x0000u, 0x8000u, 0x0001u, 0x0002u, 0x03FFu, 0x0400u, 0x0401u, 0x0800u, 0x1000u, 0x2000u, 0x2938u, 0x3555u, 0x37FFu, 0x3C00u, 0x3C01u, 0x4000u, 0x4E00u, 0x4FFFu, 0x5B00u, 0x6400u, 0x7B00u, 0x7BFFu, 0x7C00u, 0x7E00u, 0x8000u, 0xC000u, 0xFC00u, 0xFFC0u };
static const uint32_t G_FP16_OUT_BITS[G_FP16_N] = { 0x00000000u, 0x80000000u, 0x33800000u, 0x34000000u, 0x387FC000u, 0x38800000u, 0x38802000u, 0x39000000u, 0x3A000000u, 0x3C000000u, 0x3D270000u, 0x3EAAA000u, 0x3EFFE000u, 0x3F800000u, 0x3F802000u, 0x40000000u, 0x41C00000u, 0x41FFE000u, 0x43600000u, 0x44800000u, 0x47600000u, 0x477FE000u, 0x7F800000u, 0x7FC00000u, 0x80000000u, 0xC0000000u, 0xFF800000u, 0xFFF80000u };

#define G_SQRT_N 18
static const float G_SQRT_IN[G_SQRT_N] = { 0.0f, 1.0f, 4.0f, 9.0f, 0.25f, 2.0f, 65536.0f, 9.99999993922529e-09f, 3.1415927410125732f, 1234.5677490234375f, 0.10000000149011612f, 100000000.0f, 7.0f, 0.5f, 1.0000000272564224e+16f, 123.45600128173828f, 0.0020000000949949026f, 0.0010000000474974513f };
static const uint32_t G_SQRT_OUT_BITS[G_SQRT_N] = { 0x00000000u, 0x3F800000u, 0x40000000u, 0x40400000u, 0x3F000000u, 0x3FB504F3u, 0x43800000u, 0x38D1B717u, 0x3FE2DFC5u, 0x420C8BB1u, 0x3EA1E89Bu, 0x461C4000u, 0x402953FDu, 0x3F3504F3u, 0x4CBEBC20u, 0x4131C6F7u, 0x3D372DBFu, 0x3D0186E3u };
