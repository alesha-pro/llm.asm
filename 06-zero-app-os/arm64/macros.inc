/* macros.inc -- assembler macros shared by more than one module in this directory.
 *
 * Included by zapp_ai.S and frame160.S.  It exists as a file rather than a
 * definition inside zapp_ai.S because gas macros are unit-local: the second module
 * to need LOAD_IMM32 could not see it, and copying the four lines would have left
 * two definitions to keep in step.
 *
 * LOAD_IMM32 rd, val
 *   Materialises a 32-bit constant.  gas's `mov rd, #imm` is a single-instruction
 *   alias that only covers an immediate fitting one MOVZ field, so 24-bit palette
 *   values and anything above 4095 need MOVZ+MOVK.
 *
 *   CAVEAT: this builds 32 bits and nothing more.  A constant at or above 2^32 --
 *   MAX_MAPPED_PA, PHYS_DIRECT_BASE -- comes out as zero with no diagnostic, which
 *   cost a debugging round in round 102 (fact #524).  Those need their own
 *   `movz rd,#lo` + `movk rd,#hi, lsl #32` pair instead.
 */
.macro  LOAD_IMM32 rd, val
    movz  \rd, #(\val & 0xFFFF)
    movk  \rd, #((\val >> 16) & 0xFFFF), lsl #16
.endm
