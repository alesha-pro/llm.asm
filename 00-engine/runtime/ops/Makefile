# The op runtime (README.md). Its graph programs (families/) are NASM source
# that the macros of opg.inc assemble into program bytes; the tests need
# python3.

.PHONY: test-programs

# The graph programs: each family and tests/sample.asm assemble with nasm
# alone and read back whole (tests/opdump.py); sources with errors are refused.
test-programs:
	sh tests/test_programs.sh
