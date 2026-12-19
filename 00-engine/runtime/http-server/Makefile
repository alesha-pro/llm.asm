NASM ?= nasm
LD ?= ld
BINARY := build/asm-llm-server

.PHONY: all test q4 test-q4
all: $(BINARY)

build/server.o: server.asm $(wildcard *.inc)
	mkdir -p build
	$(NASM) -Werror -f elf64 -o $@ $<

$(BINARY): build/server.o
	$(LD) -nostdlib -static -z noexecstack -o $@ $<

test: all
	python3 test_server.py $(BINARY)

q4: build/q4-server

build/q4-server.o: server.asm $(wildcard *.inc)
	mkdir -p build
	$(NASM) -DQ4_HTTP -Werror -f elf64 -o $@ $<

build/q4-server: build/q4-server.o
	$(LD) -nostdlib -static -z noexecstack -o $@ $<

test-q4: q4
	python3 -B test_q4.py build/q4-server ./test_q4_peer.py
