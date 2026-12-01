CC ?= gcc
.PHONY: all test clean
all: libvidot.so
libvidot.so: dot.S
	$(CC) -shared -fPIC -nostdlib -Wl,-z,noexecstack -o $@ $<
test: all
	python3 lab.py --test
clean:
	rm -f libvidot.so
