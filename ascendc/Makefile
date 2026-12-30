# Offline AscendC build. Python generates stream wrappers and audits device ELFs.
BISHENG ?= bisheng
ARCH ?= dav-3510
FLAGS := -fPIC --npu-arch=$(ARCH)
LIB := libdsv41_ascendc_aot.so
DESTDIR ?= ../src/dsv41_kernels
SOURCES := $(sort $(wildcard aot/*.asc vector/*/*.asc))
OBJECTS := $(patsubst %.asc,build/%.o,$(SOURCES))

.PHONY: all check check-vector install clean
all: $(LIB)
include resident_bs1/verify/build.mk

$(filter build/aot/%,$(OBJECTS)): $(wildcard aot/*.hpp aot/detail/*.hpp)
build/aot/decoder_layer.o: dsv41_ascendc_aot.h $(wildcard aot/decoder_layer/*.hpp)
build/aot/track_f_draft_w4a8.o: aot/track_f.asc
build/aot/local_fp4_moe.o build/aot/track_f_draft_w4a8.o build/resident_verify_w4a8_m6.o build/resident_verify_w4a8_m8.o: w4a8_lut.hpp
build/aot/track_f.o build/aot/track_f_draft_w4a8.o: dsv41_ascendc_aot.h $(wildcard aot/track_f/*.hpp)
$(filter build/vector/%,$(OBJECTS)): $(wildcard vector/*.hpp vector/*/*.hpp vector/*/detail/*.hpp)
build/vector/engram/%.o build/vector/moe/%.o build/vector/setup/%.o: EXTRA = -std=c++17 -ffp-contract=off

SPEC := vector/spec_decode
WIDE_SPEC := $(addprefix $(SPEC)/,staging greedy markov expand)
OBJECTS += $(addprefix build/,$(addsuffix _t7.o,$(WIDE_SPEC)))
build/$(SPEC)/%_t7.asc: $(SPEC)/%.asc $(SPEC)/build.py
	@mkdir -p $(@D)
	python3 $(SPEC)/build.py $< $@
build/$(SPEC)/%.asc: $(SPEC)/%.asc $(SPEC)/build.py
	@mkdir -p $(@D)
	python3 $(SPEC)/build.py $< $@

$(filter build/$(SPEC)/%,$(OBJECTS)): build/$(SPEC)/%.o: build/$(SPEC)/%.asc Makefile
	$(BISHENG) $(FLAGS) -O3 -fno-exceptions -Wno-deprecated-declarations -ffp-contract=off -I$(SPEC) -x asc -c $< -o $@

build/%.o: %.asc Makefile
	@mkdir -p $(@D)
	$(BISHENG) $(FLAGS) $(EXTRA) -O3 -fomit-frame-pointer -fno-exceptions -fno-math-errno -Wno-deprecated-declarations -x asc -c $< -o $@

# SIMD and SIMT code-generation checks for the Engram and MoE vector kernels.
DEVICE := $(patsubst %.asc,build/%.device.o,$(wildcard vector/engram/*.asc vector/moe/*.asc))
$(DEVICE): build/%.device.o: %.asc Makefile $(wildcard vector/*.hpp vector/*/*.hpp)
	@mkdir -p $(@D)
	$(BISHENG) $(FLAGS) -std=c++17 -O3 -ffp-contract=off -fno-math-errno -fno-exceptions --cce-aicore-only -x asc -c $< -o $@

check-vector: $(DEVICE)
	python3 vector/audit.py $^

$(LIB): $(OBJECTS) build/resident_launch.o build/resident_bridge.o Makefile
	$(BISHENG) $(FLAGS) -shared -o $@ $(OBJECTS) build/resident_launch.o build/resident_bridge.o -L$(ASCEND_HOME_PATH)/lib64 -lascendcl -lm

check: $(LIB) dsv41_ascendc_aot.h
	@deps="$$(readelf -d $<)" && ! echo "$$deps" | grep -i cannbot
	@symbols="$$(nm -D $<)" && ! echo "$$symbols" | grep -i cannbot
	@grep -Eo 'dsv41_[[:alnum:]_]+_v1[(]' dsv41_ascendc_aot.h | tr -d '(' > build/names
	@grep -hoE 'dsv41_[[:alnum:]_]+_v1_abi[(]' vector/*/*.asc | sed 's/_abi(//' >> build/names
	@grep -hoE '__global__ __aicore__ void [[:alnum:]_]+[(]' $(SPEC)/*.asc | sed 's/.* void \(.*\)(/dsv41_\1_v1/' >> build/names
	@grep -hoE '__global__ __aicore__ void [[:alnum:]_]+[(]' $(addsuffix .asc,$(WIDE_SPEC)) | sed 's/.* void \(.*\)(/dsv41_\1_t7_v1/' >> build/names
	@awk '{print; print $$0 "_abi"}' build/names | LC_ALL=C sort > build/expected
	@nm -D --defined-only $< | awk '$$2 == "T" && $$3 ~ /^dsv41_.*_v1(_abi)?$$/ {print $$3}' | LC_ALL=C sort > build/actual
	@test "$$(sort -u build/names | wc -l)" = 368
	diff -u build/expected build/actual
	python3 check_abi.py $<
	python3 vector/spec_decode/audit.py $(OBJECTS) $<

install: check
	install -Dm755 $(LIB) $(DESTDIR)/$(LIB)

clean:
	$(RM) build/resident_verify_w4a?_m?.o* build/prefill_w4a8.o* build/resident_verify.o build/resident_verify.o.rel build/resident_launch.o build/resident_bridge.o $(DEVICE) $(OBJECTS) $(patsubst $(SPEC)/%,build/$(SPEC)/%,$(wildcard $(SPEC)/*.asc)) $(LIB) build/names build/actual build/expected
