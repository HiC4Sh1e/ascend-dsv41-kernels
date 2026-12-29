VERIFY := resident_bs1/verify
DG_INC ?= $(shell python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")/deep_gemm/include
CANN_ROOT := $(ASCEND_HOME_PATH)/$(shell uname -m)-linux
VERIFY_INC := $(addprefix -I$(CANN_ROOT)/,asc/include asc/include/adv_api tikcpp/tikcfw tikcpp/tikcfw/impl tikcpp/tikcfw/interface include)
VERIFY_DEPS := $(VERIFY)/ep8_tp8_verify.asc $(VERIFY)/flags.rsp $(wildcard $(VERIFY)/*.hpp)

build/resident_verify_w4a4_m6.o: VERIFY_M = 6
build/resident_verify_w4a4_m8.o: VERIFY_M = 8
build/resident_verify_w4a8_m6.o: VERIFY_M = 6
build/resident_verify_w4a8_m6.o: VERIFY_MODE = -DDSV41_ROUTED_W4A8
build/resident_verify_w4a8_m8.o: VERIFY_M = 8
build/resident_verify_w4a8_m8.o: VERIFY_MODE = -DDSV41_ROUTED_W4A8

RESIDENT_VERIFY_ELFS := build/resident_verify_w4a4_m6.o build/resident_verify_w4a4_m8.o \
	build/resident_verify_w4a8_m6.o build/resident_verify_w4a8_m8.o

$(RESIDENT_VERIFY_ELFS): $(VERIFY_DEPS)
	@mkdir -p build
	$(BISHENG) -O2 --npu-arch=$(ARCH) --cce-aicore-only -std=c++20 -DRESIDENT_VERIFY_M=$(VERIFY_M) $(VERIFY_MODE) -DDG_DEVICE_CODE -I$(DG_INC) $(VERIFY_INC) @$(VERIFY)/flags.rsp -c $< -o $@.rel
	ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file $@.rel -o $@
	python3 audit_mix.py resident_layers_16x_m$(VERIFY_M)_head_kernel $@

build/resident_verify.o: build/resident_verify_w4a4_m6.o
	cp -f $< $@

build/prefill_w4a8.o: aot/prefill_fp4_moe.asc aot/prefill_w4a8.hpp $(VERIFY)/flags.rsp $(wildcard $(VERIFY)/*.hpp)
	@mkdir -p build
	$(BISHENG) -O2 --npu-arch=$(ARCH) --cce-aicore-only -std=c++20 -DDSV41_ROUTED_W4A8 -DDG_DEVICE_CODE -I$(VERIFY) -I$(DG_INC) $(VERIFY_INC) @$(VERIFY)/flags.rsp -c $< -o $@.rel
	ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file $@.rel -o $@
	python3 audit_mix.py prefill_w4a8 $@

build/resident_launch.o: $(VERIFY)/launch.cpp $(RESIDENT_VERIFY_ELFS) build/prefill_w4a8.o
	$(CXX) -O2 -fPIC -I$(ASCEND_HOME_PATH)/include -c $< -o $@

build/resident_bridge.o: $(VERIFY)/bridge.asc $(wildcard aot/detail/*.hpp)
	@mkdir -p build
	$(BISHENG) $(FLAGS) -O3 -ffp-contract=off -std=c++17 -x asc -c $< -o $@
