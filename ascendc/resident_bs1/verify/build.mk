VERIFY := resident_bs1/verify
DG_INC ?= $(shell python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")/deep_gemm/include
CANN_ROOT := $(ASCEND_HOME_PATH)/$(shell uname -m)-linux
VERIFY_INC := $(addprefix -I$(CANN_ROOT)/,asc/include asc/include/adv_api tikcpp/tikcfw tikcpp/tikcfw/impl tikcpp/tikcfw/interface include)

build/resident_verify.o: $(VERIFY)/ep8_tp8_verify.asc $(VERIFY)/flags.rsp $(wildcard $(VERIFY)/*.hpp)
	@mkdir -p build
	$(BISHENG) -O2 --npu-arch=$(ARCH) --cce-aicore-only -std=c++20 -DDG_DEVICE_CODE -I$(DG_INC) $(VERIFY_INC) @$(VERIFY)/flags.rsp -c $< -o $@.rel
	ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file $@.rel -o $@
	python3 audit_mix.py resident_layers_16x_m6_head_kernel $@

build/resident_launch.o: $(VERIFY)/launch.cpp build/resident_verify.o
	$(CXX) -O2 -fPIC -I$(ASCEND_HOME_PATH)/include -c $< -o $@

build/resident_bridge.o: $(VERIFY)/bridge.asc $(wildcard aot/detail/*.hpp)
	@mkdir -p build
	$(BISHENG) $(FLAGS) -O3 -ffp-contract=off -std=c++17 -x asc -c $< -o $@
