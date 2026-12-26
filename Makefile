# PaperGraph NMI — Tenstorrent Grayskull C++20 Makefile (tt-metal v0.55.0)
TT_METAL_HOME ?= /home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal
TT_BUILD      ?= $(TT_METAL_HOME)/build_Release

CXX           := /usr/bin/clang++-17
CPM_INCLUDES  := $(addprefix -I,$(wildcard $(TT_METAL_HOME)/.cpmcache/*/*/include))
REFLECT_INC   := $(addprefix -isystem ,$(wildcard $(TT_METAL_HOME)/.cpmcache/reflect/*))

CXXFLAGS := -stdlib=libc++ -std=c++20 -O3 -mavx2 -mfma -fPIC \
            -Wno-deprecated-declarations -Wno-c99-designator -Wno-shift-op-parentheses \
            -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1 \
            -Iinclude \
            -I$(TT_METAL_HOME)/ttnn \
            -I$(TT_METAL_HOME)/ttnn/cpp \
            -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/deprecated \
            -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/experimental/tt_lib \
            -I$(TT_METAL_HOME)/tt_metal \
            -I$(TT_METAL_HOME)/tt_metal/api \
            -I$(TT_METAL_HOME)/tt_metal/include \
            -I$(TT_METAL_HOME)/tt_metal/hostdevcommon/api \
            -I$(TT_METAL_HOME)/tt_metal/third_party/umd/device/api \
            $(CPM_INCLUDES) \
            -isystem $(TT_METAL_HOME)/tt_metal/third_party/tracy/public \
            $(REFLECT_INC)

LDFLAGS := -stdlib=libc++ -lc++ -lc++abi \
           -Wl,-rpath,$(TT_BUILD)/lib \
           -Wl,-rpath,$(TT_BUILD)/ttnn \
           -Wl,-rpath,$(TT_BUILD)/tt_metal \
           -Wl,-rpath,$(TT_BUILD)/tt_metal/third_party/umd/device \
           $(TT_BUILD)/lib/_ttnn.so \
           $(TT_BUILD)/lib/libtt_metal.so \
           $(TT_BUILD)/lib/libdevice.so \
           -ldl -lpthread -latomic

.PHONY: all bench coprocessor kernels-bench kernels-bench-tt test-adversarial clean

all: bin/bench_phase1_encoders bin/gs_nmi_coprocessor bin/bench_custom_kernels

bin:
	mkdir -p bin

bin/bench_phase1_encoders: src/bench_phase1_encoders.cpp include/gs_bert_encoder.hpp include/gs_safetensors.hpp include/gs_wordpiece.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_phase1_encoders.cpp $(LDFLAGS)

bin/gs_nmi_coprocessor: src/gs_nmi_coprocessor.cpp include/gs_bert_encoder.hpp include/gs_custom_kernels.hpp include/gs_safetensors.hpp include/gs_wordpiece.hpp | bin
	$(CXX) $(CXXFLAGS) -mf16c -DPGNMI_WITH_TT_METAL=1 -o $@ src/gs_nmi_coprocessor.cpp $(LDFLAGS)

# Portable C++20 AVX2/F16C/FMA custom-kernel parity + SIMD benchmark (no tt-metal required)
bin/bench_custom_kernels: src/bench_custom_kernels.cpp include/gs_abtt_simd.hpp include/gs_custom_kernels.hpp | bin
	$(CXX) -std=c++20 -O3 -mavx2 -mf16c -mfma -Wall -Wextra -Iinclude -o $@ src/bench_custom_kernels.cpp -lm

# Full tt-metal v0.55.0 linked build verifying custom Grayskull RISC-V Tensix kernel host launcher
bin/bench_custom_kernels_tt: src/bench_custom_kernels.cpp include/gs_abtt_simd.hpp include/gs_custom_kernels.hpp | bin
	$(CXX) $(CXXFLAGS) -mf16c -DPGNMI_WITH_TT_METAL=1 -o $@ src/bench_custom_kernels.cpp $(LDFLAGS)

kernels-bench: bin/bench_custom_kernels
	./bin/bench_custom_kernels

kernels-bench-tt: bin/bench_custom_kernels_tt
	./bin/bench_custom_kernels_tt

bin/test_adversarial_cpp: tests/test_adversarial_cpp.cpp include/gs_abtt_simd.hpp include/gs_custom_kernels.hpp include/gs_wordpiece.hpp | bin
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -mavx2 -mf16c -mfma -Wall -Wextra -Iinclude -o $@ tests/test_adversarial_cpp.cpp -lm

test-adversarial: bin/test_adversarial_cpp
	./bin/test_adversarial_cpp

clean:
	rm -rf bin/*
