# make -C native -j3; no Maya or hipcc required.
OUT := ../build/native
LOOM_COMPILE ?= $(HOME)/loom/.venv/bin/loom-compile
ROCM ?= $(if $(wildcard $(HOME)/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/include/hip/hip_runtime_api.h),$(HOME)/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel,/opt/rocm)
UNITS := dense experts engram indexer mla mix select batch dfly b6_moe b6_prefix vision_mm vision_attn vision_ops sample prefill_v2 draft_head
.PHONY: all
.DELETE_ON_ERROR:
.SECONDARY:
all: $(OUT)/hy4 $(OUT)/draft_vocab.txt $(UNITS:%=$(OUT)/%.hsaco)

$(OUT):
	mkdir -p $@

$(OUT)/hy4: hy4.cpp device.hpp engram.hpp dfly_weights.hpp sampling.hpp vision.hpp | $(OUT)
	$(CXX) -O3 -std=c++20 -pthread -Wall -Wextra -D__HIP_PLATFORM_AMD__=1 -isystem $(ROCM)/include $< -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lamdhip64 -o $@

$(OUT)/batch.loom $(OUT)/mix.loom $(OUT)/engram.loom $(OUT)/indexer.loom: dense.py
$(OUT)/experts.loom: matrix.py dense.py
$(OUT)/batch.loom: matrix.py qmatrix.py gen_direct2.py draft_head.py dfly.py mix.py
$(OUT)/mla.loom: swa_matrix.py fused_mla.py
$(OUT)/mla.loom $(OUT)/dfly.loom $(OUT)/b6_moe.loom $(OUT)/b6_prefix.loom: mix.py dense.py
$(OUT)/b6_prefix.loom: dfly.py
$(OUT)/b6_moe.loom: experts.py
$(OUT)/vision_ops.loom $(OUT)/vision_attn.loom $(OUT)/vision_mm.loom: dfly.py mix.py dense.py
$(OUT)/sample.loom $(OUT)/draft_head.loom: dfly.py mix.py dense.py

$(OUT)/draft_vocab.txt: draft_vocab.txt | $(OUT)
	cp $< $@

# Modules assembled from several generators. The order fixes the module hash.
$(OUT)/indexer.loom: indexer.py index_tiles.py index_screen.py ix_select.py | $(OUT)
	(python3 indexer.py && python3 index_tiles.py && python3 index_screen.py) > $@
$(OUT)/mla.loom: mla.py sparse_wmma.py swa_sp.py | $(OUT)
	(python3 mla.py && python3 sparse_wmma.py && python3 swa_sp.py) > $@
$(OUT)/prefill_v2.loom: ix_blocked.py ix_select.py swa_packed.py dense.py | $(OUT)
	(python3 ix_blocked.py 1 4 && python3 ix_select.py && python3 swa_packed.py) > $@

$(OUT)/%.loom: %.py | $(OUT)
	python3 $< > $@

$(OUT)/select.hsaco: select.loom | $(OUT)
	$(LOOM_COMPILE) --target=amdgpu:gfx1151 --format=amdgpu-hsaco $< --output=$@

$(OUT)/%.hsaco: $(OUT)/%.loom
	$(LOOM_COMPILE) --target=amdgpu:gfx1151 --format=amdgpu-hsaco $< --output=$@
