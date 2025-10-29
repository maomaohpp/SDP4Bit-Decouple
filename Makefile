SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:
.SECONDARY:

# Directories
SRCDIR := $(PWD)
BUILDDIR := $(abspath $(SRCDIR)/build)
OBJDIR := $(BUILDDIR)/obj

INCDIR := $(SRCDIR)/includes
QUAN_DIR := $(SRCDIR)/quantization
HADAMRD_DIR := $(SRCDIR)/hadamard

ifeq ($(NVHPC_CUDA_HOME),)
  NVHPC_CUDA_HOME := /usr/local/cuda
endif


CUDA_LIB := $(NVHPC_CUDA_HOME)/lib64
CUDA_INC := $(NVHPC_CUDA_HOME)/include

# Compiler flags
NVCC := nvcc
CXX := g++
NVCC_GENCODE := -gencode=arch=compute_90,code=sm_90

INCFLAGS := -I$(CUDA_INC) \
            -I. -I$(INCDIR) \
# @echo $(INCFLAGS)

NVCUFLAGS := $(INCFLAGS) \
            -DBF16_AVAILABLE \
            --expt-relaxed-constexpr \
            -std=c++17 \
            -Xcompiler -fPIC -O3\
            $(NVCC_GENCODE)

NVLDFLAGS := -L$(CUDA_LIB) \
            -lcudart

CXXFLAGS := -O3 -g -fPIC $(INCFLAGS)
# Output files
EXEC = $(BUILDDIR)/sdp4bit_test
SO_LIB = $(BUILDDIR)/sdp4bit_quan.so

# Source files
SRCS = $(wildcard $(SRCDIR)/*.cu $(QUAN_DIR)/*.cu $(HADAMRD_DIR)/*.cu $(SRCDIR)/*.cc $(QUAN_DIR)/*.cc $(HADAMRD_DIR)/*.cc )
OBJS = $(patsubst %, $(OBJDIR)/%.o, $(SRCS))

DEPS = $(OBJS:.o=.d)

all: $(EXEC) $(SO_LIB)

SAY = @bash -c 'path="$$2"; [[ "$$(realpath "$$2")" =~ ^$(subst .,\.,$(abspath $(SRCDIR)))/(.*)$$ ]] && path="$${BASH_REMATCH[1]}"; printf "%-15s %s\n" "$$1" "$$path"' SAY

COMPILE.cu = $(NVCC) $(NVCUFLAGS) -dc $2 -o $1
COMPILE.cpp = $(CXX) $(CXXFLAGS) -c $2 -o $1
COMPILE.cc = $(CXX) $(CXXFLAGS) -c $2 -o $1
define COMPILE
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 $(call COMPILE$(suffix $2),$1,$2)
endef


DEPENDS.cu = $(NVCC) $(NVCUFLAGS) -M -dc $1
DEPENDS.cc = $(CXX) $(CXXFLAGS) -M -c $1
define DEPENDS
@$(SAY) "Dependencies" $2;\
 mkdir -p $(dir $1);\
 mk=$$($(call DEPENDS$(suffix $2),$2));\
 [[ $$mk =~ ^[^:]*:(.*)$$ ]];\
 files=$${BASH_REMATCH[1]};\
 files=$$(for x in $$files; do case "$$x" in '\'|$$'\t') ;; *) echo "$$x"; esac; done);\
 files=$$(for x in $$files; do [[ "$$(realpath "$$x")" == "$$(realpath "$(SRCDIR)")"* ]] && echo "$$x"; done);\
 echo "$(patsubst %.d,%.o,$1) $1: " $$files > $1
endef



$(OBJDIR)/%.o: % $(OBJDIR)/%.d
	$(call COMPILE,$@,$<)

$(OBJDIR)/%.d: %
	$(call DEPENDS,$@,$<)

$(EXEC): $(OBJS)
	@mkdir -p $(dir $@)
	@$(NVCC) $(OBJS) $(NVCUFLAGS) $(NVLDFLAGS)  -o $@ 
$(SO_LIB): $(OBJS)
	@mkdir -p $(dir $@)
	@$(NVCC) $(NVCUFLAGS) $(NVLDFLAGS) $(OBJS) -shared  -o $@ 



-include $(wildcard $(OBJDIR)/*.d)

.PHONY: clean
clean:
	rm -rf $(OBJDIR) $(BUILDDIR)
	rm -f $(EXEC) $(SO_LIB)
