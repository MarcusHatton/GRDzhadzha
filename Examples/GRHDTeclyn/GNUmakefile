GRTECLYN_HOME ?= /scratch/mjhatto/GRTeclyn
REPO_HOME := $(realpath ../..)
include $(GRTECLYN_HOME)/Tools/GNUMake/Make.defaults
EBASE = GRHDTeclyn
AMREX_HOME ?= $(REPO_HOME)/output/build_dependencies/amrex-26.11
TWOPUNCTURES_HOME ?= $(REPO_HOME)/output/build_dependencies/TwoPunctures
USE_STOIC_QUOTES = FALSE
ifneq ($(filter TRUE,$(USE_CUDA) $(USE_HIP) $(USE_SYCL)),)
$(error This first GRHD adapter is CPU-only)
endif
XTRA_CPPFLAGS += -DGRHD_PORTABLE_TENSORS
include $(GRTECLYN_HOME)/Tools/GNUMake/Make.defs
include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Src/Boundary/Make.package
include $(AMREX_HOME)/Src/AmrCore/Make.package
include $(AMREX_HOME)/Src/Amr/Make.package
GRTECLYN_SOURCE := $(GRTECLYN_HOME)/Source
src_dirs := $(realpath .) $(GRTECLYN_SOURCE)/CCZ4 \
 $(GRTECLYN_SOURCE)/Grids $(GRTECLYN_SOURCE)/GRTeclynCore \
 $(GRTECLYN_SOURCE)/IO $(GRTECLYN_SOURCE)/Maths $(GRTECLYN_SOURCE)/Matter \
 $(GRTECLYN_SOURCE)/ParticleInterpolator
CEXE_sources += $(notdir $(foreach dir,$(src_dirs),$(wildcard $(dir)/*.cpp)))
CEXE_headers += $(notdir $(foreach dir,$(src_dirs),$(wildcard $(dir)/*.hpp)))
VPATH_LOCATIONS += $(src_dirs)
INCLUDE_LOCATIONS += $(src_dirs) $(GRTECLYN_SOURCE)/BlackHoles $(REPO_HOME)/Source/Matter/GRHD
include $(GRTECLYN_HOME)/Tools/GNUMake/Make.rules
