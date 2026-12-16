SDK := $(wildcard /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk)
ifneq ($(SDK),)
CXXFLAGS += -isysroot $(SDK)
endif
PYTHON ?= .venv/bin/python
DATA ?= data/public_dataset
THREADS ?= 4
ARGS = --data "$(DATA)" --threads $(THREADS)

.PHONY: predict extra verify train validate
predict extra train validate: work/engine
	"$(PYTHON)" main.py $@ $(ARGS)

verify:
	"$(PYTHON)" verify.py --data "$(DATA)"

work/schema.hpp: models/config.json engine/schema.py
	mkdir -p work
	"$(PYTHON)" engine/schema.py

work/engine: engine/main.cpp engine/*.hpp work/schema.hpp
	$(CXX) $(CXXFLAGS) -O3 -std=c++17 -pthread -Iwork engine/main.cpp -o $@
