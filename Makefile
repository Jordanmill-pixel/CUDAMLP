CXX = g++
NVCC = nvcc
CXXFLAGS = -std=c++17 -O3 -fopenmp -march=native -I./include -DUSE_CUDA
LDFLAGS = -fopenmp -L/usr/local/cuda/lib64 -lcudart
NVFLAGS = -arch=sm_61 -I./include -DUSE_CUDA

SRC = src
BUILD = build
BIN = bin

CPP = $(wildcard $(SRC)/*.cpp) $(wildcard $(SRC)/cpu/*.cpp)
CU  = $(wildcard $(SRC)/gpu/*.cu)
OBJ_CPP = $(patsubst $(SRC)/%.cpp,$(BUILD)/%.o,$(CPP))
OBJ_CU  = $(patsubst $(SRC)/%.cu,$(BUILD)/%.o,$(CU))
TARGET  = $(BIN)/nn

.PHONY: all clean

all: $(TARGET)

$(BUILD)/%.o: $(SRC)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(BUILD)/%.o: $(SRC)/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

$(TARGET): $(OBJ_CPP) $(OBJ_CU)
	@mkdir -p $(BIN)
	$(CXX) $(LDFLAGS) -o $@ $(OBJ_CPP) $(OBJ_CU)

clean:
	rm -rf $(BUILD) $(BIN)
