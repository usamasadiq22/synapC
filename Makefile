CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c99 -fPIC -Iinclude
LDFLAGS = -lm

# Directories
SRC_DIR = src
INC_DIR = include
EXE_DIR = bin
OBJ_DIR = obj
EX_DIR = examples

# Source files
SRCS = $(SRC_DIR)/matrix.c $(SRC_DIR)/activation.c $(SRC_DIR)/network.c $(SRC_DIR)/mnist.c
OBJS = $(SRCS:$(SRC_DIR)/%.c=$(OBJ_DIR)/%.o)

# Executables
TRAIN = $(EXE_DIR)/train_network
INFER = $(EXE_DIR)/inference

# Targets
all: $(TRAIN) $(INFER)

$(EXE_DIR):
	mkdir -p $(EXE_DIR)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(TRAIN): $(OBJS) $(EX_DIR)/train_network.c | $(EXE_DIR)
	$(CC) $(CFLAGS) $(OBJS) $(EX_DIR)/train_network.c -o $@ $(LDFLAGS)

$(INFER): $(OBJS) $(EX_DIR)/inference.c | $(EXE_DIR)
	$(CC) $(CFLAGS) $(OBJS) $(EX_DIR)/inference.c -o $@ $(LDFLAGS)

clean:
	rm -rf $(OBJ_DIR) $(EXE_DIR) *.bin

run-train: $(TRAIN)
	$(TRAIN)

run-infer: $(INFER)
	$(INFER) mnist_model.bin

.PHONY: all clean run-train run-infer
