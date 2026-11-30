.PHONY: build fmt check clean all agent start stop reload restart

# Process management (scripts/)
start:
	@./scripts/start.sh

stop:
	@./scripts/stop.sh

reload:
	@./scripts/reload.sh

restart:
	@./scripts/restart.sh

# Go binaries to build
BINARIES := bash_tool chat edit_tool list_files read agent

# Build the refactored agent program (cmd/agent)
agent:
	@echo "Building agent..."
	go build -o agent ./cmd/agent

# Build all binaries
build:
	@echo "Building binaries..."
	go build -o agent ./cmd/agent

# Format all Go files
fmt:
	@echo "Formatting Go files..."
	go fmt ./...

# Check (lint and vet) all Go files
check:
	@echo "Running go mod tidy..."
	go mod tidy

# Clean built binaries
clean:
	@echo "Cleaning binaries..."
	rm -f $(BINARIES)

# Build everything and run checks
all: fmt check build

# Default target
.DEFAULT_GOAL := all
