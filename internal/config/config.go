// Package config loads the agent's connection settings from a JSON file.
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// Config holds the LLM connection settings loaded from a JSON config file.
type Config struct {
	BaseURL   string `json:"base_url"`
	APIKey    string `json:"api_key"`
	Model     string `json:"model"`
	MaxTokens int    `json:"max_tokens"`
	// Stream controls the response mode: true streams tokens to the
	// terminal as they are generated (default), false waits for the full
	// response before displaying it.
	Stream bool `json:"stream,omitempty"`
	// ContextWindow is the model's context window in tokens; approaching
	// it triggers automatic conversation compaction (default 200000).
	ContextWindow int `json:"context_window,omitempty"`
	// CompactThreshold is the share (0-1] of the context window at which
	// compaction kicks in (default 0.8).
	CompactThreshold float64 `json:"compact_threshold,omitempty"`
	// LogLevel sets the minimum level the agent logs at: "debug", "info",
	// "warn" or "error" (default "info"). The -log-level flag overrides it.
	LogLevel string `json:"log_level,omitempty"`
	System   string `json:"system,omitempty"`
}

// DefaultSystemPrompt is used when the config file has no "system" field.
const DefaultSystemPrompt = `You are a helpful coding agent working in the user's project directory.

Guidelines:
- Use the provided tools to explore and modify the codebase instead of guessing.
- Read a file before editing it; prefer precise, minimal edits.
- When running shell commands, prefer safe, read-only inspection first.
- Keep tool outputs small: narrow searches, specific files.
- Answer concisely and cite file paths when referring to code.`

// Load reads the JSON config file at path into a Config.
func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading config file %s: %w", path, err)
	}
	var raw struct {
		BaseURL          string  `json:"base_url"`
		APIKey           string  `json:"api_key"`
		Model            string  `json:"model"`
		MaxTokens        int     `json:"max_tokens"`
		Stream           *bool   `json:"stream"`
		ContextWindow    int     `json:"context_window"`
		CompactThreshold float64 `json:"compact_threshold"`
		LogLevel         string  `json:"log_level"`
		System           string  `json:"system"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parsing config file %s: %w", path, err)
	}
	cfg := Config{
		BaseURL:          raw.BaseURL,
		APIKey:           raw.APIKey,
		Model:            raw.Model,
		MaxTokens:        raw.MaxTokens,
		ContextWindow:    raw.ContextWindow,
		CompactThreshold: raw.CompactThreshold,
		LogLevel:         strings.ToLower(strings.TrimSpace(raw.LogLevel)),
		System:           raw.System,
	}
	// Default to streaming; only an explicit "stream": false disables it.
	cfg.Stream = raw.Stream == nil || *raw.Stream
	if cfg.ContextWindow <= 0 {
		cfg.ContextWindow = 200_000
	}
	if cfg.CompactThreshold <= 0 || cfg.CompactThreshold > 1 {
		cfg.CompactThreshold = 0.8
	}
	if cfg.BaseURL == "" || cfg.APIKey == "" || cfg.Model == "" {
		return nil, fmt.Errorf("config file %s must set base_url, api_key and model", path)
	}
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = 8192
	}
	if cfg.System == "" {
		cfg.System = DefaultSystemPrompt
	}
	return &cfg, nil
}
