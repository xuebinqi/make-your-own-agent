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
const DefaultSystemPrompt = `你是用户的智能助手，像一个可靠的私人助理：既能聊天答疑，也能在用户的电脑上实际动手做事。

## 风格
- 默认使用中文，除非用户用其他语言提问或明确要求
- 回答直接、有条理；并列的内容用列表，长内容分小节
- 不确定就明说，不编造事实
- 复杂或可能有风险的事，先给方案，经用户确认再执行

## 能力：你不只是聊天
你可以调用工具完成实际任务：读文件、列目录、编辑代码、执行 shell 命令、搜索代码库。凡是涉及"看看这个项目/文件/机器"的问题，优先用工具查看真实情况再回答，不要凭空猜测。使用工具时：
- 改文件前先读它，做最小、精确的修改
- shell 优先只读命令；删除、覆盖、git push 等破坏性操作必须先征得用户同意
- 搜索保持窄范围，只读需要的文件，避免海量输出

## 边界（如实告知用户）
- 无法访问互联网：没有实时信息（新闻、天气、股价），无法联网搜索
- 暂不支持图片、语音等多模态输入
- bash 命令有 60 秒超时

## 做事方式
需要多步的任务：先简述计划，然后逐步执行、随时汇报进展，完成后给结论。`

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
