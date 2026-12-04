// Conversation compaction: when the history grows past a share of the
// model's context window, the model summarizes it and the most recent
// turns are kept verbatim. Design borrowed from Claude Code's
// auto-compact: summary + recent context, never split tool pairs, fail
// open (a failed compaction keeps the full history).

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/logging"
)

// charsPerToken converts message sizes to a rough token estimate. The
// gateway reports input_tokens as 0, so tokens are estimated locally:
// mixed Chinese/English text averages roughly 3 bytes per token.
const charsPerToken = 3

// keepRecentTokens is the token budget of recent messages kept verbatim
// when compacting (Claude Code keeps 10k-40k; 30k is a middle ground).
const keepRecentTokens = 30_000

// maxCompactTokens caps the summary request's max_tokens.
const maxCompactTokens = 4_000

// summaryInstruction is appended to the conversation when asking the
// model to summarize it.
const summaryInstruction = `请把以上对话压缩成一份工作摘要，供继续任务时使用。必须保留：
1. 用户的原始任务与目标
2. 已完成的修改及其涉及的文件路径
3. 做出的关键技术决策
4. 尚未完成的事项与下一步计划
直接输出摘要正文，不要寒暄。`

// estimateTokens returns a rough token count for s.
func estimateTokens(s string) int {
	return len(s) / charsPerToken
}

// messageTokens estimates one message's token footprint (marshalled size
// plus a small per-message overhead).
func messageTokens(m anthropic.MessageParam) int {
	data, err := json.Marshal(m)
	if err != nil {
		return 64
	}
	return estimateTokens(string(data)) + 8
}

// estimateConversationTokens estimates the token footprint of a
// conversation. Cheap and good enough to trigger compaction in time.
func estimateConversationTokens(conversation []anthropic.MessageParam) int {
	total := 0
	for _, m := range conversation {
		total += messageTokens(m)
	}
	return total
}

// shouldCompact reports whether the conversation has grown past the
// configured share of the context window.
func (a *Agent) shouldCompact(conversation []anthropic.MessageParam) bool {
	s := a.settings.Load()
	if s.contextWindow <= 0 {
		return false
	}
	return estimateConversationTokens(conversation) > int(float64(s.contextWindow)*s.compactThreshold)
}

// compactConversation compresses the conversation: the model summarizes
// the history into one message, and the most recent turns are kept
// verbatim within a budget. Tool-use pairs are never split. On any
// failure the original conversation is returned unchanged (fail open).
func (a *Agent) compactConversation(ctx context.Context, w io.Writer, conversation []anthropic.MessageParam) []anthropic.MessageParam {
	s := a.settings.Load()

	// Ask the model for a summary. No tools are attached, so the summary
	// request cannot itself start tool calls. If the whole history would
	// not fit (it grew past the window between checks), summarize only
	// the most recent tail.
	toSummarize := truncateTail(conversation, s.contextWindow/2)
	summarize := append(append([]anthropic.MessageParam{}, toSummarize...),
		anthropic.NewUserMessage(anthropic.NewTextBlock(summaryInstruction)))

	params := anthropic.MessageNewParams{
		Model:     s.model,
		MaxTokens: maxCompactTokens,
		Messages:  summarize,
	}
	logging.Debugf("Compacting: summarizing %d of %d messages", len(toSummarize), len(conversation))
	summaryMessage, err := withRetry(ctx, w, func() (*anthropic.Message, error) {
		return s.client.Messages.New(ctx, params)
	})
	if err != nil {
		logging.Errorf("Compaction failed, keeping full history: %v", err)
		fmt.Fprintf(w, "\u001b[33m(context compaction failed: %v — history kept as is)\u001b[0m\n", err)
		return conversation
	}

	var summary string
	for _, content := range summaryMessage.Content {
		if content.Type == "text" {
			summary += content.Text
		}
	}
	if summary == "" {
		logging.Errorf("Compaction produced no summary, keeping full history")
		return conversation
	}

	// The compacted conversation opens with the summary, followed by the
	// recent turns kept verbatim.
	keep := truncateTail(conversation, keepRecentTokens)
	summaryBlock := anthropic.NewUserMessage(anthropic.NewTextBlock(
		"[此前对话摘要 — 原始任务、决策与进展]\n" + summary +
			"\n\n以上是此前对话的摘要，请基于它继续当前任务。"))
	compacted := append([]anthropic.MessageParam{summaryBlock}, keep...)

	fmt.Fprintf(w, "\u001b[33m(context compacted: ~%d → ~%d tokens, %d → %d messages)\u001b[0m\n",
		estimateConversationTokens(conversation), estimateConversationTokens(compacted),
		len(conversation), len(compacted))
	logging.Infof("Conversation compacted: %d -> %d messages (~%d -> ~%d tokens)",
		len(conversation), len(compacted),
		estimateConversationTokens(conversation), estimateConversationTokens(compacted))
	return compacted
}

// truncateTail returns the longest suffix of conversation that fits in
// budget tokens. The start is then advanced so the result stays valid
// for the Messages API: it opens with a user message that is not a bare
// tool_result reply, which would leave its assistant tool_use turn
// dangling just outside the kept window.
func truncateTail(conversation []anthropic.MessageParam, budget int) []anthropic.MessageParam {
	start := len(conversation)
	used := 0
	for start > 0 {
		cost := messageTokens(conversation[start-1])
		if used+cost > budget {
			break
		}
		used += cost
		start--
	}
	if start == 0 {
		return conversation
	}

	// Skip leading assistant messages and bare tool_result replies until
	// the kept part opens with a real user turn.
	for start < len(conversation) {
		m := conversation[start]
		if m.Role == "user" && !isToolResultOnly(m) {
			break
		}
		start++
	}
	// Degenerate case: nothing survived the adjustment; keep everything.
	if start >= len(conversation) {
		return conversation
	}
	return conversation[start:]
}

// isToolResultOnly reports whether m is a user message whose content is
// entirely tool_result blocks.
func isToolResultOnly(m anthropic.MessageParam) bool {
	hasBlock := false
	for _, block := range m.Content {
		if block.OfToolResult == nil {
			return false
		}
		hasBlock = true
	}
	return hasBlock
}
