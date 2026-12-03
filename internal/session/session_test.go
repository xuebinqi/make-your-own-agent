package session

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
)

// newTestStore creates a store in a temp dir and closes it via cleanup.
func newTestStore(t *testing.T) *Store {
	t.Helper()
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

func textOf(t *testing.T, m anthropic.MessageParam) string {
	t.Helper()
	if len(m.Content) == 0 || m.Content[0].OfText == nil {
		data, _ := json.Marshal(m)
		t.Fatalf("message has no text block: %s", data)
	}
	return m.Content[0].OfText.Text
}

func TestReplayMessageEvents(t *testing.T) {
	st := newTestStore(t)

	user := anthropic.NewUserMessage(anthropic.NewTextBlock("hi"))
	toolResult := anthropic.NewUserMessage(anthropic.NewToolResultBlock("t1", "file contents", false))
	if err := st.AppendMessage(user); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st.AppendMessage(toolResult); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	conversation, err := Load(st.Path())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(conversation) != 2 {
		t.Fatalf("replayed %d messages, want 2", len(conversation))
	}
	if got := textOf(t, conversation[0]); got != "hi" {
		t.Errorf("first message text = %q, want %q", got, "hi")
	}

	// The tool_result block must survive the JSON round trip as a
	// tool_result block (wire-format fidelity), not degrade to text.
	block := conversation[1].Content[0]
	if block.OfToolResult == nil {
		data, _ := json.Marshal(block)
		t.Fatalf("tool_result block lost in round trip: %s", data)
	}
	if block.OfToolResult.ToolUseID != "t1" {
		t.Errorf("tool_use_id = %q, want %q", block.OfToolResult.ToolUseID, "t1")
	}
	data, _ := json.Marshal(conversation[1])
	for _, want := range []string{`"tool_result"`, "file contents"} {
		if !strings.Contains(string(data), want) {
			t.Errorf("round-tripped tool_result missing %q: %s", want, data)
		}
	}
}

func TestReplayStateEvents(t *testing.T) {
	st := newTestStore(t)

	if err := st.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("old"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	// Compaction replaces the whole history with summary + kept tail.
	compacted := []anthropic.MessageParam{
		anthropic.NewUserMessage(anthropic.NewTextBlock("[summary]")),
		anthropic.NewUserMessage(anthropic.NewTextBlock("kept turn")),
	}
	if err := st.AppendCompact(compacted); err != nil {
		t.Fatalf("AppendCompact: %v", err)
	}
	if err := st.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("after"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}

	conversation, err := Load(st.Path())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(conversation) != 3 {
		t.Fatalf("replayed %d messages, want 3", len(conversation))
	}
	for i, want := range []string{"[summary]", "kept turn", "after"} {
		if got := textOf(t, conversation[i]); got != want {
			t.Errorf("message %d text = %q, want %q", i, got, want)
		}
	}

	// A clear resets the state; only events after it survive.
	if err := st.AppendClear(); err != nil {
		t.Fatalf("AppendClear: %v", err)
	}
	if err := st.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("fresh"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	conversation, err = Load(st.Path())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(conversation) != 1 {
		t.Fatalf("after clear, replayed %d messages, want 1", len(conversation))
	}
	if got := textOf(t, conversation[0]); got != "fresh" {
		t.Errorf("post-clear message text = %q, want %q", got, "fresh")
	}
}

func TestLoadSkipsTruncatedTail(t *testing.T) {
	st := newTestStore(t)
	if err := st.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("one"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Simulate a crash mid-write: a final, truncated JSON line.
	f, err := os.OpenFile(st.Path(), os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if _, err := f.WriteString(`{"ts":"2026-01-01T00:00:00Z","type":"mess`); err != nil {
		t.Fatalf("write truncated line: %v", err)
	}
	f.Close()

	conversation, err := Load(st.Path())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(conversation) != 1 || textOf(t, conversation[0]) != "one" {
		t.Fatalf("want the one complete message, got %d", len(conversation))
	}
}

func TestLatest(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{
		"session-20260101-000000-aa.jsonl",
		"session-20260102-000000-bb.jsonl",
		"session-20260102-000001-aa.jsonl",
		"notes.txt",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte{}, 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	got, err := Latest(dir)
	if err != nil {
		t.Fatalf("Latest: %v", err)
	}
	if want := filepath.Join(dir, "session-20260102-000001-aa.jsonl"); got != want {
		t.Errorf("Latest = %q, want %q", got, want)
	}

	if _, err := Latest(t.TempDir()); err == nil {
		t.Error("Latest on empty dir should error")
	}
}

func TestOpenMissingFile(t *testing.T) {
	if _, err := Open(filepath.Join(t.TempDir(), "nope.jsonl")); err == nil {
		t.Error("Open on missing file should error")
	}
}

func TestList(t *testing.T) {
	dir := t.TempDir()

	// A session with a long first message: title must truncate with an
	// ellipsis, message count must reflect the replayed history.
	st1, err := New(dir)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	long := strings.Repeat("一二三", 20) // 60 runes, longer than titleMaxRunes
	if err := st1.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock(long))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st1.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("second"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st1.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// A second session, newer. Pin st1's mtime into the past so the
	// ordering is deterministic even when both files land on the same
	// clock tick.
	past := time.Now().Add(-time.Hour)
	if err := os.Chtimes(st1.Path(), past, past); err != nil {
		t.Fatalf("Chtimes: %v", err)
	}
	st2, err := New(dir)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := st2.AppendMessage(anthropic.NewUserMessage(anthropic.NewTextBlock("最新会话"))); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if err := st2.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// An empty session (only a clear event): must be skipped.
	st3, err := New(dir)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := st3.AppendClear(); err != nil {
		t.Fatalf("AppendClear: %v", err)
	}
	if err := st3.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	infos, err := List(dir)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(infos) != 2 {
		t.Fatalf("List returned %d sessions, want 2 (empty session skipped)", len(infos))
	}

	// Most recent first: the second session tops the list.
	if infos[0].Title != "最新会话" {
		t.Errorf("first session title = %q, want %q", infos[0].Title, "最新会话")
	}
	if infos[0].Messages != 1 {
		t.Errorf("first session messages = %d, want 1", infos[0].Messages)
	}
	if infos[0].ID == "" || infos[0].Updated.IsZero() {
		t.Errorf("first session missing id or updated time: %+v", infos[0])
	}

	// Title truncation with ellipsis at titleMaxRunes runes.
	if got, want := infos[1].Title, strings.Repeat("一二三", 10)+"…"; got != want {
		t.Errorf("title = %q, want %q", got, want)
	}
	if infos[1].Messages != 2 {
		t.Errorf("second session messages = %d, want 2", infos[1].Messages)
	}
}
