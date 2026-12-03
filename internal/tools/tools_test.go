package tools

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// withBashTimeout shortens bashTimeout for the duration of a test.
func withBashTimeout(t *testing.T, d time.Duration) {
	t.Helper()
	orig := bashTimeout
	bashTimeout = d
	t.Cleanup(func() { bashTimeout = orig })
}

func TestBashRunsCommand(t *testing.T) {
	out, err := Bash(json.RawMessage(`{"command":"echo hello"}`))
	if err != nil {
		t.Fatalf("Bash: %v", err)
	}
	if out != "hello" {
		t.Errorf("output = %q, want %q", out, "hello")
	}
}

func TestBashFailureIsContent(t *testing.T) {
	// Command failure must come back as content (not an error) so the
	// model can see stderr and retry with a corrected command.
	out, err := Bash(json.RawMessage(`{"command":"echo boom >&2; exit 3"}`))
	if err != nil {
		t.Fatalf("Bash returned error %v, want failure as content", err)
	}
	if !strings.Contains(out, "boom") || !strings.Contains(out, "failed") {
		t.Errorf("output = %q, want stderr and failure message", out)
	}
}

func TestBashTimeout(t *testing.T) {
	withBashTimeout(t, 100*time.Millisecond)

	start := time.Now()
	out, err := Bash(json.RawMessage(`{"command":"sleep 5"}`))
	elapsed := time.Since(start)

	if err != nil {
		t.Fatalf("Bash returned error %v, want timeout as content", err)
	}
	if !strings.Contains(out, "timed out") {
		t.Errorf("output = %q, want timeout message", out)
	}
	if elapsed > time.Second {
		t.Errorf("Bash took %v, the hung command should have been killed promptly", elapsed)
	}
}

func TestBashInvalidInput(t *testing.T) {
	if _, err := Bash(json.RawMessage(`{"command":42}`)); err == nil {
		t.Error("invalid input should be an error")
	}
}

func TestEditFileUniqueMatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "file.txt")
	if err := os.WriteFile(path, []byte("a\nb\na\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// old_str occurring more than once must be rejected.
	_, err := EditFile(json.RawMessage(`{"path":"` + path + `","old_str":"a","new_str":"x"}`))
	if err == nil || !strings.Contains(err.Error(), "must be unique") {
		t.Errorf("err = %v, want uniqueness error", err)
	}

	// old_str not present must be rejected.
	_, err = EditFile(json.RawMessage(`{"path":"` + path + `","old_str":"zzz","new_str":"x"}`))
	if err == nil || !strings.Contains(err.Error(), "not found") {
		t.Errorf("err = %v, want not-found error", err)
	}
}

func TestEditFileReplaces(t *testing.T) {
	path := filepath.Join(t.TempDir(), "file.txt")
	if err := os.WriteFile(path, []byte("alpha beta gamma"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := EditFile(json.RawMessage(`{"path":"` + path + `","old_str":"beta","new_str":"BETA"}`)); err != nil {
		t.Fatalf("EditFile: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "alpha BETA gamma" {
		t.Errorf("content = %q, want %q", data, "alpha BETA gamma")
	}
}
