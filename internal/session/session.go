// Package session persists agent conversations as append-only JSONL files:
// one line per event, replayed on resume to rebuild the conversation.
//
// The log is the source of truth: each turn appends the messages it added;
// compaction and clears are recorded as state-replacement events, never by
// rewriting earlier lines. A crash can corrupt at most the final line,
// which Load skips. Session files store messages in the Messages API wire
// format, so a replayed conversation can be sent back to the model without
// any conversion.
package session

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/logging"
)

// fileGlob matches session file names (see fileName).
const fileGlob = "session-*.jsonl"

// titleMaxRunes caps the session titles derived from first messages.
const titleMaxRunes = 30

// Info describes one persisted session, for session lists.
type Info struct {
	ID       string    `json:"id"`
	Title    string    `json:"title"`
	Messages int       `json:"messages"`
	Updated  time.Time `json:"updated"`
}

// Event types recorded in session files. "message" appends one message on
// replay; "compact" replaces the replayed state with the event's payload
// (the post-compaction history); "clear" resets it to empty.
const (
	EventMessage = "message"
	EventCompact = "compact"
	EventClear   = "clear"
)

// Event is one JSONL line in a session file.
type Event struct {
	// Timestamp is when the event was recorded (UTC, RFC 3339).
	Timestamp time.Time `json:"ts"`
	Type      string    `json:"type"`
	// Message is set for "message" events.
	Message *anthropic.MessageParam `json:"message,omitempty"`
	// Conversation is set for "compact" events: the compacted history
	// (summary plus the kept recent turns) that replaces prior state.
	Conversation []anthropic.MessageParam `json:"conversation,omitempty"`
}

// Store appends events to one session file.
type Store struct {
	path string
	file *os.File
	enc  *json.Encoder
}

// New creates a fresh session file under dir (creating dir if needed) and
// opens it for appending.
func New(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("creating sessions dir %s: %w", dir, err)
	}
	path := filepath.Join(dir, fileName())
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("opening session file %s: %w", path, err)
	}
	return &Store{path: path, file: f, enc: json.NewEncoder(f)}, nil
}

// Open reopens an existing session file for appending (resume).
func Open(path string) (*Store, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("session file %s: %w", path, err)
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("opening session file %s: %w", path, err)
	}
	return &Store{path: path, file: f, enc: json.NewEncoder(f)}, nil
}

// fileName generates a unique, lexicographically sortable session file
// name: UTC timestamp plus a short random suffix so same-second sessions
// never collide.
func fileName() string {
	stamp := time.Now().UTC().Format("20060102-150405")
	var rnd [3]byte
	if _, err := rand.Read(rnd[:]); err != nil {
		// Degenerate but still unique within this process: fall back to pid.
		return fmt.Sprintf("session-%s-%d.jsonl", stamp, os.Getpid())
	}
	return fmt.Sprintf("session-%s-%x.jsonl", stamp, rnd)
}

// Path returns the session file's path.
func (s *Store) Path() string { return s.path }

// AppendMessage records one conversation message.
func (s *Store) AppendMessage(m anthropic.MessageParam) error {
	return s.append(Event{Timestamp: time.Now().UTC(), Type: EventMessage, Message: &m})
}

// AppendCompact records that the conversation was replaced by the given
// compacted history.
func (s *Store) AppendCompact(conversation []anthropic.MessageParam) error {
	return s.append(Event{Timestamp: time.Now().UTC(), Type: EventCompact, Conversation: conversation})
}

// AppendClear records that the conversation was reset.
func (s *Store) AppendClear() error {
	return s.append(Event{Timestamp: time.Now().UTC(), Type: EventClear})
}

// append writes one event as one JSONL line. The encoder buffers nothing
// beyond a single Encode call, so a completed line is on disk when append
// returns.
func (s *Store) append(ev Event) error {
	if err := s.enc.Encode(ev); err != nil {
		return fmt.Errorf("appending to session %s: %w", s.path, err)
	}
	return nil
}

// Close closes the underlying file.
func (s *Store) Close() error {
	if s.file == nil {
		return nil
	}
	return s.file.Close()
}

// Load replays a session file and returns the conversation it reconstructs.
// A malformed line — typically the final one, truncated by a crash — ends
// the replay with the events recovered so far; unknown event types (from
// newer versions of the agent) are skipped.
func Load(path string) ([]anthropic.MessageParam, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("opening session file %s: %w", path, err)
	}
	defer f.Close()

	dec := json.NewDecoder(f)
	var conversation []anthropic.MessageParam
	for {
		var ev Event
		err := dec.Decode(&ev)
		if err == io.EOF {
			break
		}
		if err != nil {
			logging.Warnf("Session %s: stopping replay at malformed event (%d messages recovered): %v", path, len(conversation), err)
			break
		}
		switch ev.Type {
		case EventMessage:
			if ev.Message != nil {
				conversation = append(conversation, *ev.Message)
			}
		case EventCompact:
			conversation = append([]anthropic.MessageParam{}, ev.Conversation...)
		case EventClear:
			conversation = nil
		default:
			logging.Warnf("Session %s: skipping unknown event type %q", path, ev.Type)
		}
	}
	return conversation, nil
}

// Latest returns the most recent session file in dir. Names embed a UTC
// timestamp, so lexicographic order is chronological order.
func Latest(dir string) (string, error) {
	matches, err := filepath.Glob(filepath.Join(dir, fileGlob))
	if err != nil {
		return "", fmt.Errorf("listing sessions in %s: %w", dir, err)
	}
	if len(matches) == 0 {
		return "", fmt.Errorf("no session files found in %s", dir)
	}
	sort.Strings(matches)
	return matches[len(matches)-1], nil
}

// List returns metadata for every persisted session in dir, most recent
// first (by file modification time). Sessions without replayed messages
// (e.g. cleared or empty ones) are skipped. The title is derived from the
// first user text message, truncated.
func List(dir string) ([]Info, error) {
	matches, err := filepath.Glob(filepath.Join(dir, fileGlob))
	if err != nil {
		return nil, fmt.Errorf("listing sessions in %s: %w", dir, err)
	}
	var infos []Info
	for _, path := range matches {
		conversation, err := Load(path)
		if err != nil || len(conversation) == 0 {
			continue
		}
		info := Info{
			ID:       IDFromPath(path),
			Title:    titleOf(conversation),
			Messages: len(conversation),
		}
		if st, err := os.Stat(path); err == nil {
			info.Updated = st.ModTime()
		}
		infos = append(infos, info)
	}
	sort.Slice(infos, func(i, j int) bool { return infos[i].Updated.After(infos[j].Updated) })
	return infos, nil
}

// IDFromPath returns a session's id: its file name without extension.
func IDFromPath(path string) string {
	return strings.TrimSuffix(filepath.Base(path), ".jsonl")
}

// titleOf derives a session title from the first user message carrying
// text, falling back to a placeholder.
func titleOf(conversation []anthropic.MessageParam) string {
	for _, m := range conversation {
		if m.Role != "user" {
			continue
		}
		var texts []string
		for _, block := range m.Content {
			if block.OfText != nil && block.OfText.Text != "" {
				texts = append(texts, block.OfText.Text)
			}
		}
		if len(texts) == 0 {
			continue
		}
		title := strings.TrimSpace(strings.Join(texts, " "))
		r := []rune(title)
		if len(r) > titleMaxRunes {
			return string(r[:titleMaxRunes]) + "…"
		}
		return title
	}
	return "(无标题)"
}
