// Package session persists agent conversations as append-only JSONL event
// logs: one line per event, replayed on resume to rebuild the conversation.
// Compaction and clears are events, never rewrites of history; a crash can
// corrupt at most the final line, which Load skips. Messages are stored in
// the Messages API wire format, so a replayed conversation goes back to the
// model without conversion.
package session

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/logging"
)

// fileGlob matches session file names (see newSessionID).
const fileGlob = "session-*.jsonl"

// idPattern constrains session ids, blocking path traversal wherever an
// id meets a file path.
var idPattern = regexp.MustCompile(`^session-[0-9]{8}-[0-9]{6}-[0-9a-f]+$`)

// titleMaxRunes caps the session titles derived from first messages.
const titleMaxRunes = 30

// Info describes one persisted session, for session lists.
type Info struct {
	ID       string    `json:"id"`
	Title    string    `json:"title"`
	Messages int       `json:"messages"`
	Updated  time.Time `json:"updated"`
}

// ValidID reports whether id is a well-formed session id.
func ValidID(id string) bool { return idPattern.MatchString(id) }

// AllocateID returns a fresh, unique session id without creating a file.
func AllocateID() string { return newSessionID() }

// NewWithID opens (creates) the session file for a pre-allocated id.
func NewWithID(dir, id string) (*Store, error) {
	if !ValidID(id) {
		return nil, fmt.Errorf("invalid session id %q", id)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("creating sessions dir %s: %w", dir, err)
	}
	path := filepath.Join(dir, id+".jsonl")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("opening session file for %s: %w", id, err)
	}
	return &Store{path: path, file: f, enc: json.NewEncoder(f)}, nil
}

// Event types: "message" appends one message on replay; "compact" and
// "clear" replace the replayed state.
const (
	EventMessage = "message"
	EventCompact = "compact"
	EventClear   = "clear"
)

// Event is one JSONL line in a session file.
type Event struct {
	Timestamp time.Time `json:"ts"`
	Type      string    `json:"type"`
	// Message is set for "message" events.
	Message *anthropic.MessageParam `json:"message,omitempty"`
	// Conversation is the post-compaction history for "compact" events.
	Conversation []anthropic.MessageParam `json:"conversation,omitempty"`
}

// Store appends events to one session file.
type Store struct {
	path string
	file *os.File
	enc  *json.Encoder
}

// New creates a fresh session file under dir and opens it for appending.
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

// fileName returns a unique, sortable session file name.
func fileName() string { return newSessionID() + ".jsonl" }

// newSessionID returns a unique session id: UTC timestamp plus a random
// suffix, so same-second ids never collide.
func newSessionID() string {
	stamp := time.Now().UTC().Format("20060102-150405")
	var rnd [3]byte
	if _, err := rand.Read(rnd[:]); err != nil {
		// Degenerate but still unique within this process: fall back to pid.
		return fmt.Sprintf("session-%s-%d", stamp, os.Getpid())
	}
	return fmt.Sprintf("session-%s-%x", stamp, rnd)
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

// append writes one event as one JSONL line.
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

// Load replays a session file into a conversation. A malformed (typically
// crash-truncated) line ends the replay with what came before it; unknown
// event types are skipped.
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

// Latest returns the most recent session file in dir.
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

// List returns session metadata, most recent first; sessions with no
// replayed messages are skipped, titles derive from the first user
// message.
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
