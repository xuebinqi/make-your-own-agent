// Package logging provides level-based logging (debug, info, warn, error)
// shared by the agent, its tools and the entrypoint. Logs go to stderr so
// they never interleave with the conversation on stdout.
package logging

import (
	"fmt"
	"os"
	"strings"
	"sync"
)

// Level is a log severity; lower values are more verbose.
type Level int

// Log levels, from most to least verbose.
const (
	LevelDebug Level = iota
	LevelInfo
	LevelWarn
	LevelError
)

// String returns the level's name as used in flags and config files.
func (l Level) String() string {
	switch l {
	case LevelDebug:
		return "debug"
	case LevelInfo:
		return "info"
	case LevelWarn:
		return "warn"
	case LevelError:
		return "error"
	default:
		return fmt.Sprintf("level(%d)", int(l))
	}
}

// ParseLevel converts a level name to a Level. An empty name means Info.
func ParseLevel(name string) (Level, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "debug":
		return LevelDebug, nil
	case "info", "":
		return LevelInfo, nil
	case "warn", "warning":
		return LevelWarn, nil
	case "error":
		return LevelError, nil
	default:
		return LevelInfo, fmt.Errorf("invalid log level %q (want debug, info, warn or error)", name)
	}
}

var (
	mu    sync.RWMutex
	level = LevelInfo
)

// SetLevel sets the minimum level that gets emitted.
func SetLevel(l Level) {
	mu.Lock()
	defer mu.Unlock()
	level = l
}

// logf emits one line at level l if l is enabled.
func logf(l Level, format string, args ...any) {
	mu.RLock()
	enabled := l >= level
	mu.RUnlock()
	if !enabled {
		return
	}
	fmt.Fprintf(os.Stderr, "[%s] %s\n", l, fmt.Sprintf(format, args...))
}

// Debugf logs at debug level: high-detail traces such as full API
// requests/responses and tool internals.
func Debugf(format string, args ...any) { logf(LevelDebug, format, args...) }

// Infof logs at info level: session lifecycle events and config reloads.
func Infof(format string, args ...any) { logf(LevelInfo, format, args...) }

// Warnf logs at warn level: recoverable oddities worth surfacing.
func Warnf(format string, args ...any) { logf(LevelWarn, format, args...) }

// Errorf logs at error level: failures that need attention.
func Errorf(format string, args ...any) { logf(LevelError, format, args...) }
