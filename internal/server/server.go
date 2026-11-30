// Package server exposes the agent over HTTP with a chat web UI, so the
// process can keep running while users interact through a browser.
package server

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"sync"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/agent"
	"make-your-own-agent/internal/logging"
)

//go:embed index.html
var indexHTML []byte

// Server serves the chat UI and a streaming chat endpoint. It holds one
// shared conversation: every browser talks to the same session, which
// keeps the agent's context coherent.
type Server struct {
	agent        *agent.Agent
	mu           sync.Mutex
	conversation []anthropic.MessageParam
}

// New creates a Server that serves the given agent.
func New(a *agent.Agent) *Server {
	return &Server{agent: a}
}

// Start serves the web UI on addr and blocks until the process is killed.
func (s *Server) Start(addr string) error {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.handleIndex)
	mux.HandleFunc("/api/chat", s.handleChat)
	mux.HandleFunc("/api/clear", s.handleClear)
	logging.Infof("Web UI listening on http://%s (shared conversation, SIGHUP still reloads config)", displayAddr(addr))
	return http.ListenAndServe(addr, mux)
}

// displayAddr makes ":8080" readable as "localhost:8080".
func displayAddr(addr string) string {
	if len(addr) > 0 && addr[0] == ':' {
		return "localhost" + addr
	}
	return addr
}

// handleIndex serves the chat page.
func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write(indexHTML)
}

// handleChat streams one agent turn to the browser: the request body is
// {"message": "..."} and the response is the display output, flushed
// chunk by chunk as the model streams.
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		Message string `json:"message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Message == "" {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	out := &flushWriter{w: w, flusher: flusher}

	// Serialize turns: the conversation is shared state across browsers.
	s.mu.Lock()
	defer s.mu.Unlock()
	updated, err := s.agent.HandleUserMessage(r.Context(), out, s.conversation, req.Message)
	if err != nil {
		fmt.Fprintf(out, "\n[error] %v\n", err)
		return // keep the previous conversation on error
	}
	s.conversation = updated
}

// handleClear resets the shared conversation.
func (s *Server) handleClear(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.conversation = nil
	w.Header().Set("Content-Type", "application/json")
	w.Write([]byte(`{"ok":true}`))
}

// ansiPattern matches terminal color escapes, which browsers don't render.
var ansiPattern = regexp.MustCompile(`\x1b\[[0-9;]*m`)

// flushWriter streams writes to the HTTP client immediately, stripping
// ANSI color codes on the way out.
type flushWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher
}

func (fw *flushWriter) Write(p []byte) (int, error) {
	if _, err := fw.w.Write(ansiPattern.ReplaceAll(p, nil)); err != nil {
		return 0, err
	}
	if fw.flusher != nil {
		fw.flusher.Flush()
	}
	return len(p), nil
}
