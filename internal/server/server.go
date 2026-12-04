// Package server exposes the agent over HTTP with a chat web UI: multiple
// conversations can be open at once, each persisted as its own session
// file, and turns in different conversations run concurrently.
package server

import (
	"embed"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/agent"
	"make-your-own-agent/internal/logging"
	"make-your-own-agent/internal/session"
)

//go:embed index.html
var indexHTML []byte

// assetsFS embeds the front-end libraries (marked, DOMPurify,
// highlight.js) so the binary serves them without any CDN dependency.
//
//go:embed assets
var assetsFS embed.FS

// chatSession is one conversation: its tree, its session file, and the
// lock that serializes turns within it. The tree holds every branch
// (regenerate grows siblings); the current conversation is the path from
// the root to the cursor. Turns in different chatSessions run in
// parallel.
type chatSession struct {
	id    string
	mu    sync.Mutex
	tree  *session.Tree
	store *session.Store
	// generating reports whether a turn is in flight; read without the
	// mutex by the session list (atomic, no lock-order hazards).
	generating atomic.Bool
}

// Server serves the chat UI and a per-session chat API. Session ids are
// allocated up front but files are created on the first message; sessions
// load lazily into the active set.
type Server struct {
	agent       *agent.Agent
	sessionsDir string
	mu          sync.Mutex
	active      map[string]*chatSession
}

// New creates a Server serving the given agent, persisting conversations
// under sessionsDir.
func New(a *agent.Agent, sessionsDir string) *Server {
	return &Server{agent: a, sessionsDir: sessionsDir, active: map[string]*chatSession{}}
}

// Start serves the web UI on addr and blocks until the process is killed.
func (s *Server) Start(addr string) error {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.handleIndex)
	mux.HandleFunc("/assets/", s.handleAssets)
	mux.HandleFunc("/api/sessions", s.handleSessions)
	mux.HandleFunc("/api/session/new", s.handleNewSession)
	mux.HandleFunc("/api/session/", s.handleSession)
	mux.HandleFunc("/api/chat", s.handleChat)
	mux.HandleFunc("/api/regenerate", s.handleRegenerate)
	mux.HandleFunc("/api/edit", s.handleEdit)
	mux.HandleFunc("/api/clear", s.handleClear)
	logging.Infof("Web UI listening on http://%s (multi-session, SIGHUP still reloads config)", displayAddr(addr))
	return http.ListenAndServe(addr, mux)
}

// displayAddr makes ":8080" readable as "localhost:8080".
func displayAddr(addr string) string {
	if len(addr) > 0 && addr[0] == ':' {
		return "localhost" + addr
	}
	return addr
}

// handleIndex serves the chat page; /c/<id> paths get it too (SPA
// fallback, refresh-safe session URLs). Unknown paths stay 404s.
func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" && !strings.HasPrefix(r.URL.Path, "/c/") {
		http.NotFound(w, r)
		return
	}
	// no-store：前端迭代频繁，杜绝浏览器缓存旧页面导致的"行为错乱"。
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Write(indexHTML)
}

// handleAssets serves the embedded front-end libraries.
func (s *Server) handleAssets(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimPrefix(r.URL.Path, "/assets/")
	if name == "" || strings.Contains(name, "..") {
		http.NotFound(w, r)
		return
	}
	data, err := assetsFS.ReadFile("assets/" + name)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	switch {
	case strings.HasSuffix(name, ".js"):
		w.Header().Set("Content-Type", "application/javascript; charset=utf-8")
	case strings.HasSuffix(name, ".css"):
		w.Header().Set("Content-Type", "text/css; charset=utf-8")
	default:
		w.Header().Set("Content-Type", "application/octet-stream")
	}
	w.Header().Set("Cache-Control", "max-age=86400")
	w.Write(data)
}

// handleSessions lists persisted sessions, most recent first.
func (s *Server) handleSessions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET only", http.StatusMethodNotAllowed)
		return
	}
	infos, err := session.List(s.sessionsDir)
	if err != nil {
		http.Error(w, `{"error":"listing sessions failed"}`, http.StatusInternalServerError)
		return
	}
	if infos == nil {
		infos = []session.Info{}
	}
	// Mark sessions with a turn in flight — the authoritative state, so
	// every browser sees it, not just the one that started the turn.
	s.mu.Lock()
	busy := map[string]bool{}
	for id, cs := range s.active {
		if cs.generating.Load() {
			busy[id] = true
		}
	}
	s.mu.Unlock()
	for i := range infos {
		if busy[infos[i].ID] {
			infos[i].Busy = true
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err := json.NewEncoder(w).Encode(infos); err != nil {
		logging.Errorf("Encoding session list: %v", err)
	}
}

// handleSession serves one conversation's history (GET
// /api/session/{id}), and moves its branch position (POST
// /api/session/{id}/cursor {node} — version switching).
func (s *Server) handleSession(w http.ResponseWriter, r *http.Request) {
	suffix := strings.TrimPrefix(r.URL.Path, "/api/session/")
	if strings.HasSuffix(suffix, "/cursor") {
		s.handleCursor(w, r, strings.TrimSuffix(suffix, "/cursor"))
		return
	}
	if r.Method != http.MethodGet {
		http.Error(w, "GET only", http.StatusMethodNotAllowed)
		return
	}
	if !session.ValidID(suffix) {
		http.NotFound(w, r)
		return
	}
	cs, err := s.loadSession(suffix)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	cs.mu.Lock()
	views := treeViews(cs.tree)
	cs.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err := json.NewEncoder(w).Encode(struct {
		ID       string        `json:"id"`
		Messages []messageView `json:"messages"`
	}{ID: suffix, Messages: views}); err != nil {
		logging.Errorf("Encoding session history: %v", err)
	}
}

// handleCursor switches a conversation to another sibling branch.
func (s *Server) handleCursor(w http.ResponseWriter, r *http.Request, id string) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	if !session.ValidID(id) {
		http.NotFound(w, r)
		return
	}
	var req struct {
		Node string `json:"node"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Node == "" {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}
	cs, err := s.loadSession(id)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.generating.Load() {
		http.Error(w, `{"error":"回复进行中，请稍候"}`, http.StatusConflict)
		return
	}
	if !cs.tree.SetCursor(req.Node) {
		http.Error(w, `{"error":"unknown node"}`, http.StatusBadRequest)
		return
	}
	if err := cs.store.AppendCursor(req.Node); err != nil {
		logging.Errorf("Failed to persist cursor move: %v", err)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Write([]byte(`{"ok":true}`))
}

// handleNewSession allocates a fresh session id without creating a file.
func (s *Server) handleNewSession(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	cs := s.newSession()
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err := json.NewEncoder(w).Encode(struct {
		ID string `json:"id"`
	}{ID: cs.id}); err != nil {
		logging.Errorf("Encoding new session id: %v", err)
	}
}

// handleChat streams one agent turn: body {"sessionId", "message"},
// response flushed chunk by chunk. Turns within a conversation are
// serialized; conversations run in parallel.
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		SessionID string `json:"sessionId"`
		Message   string `json:"message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Message == "" {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}

	var cs *chatSession
	if req.SessionID == "" {
		cs = s.newSession()
	} else if !session.ValidID(req.SessionID) {
		http.Error(w, `{"error":"invalid session id"}`, http.StatusBadRequest)
		return
	} else {
		loaded, err := s.loadSession(req.SessionID)
		if err != nil {
			// Unknown-but-valid id (e.g. allocated before a restart and
			// never messaged): continue as a fresh conversation under the
			// same id instead of failing the request.
			loaded = s.registerFresh(req.SessionID)
		}
		cs = loaded
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Session-Id", cs.id)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	out := &flushWriter{w: w, flusher: flusher}

	cs.mu.Lock()
	defer cs.mu.Unlock()
	// The file is created with the first message, not when the id was
	// allocated.
	if cs.store == nil {
		store, err := session.NewWithID(s.sessionsDir, cs.id)
		if err != nil {
			fmt.Fprintf(out, "\n[error] %v\n", err)
			return
		}
		cs.store = store
	}
	conversation := cs.tree.Path()
	cs.generating.Store(true)
	updated, err := s.agent.HandleUserMessage(r.Context(), out, conversation, req.Message, cs.store)
	cs.generating.Store(false)
	if err != nil {
		fmt.Fprintf(out, "\n[error] %v\n", err)
		s.dropIfEmpty(cs)
		return // keep the previous conversation on error
	}
	syncTree(cs.tree, conversation, updated)
}

// handleRegenerate redoes the conversation's last turn: the branch is
// rewound to the parent of the last user message (making the new turn a
// sibling of the old one), and the same user message is re-sent. The
// response streams like /api/chat.
func (s *Server) handleRegenerate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !session.ValidID(req.SessionID) {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}
	cs, err := s.loadSession(req.SessionID)
	if err != nil {
		http.Error(w, `{"error":"session not found"}`, http.StatusNotFound)
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	out := &flushWriter{w: w, flusher: flusher}

	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.store == nil {
		http.Error(w, `{"error":"没有可重新生成的回复"}`, http.StatusBadRequest)
		return
	}
	path := cs.tree.PathNodes()
	// The last user message carrying text is the question to re-ask;
	// everything after it — assistant replies, tool activity, even a
	// failed turn's trailing messages — is regenerated with it, so
	// regenerate works after tool-using turns and any number of times.
	qIdx := -1
	for i := len(path) - 1; i >= 0; i-- {
		if string(path[i].Msg.Role) == "user" && userText(path[i].Msg) != "" {
			qIdx = i
			break
		}
	}
	if qIdx < 0 {
		http.Error(w, `{"error":"没有可重新生成的回复"}`, http.StatusBadRequest)
		return
	}
	text := userText(path[qIdx].Msg)

	// Rewind the branch to just before the question; the engine then
	// appends a fresh turn that grows as a sibling of the replaced one.
	rewindTo := ""
	if qIdx > 0 {
		rewindTo = path[qIdx-1].ID
	}
	cs.tree.SetCursor(rewindTo)
	if err := cs.store.AppendCursor(rewindTo); err != nil {
		logging.Errorf("Failed to persist regenerate rewind: %v", err)
	}
	conversation := cs.tree.Path()
	cs.generating.Store(true)
	updated, err := s.agent.HandleUserMessage(r.Context(), out, conversation, text, cs.store)
	cs.generating.Store(false)
	if err != nil {
		fmt.Fprintf(out, "\n[error] %v\n", err)
		return
	}
	syncTree(cs.tree, conversation, updated)
}

// handleEdit rewrites one of the conversation's user messages and re-runs
// from there: the branch rewinds to the edited message's parent (the new
// message becomes its sibling), and everything after grows anew. The
// original branch stays in the tree, switchable via version arrows. The
// response streams like /api/chat.
func (s *Server) handleEdit(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		SessionID string `json:"sessionId"`
		Node      string `json:"node"`
		Message   string `json:"message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil ||
		!session.ValidID(req.SessionID) || req.Node == "" || req.Message == "" {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}
	cs, err := s.loadSession(req.SessionID)
	if err != nil {
		http.Error(w, `{"error":"session not found"}`, http.StatusNotFound)
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	out := &flushWriter{w: w, flusher: flusher}

	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.generating.Load() {
		http.Error(w, `{"error":"回复进行中，请稍候"}`, http.StatusConflict)
		return
	}
	node := cs.tree.Node(req.Node)
	if node == nil || string(node.Msg.Role) != "user" || userText(node.Msg) == "" {
		http.Error(w, `{"error":"该消息不可编辑"}`, http.StatusBadRequest)
		return
	}

	// Rewind to the edited message's parent: the new message grows as its
	// sibling, and the original branch stays switchable.
	rewindTo := node.Parent
	cs.tree.SetCursor(rewindTo)
	if err := cs.store.AppendCursor(rewindTo); err != nil {
		logging.Errorf("Failed to persist edit rewind: %v", err)
	}
	conversation := cs.tree.Path()
	cs.generating.Store(true)
	updated, err := s.agent.HandleUserMessage(r.Context(), out, conversation, req.Message, cs.store)
	cs.generating.Store(false)
	if err != nil {
		fmt.Fprintf(out, "\n[error] %v\n", err)
		return
	}
	syncTree(cs.tree, conversation, updated)
}

// syncTree folds an engine turn's result back into the session tree,
// matching what replay reconstructs from the log. A compaction inside the
// turn replaces the whole tree; otherwise the turn's messages are
// appended under the (possibly rewound) cursor.
func syncTree(t *session.Tree, before, after []anthropic.MessageParam) {
	compacted := len(before) > 0 && (len(after) == 0 || !sameMessage(before[0], after[0]))
	if compacted {
		t.Nodes = nil
		t.Cursor = ""
		for _, m := range after {
			t.Append(m)
		}
		return
	}
	for _, m := range after[len(before):] {
		t.Append(m)
	}
}

// sameMessage reports whether two messages are identical.
func sameMessage(a, b anthropic.MessageParam) bool {
	ja, err := json.Marshal(a)
	if err != nil {
		return false
	}
	jb, err := json.Marshal(b)
	if err != nil {
		return false
	}
	return string(ja) == string(jb)
}

// userText extracts an engine user message's text.
func userText(m anthropic.MessageParam) string {
	var texts []string
	for _, block := range m.Content {
		if block.OfText != nil && block.OfText.Text != "" {
			texts = append(texts, block.OfText.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// handleClear resets one conversation: body {"sessionId": "..."}.
func (s *Server) handleClear(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !session.ValidID(req.SessionID) {
		http.Error(w, `{"error":"invalid request"}`, http.StatusBadRequest)
		return
	}
	cs, err := s.loadSession(req.SessionID)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	cs.mu.Lock()
	if cs.generating.Load() {
		cs.mu.Unlock()
		http.Error(w, `{"error":"回复进行中，请稍候"}`, http.StatusConflict)
		return
	}
	cs.tree = &session.Tree{}
	s.agent.PersistClear(cs.store)
	cs.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	w.Write([]byte(`{"ok":true}`))
}

// newSession allocates an id into the active set; its file and store come
// with the first message.
func (s *Server) newSession() *chatSession {
	cs := &chatSession{id: session.AllocateID(), tree: &session.Tree{}}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.active[cs.id] = cs
	return cs
}

// registerFresh registers a chatSession for a valid but unknown id — e.g.
// one allocated before a restart that was never messaged — so the
// conversation continues under the same id.
func (s *Server) registerFresh(id string) *chatSession {
	s.mu.Lock()
	defer s.mu.Unlock()
	if cs, ok := s.active[id]; ok {
		return cs
	}
	cs := &chatSession{id: id}
	s.active[id] = cs
	return cs
}

// loadSession returns the active session for id, loading it from disk on
// first use.
func (s *Server) loadSession(id string) (*chatSession, error) {
	s.mu.Lock()
	if cs, ok := s.active[id]; ok {
		s.mu.Unlock()
		return cs, nil
	}
	s.mu.Unlock()

	path := filepath.Join(s.sessionsDir, id+".jsonl")
	tree, err := session.LoadTree(path)
	if err != nil {
		return nil, err
	}
	store, err := session.Open(path)
	if err != nil {
		return nil, err
	}
	cs := &chatSession{id: id, tree: tree, store: store}

	s.mu.Lock()
	defer s.mu.Unlock()
	// Another request may have won the race; use its session instead.
	if existing, ok := s.active[id]; ok {
		_ = store.Close()
		return existing, nil
	}
	s.active[id] = cs
	return cs, nil
}

// dropIfEmpty removes a session left empty by a failed or aborted first
// turn, so orphan files don't pollute the sessions dir and list.
func (s *Server) dropIfEmpty(cs *chatSession) {
	if len(cs.tree.Path()) > 0 {
		return
	}
	// A never-messaged id (allocated, no file yet): just forget it.
	if cs.store == nil {
		s.mu.Lock()
		delete(s.active, cs.id)
		s.mu.Unlock()
		return
	}
	path := filepath.Join(s.sessionsDir, cs.id+".jsonl")
	st, err := os.Stat(path)
	if err != nil || st.Size() > 0 {
		return
	}
	_ = cs.store.Close()
	if err := os.Remove(path); err != nil {
		logging.Warnf("Failed to remove empty session file %s: %v", path, err)
		return
	}
	s.mu.Lock()
	delete(s.active, cs.id)
	s.mu.Unlock()
	logging.Infof("Dropped empty session %s (its first turn did not complete)", cs.id)
}

// messageView is one rendered message: the role plus a text rendering of
// its content blocks. Thinking is carried separately so the UI can render
// it as a collapsible section. ID and Versions expose the branch
// structure for version switching.
type messageView struct {
	Role     string        `json:"role"`
	Text     string        `json:"text"`
	Thinking string        `json:"thinking,omitempty"`
	ID       string        `json:"id,omitempty"`
	Versions []versionView `json:"versions,omitempty"`
}

// versionView names one sibling branch under the same parent.
type versionView struct {
	ID      string `json:"id"`
	Current bool   `json:"current"`
}

// treeViews renders the current branch of the tree for the UI, marking
// nodes that have sibling branches; full fidelity stays in the session
// files.
func treeViews(t *session.Tree) []messageView {
	views := []messageView{}
	for _, n := range t.PathNodes() {
		v := messageViewOf(n.Msg)
		if v == nil {
			continue
		}
		v.ID = n.ID
		if siblings := t.Children(n.Parent); len(siblings) > 1 {
			for _, sib := range siblings {
				v.Versions = append(v.Versions, versionView{ID: sib, Current: sib == n.ID})
			}
		}
		views = append(views, *v)
	}
	return views
}

// messageViewOf renders one message's content blocks.
func messageViewOf(m anthropic.MessageParam) *messageView {
	var lines []string
	var thinking string
	for _, block := range m.Content {
		switch {
		case block.OfThinking != nil && block.OfThinking.Thinking != "":
			thinking += block.OfThinking.Thinking
		case block.OfText != nil && block.OfText.Text != "":
			lines = append(lines, block.OfText.Text)
		case block.OfToolUse != nil:
			// Input is any (the raw JSON value); re-marshal it for
			// display.
			input := ""
			if data, err := json.Marshal(block.OfToolUse.Input); err == nil {
				input = string(data)
			}
			if len(input) > 120 {
				input = input[:120] + "..."
			}
			lines = append(lines, fmt.Sprintf("tool: %s(%s)", block.OfToolUse.Name, input))
		case block.OfToolResult != nil:
			lines = append(lines, "result: "+toolResultText(block.OfToolResult))
		}
	}
	if len(lines) == 0 && thinking == "" {
		return nil
	}
	return &messageView{Role: string(m.Role), Text: strings.Join(lines, "\n"), Thinking: thinking}
}

// toolResultText renders a tool_result block's content as text, truncated.
func toolResultText(block *anthropic.ToolResultBlockParam) string {
	var texts []string
	for _, c := range block.Content {
		if c.OfText != nil && c.OfText.Text != "" {
			texts = append(texts, c.OfText.Text)
		}
	}
	content := strings.Join(texts, "\n")
	if len(content) > 160 {
		content = content[:160] + "..."
	}
	return content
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
