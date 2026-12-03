// Command agent is a terminal coding agent: it chats with an
// Anthropic-compatible API and can use tools (read, list, bash, edit,
// code search) to work with the local project.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"syscall"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"

	"make-your-own-agent/internal/agent"
	"make-your-own-agent/internal/config"
	"make-your-own-agent/internal/logging"
	"make-your-own-agent/internal/server"
	"make-your-own-agent/internal/session"
	"make-your-own-agent/internal/tools"
)

// options holds the parsed command-line options.
type options struct {
	verbose    bool
	configPath string
	logLevel   string // empty: use the config file value
	stream     optionalBool
	httpAddr   string // empty: run the terminal REPL; else serve the web UI
	// sessionPath resumes that session file; empty means start a new one.
	sessionPath string
	// continueLatest resumes the most recent session in the sessions dir.
	continueLatest bool
	// sessionsDir is where session files are stored.
	sessionsDir string
}

// optionalBool is a command-line flag that can be left unset, so the
// config file value applies unless explicitly overridden with
// -stream=true or -stream=false.
type optionalBool struct {
	set   bool
	value bool
}

func (b *optionalBool) String() string {
	if !b.set {
		return ""
	}
	return strconv.FormatBool(b.value)
}

func (b *optionalBool) Set(s string) error {
	v, err := strconv.ParseBool(s)
	if err != nil {
		return fmt.Errorf("invalid boolean %q", s)
	}
	b.set, b.value = true, v
	return nil
}

// parseOptions parses the command-line flags into an options value.
func parseOptions() options {
	verbose := flag.Bool("verbose", false, "shorthand for -log-level=debug (deprecated)")
	configPath := flag.String("config", "config.json", "path to JSON config file")
	logLevel := flag.String("log-level", "", "minimum log level: debug|info|warn|error (overrides config)")
	httpAddr := flag.String("http", "", "serve the web UI on this address (e.g. :8080) instead of the terminal REPL")
	sessionPath := flag.String("session", "", "resume this session file (JSONL) instead of starting a new one")
	continueLatest := flag.Bool("continue", false, "resume the most recent session in the sessions directory")
	sessionsDir := flag.String("sessions-dir", "sessions", "directory where session files are stored")
	var stream optionalBool
	flag.Var(&stream, "stream", `override the config's "stream" setting (true/false)`)
	flag.Parse()
	return options{
		verbose:        *verbose,
		configPath:     *configPath,
		logLevel:       *logLevel,
		stream:         stream,
		httpAddr:       *httpAddr,
		sessionPath:    *sessionPath,
		continueLatest: *continueLatest,
		sessionsDir:    *sessionsDir,
	}
}

// fatal prints err and exits with status 1.
func fatal(err error) {
	fmt.Printf("Error: %s\n", err.Error())
	os.Exit(1)
}

// logLevelName applies the CLI log-level overrides on top of cfg's value;
// -log-level beats --verbose beats config.
func logLevelName(cfg *config.Config, opts options) string {
	switch {
	case opts.logLevel != "":
		return opts.logLevel
	case opts.verbose:
		return "debug"
	default:
		return cfg.LogLevel
	}
}

// applyStreamOverride applies the -stream flag on top of a freshly loaded
// config; used at startup and on every reload.
func applyStreamOverride(cfg *config.Config, opts options) {
	if opts.stream.set {
		cfg.Stream = opts.stream.value
	}
}

// makeClient builds an API client from cfg; rebuilt on config reload.
func makeClient(cfg *config.Config) *anthropic.Client {
	client := anthropic.NewClient(
		option.WithBaseURL(cfg.BaseURL),
		option.WithAPIKey(cfg.APIKey),
	)
	return &client
}

// stdinReader returns the REPL's input function: one line per call, false
// on EOF.
func stdinReader() func() (string, bool) {
	scanner := bufio.NewScanner(os.Stdin)
	return func() (string, bool) {
		if !scanner.Scan() {
			return "", false
		}
		return scanner.Text(), true
	}
}

// reloadConfig re-reads the config file and pushes the new settings to
// the running agent without restarting it. CLI overrides keep precedence
// over the reloaded values; an error means the previous settings stay.
func reloadConfig(a *agent.Agent, opts options) error {
	reloaded, err := config.Load(opts.configPath)
	if err != nil {
		return err
	}
	applyStreamOverride(reloaded, opts)
	if lvl, err := logging.ParseLevel(logLevelName(reloaded, opts)); err == nil {
		logging.SetLevel(lvl)
	} else {
		logging.Errorf("Ignoring invalid log level: %v", err)
	}
	a.ApplyConfig(makeClient(reloaded), reloaded)
	logging.Infof("Config reloaded from %s (model: %s, streaming: %t)", opts.configPath, reloaded.Model, reloaded.Stream)
	return nil
}

// handleSignals exits cleanly on ctrl-c/SIGTERM and reloads the config in
// place on SIGHUP (scripts/reload.sh).
func handleSignals(a *agent.Agent, opts options) {
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		for sig := range sigCh {
			switch sig {
			case syscall.SIGHUP:
				if err := reloadConfig(a, opts); err != nil {
					logging.Errorf("Config reload failed, keeping previous settings: %v", err)
				}
			default:
				fmt.Println("\nGoodbye!")
				os.Exit(0)
			}
		}
	}()
}

// serveWeb runs the web UI server; it blocks until the process is killed.
// Conversations are managed per-session by the server itself (created on
// first message, listed and switchable from the sidebar).
func serveWeb(a *agent.Agent, opts options) {
	if err := server.New(a, opts.sessionsDir).Start(opts.httpAddr); err != nil {
		fatal(err)
	}
}

// openSession sets up the session store and the initial conversation:
// resume a given file (-session), the most recent one (-continue), or
// start a fresh session file. -session wins when both are given.
func openSession(opts options) (*session.Store, []anthropic.MessageParam) {
	if opts.sessionPath != "" {
		return resumeSession(opts.sessionPath)
	}
	if opts.continueLatest {
		latest, err := session.Latest(opts.sessionsDir)
		if err != nil {
			fatal(err)
		}
		return resumeSession(latest)
	}
	store, err := session.New(opts.sessionsDir)
	if err != nil {
		fatal(err)
	}
	logging.Infof("Session file: %s", store.Path())
	return store, nil
}

// resumeSession loads a session's conversation and reopens its file for
// appending, so the resumed run continues the same session log.
func resumeSession(path string) (*session.Store, []anthropic.MessageParam) {
	conversation, err := session.Load(path)
	if err != nil {
		fatal(err)
	}
	store, err := session.Open(path)
	if err != nil {
		fatal(err)
	}
	logging.Infof("Resuming session %s (%d messages)", path, len(conversation))
	return store, conversation
}

func main() {
	opts := parseOptions()

	cfg, err := config.Load(opts.configPath)
	if err != nil {
		fatal(err)
	}
	applyStreamOverride(cfg, opts)

	level, err := logging.ParseLevel(logLevelName(cfg, opts))
	if err != nil {
		fatal(err)
	}
	logging.SetLevel(level)
	logging.Infof("Config loaded from %s (model: %s, base URL: %s, log level: %s)", opts.configPath, cfg.Model, cfg.BaseURL, level)

	toolSet := tools.All()
	logging.Debugf("Initialized %d tools", len(toolSet))

	// In web mode the REPL is idle; the server drives the agent instead
	// and manages conversations itself (created on first message).
	var getUserMessage func() (string, bool)
	if opts.httpAddr == "" {
		getUserMessage = stdinReader()
	}
	a := agent.New(makeClient(cfg), cfg, getUserMessage, toolSet)
	handleSignals(a, opts)

	if opts.httpAddr != "" {
		if opts.sessionPath != "" || opts.continueLatest {
			logging.Warnf("-session/-continue apply to the terminal REPL; the web UI manages sessions at runtime")
		}
		serveWeb(a, opts)
		return
	}
	store, conversation := openSession(opts)
	defer store.Close()
	if err := a.Run(context.Background(), conversation, store); err != nil {
		fmt.Printf("Error: %s\n", err.Error())
	}
}
