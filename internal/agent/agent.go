// Package agent implements the core agent loop: read user input, call the
// model, execute requested tools, feed results back, repeat.
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync/atomic"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/config"
	"make-your-own-agent/internal/logging"
	"make-your-own-agent/internal/session"
	"make-your-own-agent/internal/tools"
)

// settings is an immutable snapshot of the agent's runtime configuration.
// A config reload (ApplyConfig) swaps in a whole new snapshot; readers Load
// it once and keep the settings they started with, so an in-flight request
// is never affected by a concurrent reload.
type settings struct {
	client           *anthropic.Client
	model            anthropic.Model
	maxTokens        int
	system           string
	stream           bool
	contextWindow    int
	compactThreshold float64
}

// Agent runs a tool-augmented chat loop against an Anthropic-compatible API.
type Agent struct {
	// settings holds the current *settings snapshot. It is only ever
	// replaced, never mutated, which makes concurrent reloads race-free
	// without any locking.
	settings       atomic.Pointer[settings]
	getUserMessage func() (string, bool)
	tools          []tools.ToolDefinition
	// sem bounds concurrent model calls (see retry.go).
	sem chan struct{}
}

// New creates an Agent from cfg. getUserMessage may be nil when the agent
// is driven by another frontend; persistence is per-turn via the session
// store each frontend passes.
func New(client *anthropic.Client, cfg *config.Config, getUserMessage func() (string, bool), toolSet []tools.ToolDefinition) *Agent {
	a := &Agent{
		getUserMessage: getUserMessage,
		tools:          toolSet,
		sem:            make(chan struct{}, maxConcurrentCalls),
	}
	a.storeSettings(client, cfg)
	return a
}

// ApplyConfig swaps the agent's settings from a freshly loaded config. It
// is called when a SIGHUP config reload happens and is safe to use while
// the agent is running: requests already in flight keep the settings they
// started with, later turns use the new ones.
func (a *Agent) ApplyConfig(client *anthropic.Client, cfg *config.Config) {
	a.storeSettings(client, cfg)
}

// storeSettings builds a settings snapshot from cfg and publishes it.
func (a *Agent) storeSettings(client *anthropic.Client, cfg *config.Config) {
	a.settings.Store(&settings{
		client:           client,
		model:            anthropic.Model(cfg.Model),
		maxTokens:        cfg.MaxTokens,
		system:           cfg.System,
		stream:           cfg.Stream,
		contextWindow:    cfg.ContextWindow,
		compactThreshold: cfg.CompactThreshold,
	})
}

// Run starts the terminal REPL with the given (possibly resumed)
// conversation, persisting turns to store; blocks until quit or error.
func (a *Agent) Run(ctx context.Context, conversation []anthropic.MessageParam, store *session.Store) error {
	logging.Infof("Starting chat session with tools enabled")

	s := a.settings.Load()
	streamMode := "off"
	if s.stream {
		streamMode = "on"
	}
	fmt.Printf("Model: %s | streaming: %s\n", s.model, streamMode)
	fmt.Println("Chat with the agent (type /help for commands, ctrl-c or ctrl-d to quit)")
	if store != nil {
		if len(conversation) > 0 {
			fmt.Printf("Session: %s (resumed, %d messages)\n", store.Path(), len(conversation))
		} else {
			fmt.Printf("Session: %s\n", store.Path())
		}
	}

	for {
		fmt.Print("\u001b[94mYou\u001b[0m: ")
		userInput, ok := a.getUserMessage()
		if !ok {
			logging.Debugf("User input ended, breaking from chat loop")
			break
		}

		if userInput == "" {
			continue
		}

		logging.Debugf("User input received: %q", userInput)

		// Session commands are handled locally and never reach the model.
		switch strings.ToLower(userInput) {
		case "/help":
			printHelp()
			continue
		case "/clear":
			conversation = nil
			a.PersistClear(store)
			fmt.Println("(conversation history cleared)")
			continue
		case "/quit", "/exit":
			a.farewell(store)
			return nil
		}

		var err error
		conversation, err = a.HandleUserMessage(ctx, &replWriter{w: os.Stdout}, conversation, userInput, store)
		if err != nil {
			return err
		}
	}

	logging.Infof("Chat session ended")
	a.farewell(store)
	return nil
}

// farewell prints the exit message with the saved session's path.
func (a *Agent) farewell(store *session.Store) {
	fmt.Println("Goodbye!")
	if store != nil {
		fmt.Printf("(session saved: %s — resume with: agent -session %s)\n", store.Path(), store.Path())
	}
}

// maxToolRounds caps how many tool rounds a single user message may
// trigger, so a misbehaving model cannot loop forever.
const maxToolRounds = 25

// maxEmptyToolUses caps consecutive tool_use blocks with an empty name —
// a malformed model/gateway output that otherwise ping-pongs endlessly.
const maxEmptyToolUses = 3

// HandleUserMessage processes one user message: appends it, runs the
// model/tool loop, writes display output to w, and on success appends the
// turn to store (nil disables persistence). Returns the updated
// conversation, or an error with a partial one callers may discard.
func (a *Agent) HandleUserMessage(ctx context.Context, w io.Writer, conversation []anthropic.MessageParam, input string, store *session.Store) ([]anthropic.MessageParam, error) {
	// entryLen marks where this turn's messages start, persisted as a delta.
	entryLen := len(conversation)
	compacted := false
	// Compact between turns only (never inside the tool loop): the model
	// then sees summary + recent turns + the fresh input.
	if a.shouldCompact(conversation) {
		conversation = a.compactConversation(ctx, w, conversation)
		compacted = true
		entryLen = len(conversation)
	}
	conversation = append(conversation, anthropic.NewUserMessage(anthropic.NewTextBlock(input)))

	message, err := a.callModel(ctx, w, conversation)
	if err != nil {
		logging.Errorf("Error during inference: %v", err)
		return conversation, err
	}
	conversation = append(conversation, message.ToParam())

	// Keep processing until the model stops using tools.
	emptyToolUses := 0
	for round := 1; ; round++ {
		if round > maxToolRounds {
			fmt.Fprintf(w, "\u001b[31m(stopped after %d tool rounds — the model seems to be looping)\u001b[0m\n", maxToolRounds)
			logging.Errorf("Turn aborted after %d tool rounds", maxToolRounds)
			break
		}

		var toolResults []anthropic.ContentBlockParamUnion
		var hasToolUse bool
		var hasText bool
		var abortReason string

		logging.Debugf("Processing %d content blocks from model", len(message.Content))

		// Text and thinking blocks were already printed as they streamed
		// in (see callModel); only tool-use blocks are rendered here.
		for _, content := range message.Content {
			switch content.Type {
			case "text":
				hasText = true
			case "tool_use":
				hasToolUse = true
				toolUse := content.AsToolUse()
				logging.Debugf("Tool use detected: %s with input: %s", toolUse.Name, string(toolUse.Input))

				// A tool_use with an empty name is malformed output (seen
				// with gateways serializing calls to tools the model made
				// up). Answer it so the history stays well-formed, but
				// abort the turn if it repeats: replying with an error
				// just makes some models emit it again, forever.
				if toolUse.Name == "" {
					emptyToolUses++
					fmt.Fprintf(w, "\u001b[91mmalformed tool call\u001b[0m: empty tool name\n")
					toolResults = append(toolResults, anthropic.NewToolResultBlock(toolUse.ID, "invalid tool call: empty tool name", true))
					if emptyToolUses >= maxEmptyToolUses {
						abortReason = fmt.Sprintf("model sent %d consecutive malformed tool calls", emptyToolUses)
					}
					continue
				}
				emptyToolUses = 0

				fmt.Fprintf(w, "\u001b[96mtool\u001b[0m: %s(%s)\n", toolUse.Name, string(toolUse.Input))

				toolResult, toolErr := a.executeTool(w, toolUse)

				if toolErr != nil {
					toolResults = append(toolResults, anthropic.NewToolResultBlock(toolUse.ID, toolErr.Error(), true))
				} else {
					toolResults = append(toolResults, anthropic.NewToolResultBlock(toolUse.ID, toolResult, false))
				}
			}
		}

		// Malformed tool calls repeating: close the turn instead of
		// feeding the loop. Pending results are still delivered so the
		// conversation history stays well-formed.
		if abortReason != "" {
			if len(toolResults) > 0 {
				conversation = append(conversation, anthropic.NewUserMessage(toolResults...))
			}
			fmt.Fprintf(w, "\u001b[31m(stopping this turn: %s — likely a model/gateway issue; try rephrasing or switching model in config.json)\u001b[0m\n", abortReason)
			logging.Errorf("Turn aborted: %s", abortReason)
			break
		}

		// No more tool uses: this turn is complete.
		if !hasToolUse {
			if !hasText {
				fmt.Fprintf(w, "\u001b[31m(no text in response, stop_reason=%s — try increasing max_tokens in config)\u001b[0m\n", message.StopReason)
			}
			break
		}

		logging.Debugf("Sending %d tool results back to model", len(toolResults))
		toolResultMessage := anthropic.NewUserMessage(toolResults...)
		conversation = append(conversation, toolResultMessage)

		message, err = a.callModel(ctx, w, conversation)
		if err != nil {
			logging.Errorf("Error during followup inference: %v", err)
			return conversation, err
		}
		conversation = append(conversation, message.ToParam())

		logging.Debugf("Received followup response with %d content blocks", len(message.Content))
	}
	a.persistTurn(store, compacted, entryLen, conversation)
	return conversation, nil
}

// persistTurn appends the turn's messages (preceded by a compaction event
// when one ran) to the session log; failed turns are never persisted, so
// the log always ends on an API-valid state.
func (a *Agent) persistTurn(store *session.Store, compacted bool, base int, conversation []anthropic.MessageParam) {
	if store == nil {
		return
	}
	if compacted {
		if err := store.AppendCompact(conversation[:base]); err != nil {
			logging.Errorf("Failed to persist compaction: %v", err)
		}
	}
	for _, m := range conversation[base:] {
		if err := store.AppendMessage(m); err != nil {
			logging.Errorf("Failed to persist message: %v", err)
			break
		}
	}
}

// PersistClear records a conversation reset in the session log.
func (a *Agent) PersistClear(store *session.Store) {
	if store == nil {
		return
	}
	if err := store.AppendClear(); err != nil {
		logging.Errorf("Failed to persist clear: %v", err)
	}
}

// printHelp lists the session commands supported by the REPL.
func printHelp() {
	fmt.Println(`Commands:
  /help  show this help
  /clear clear conversation history
  /quit  exit (/exit and ctrl-d also work)`)
}

// executeTool finds a registered tool by name and runs it, writing the
// result (or error) to w for the user. An unregistered tool name is
// reported as an error back to the model so it can correct itself.
func (a *Agent) executeTool(w io.Writer, toolUse anthropic.ToolUseBlock) (string, error) {
	for _, tool := range a.tools {
		if tool.Name != toolUse.Name {
			continue
		}
		logging.Debugf("Executing tool: %s", tool.Name)
		result, err := tool.Function(toolUse.Input)
		if err != nil {
			logging.Errorf("Tool %s failed: %v", tool.Name, err)
			fmt.Fprintf(w, "\u001b[91merror\u001b[0m: %s\n", err.Error())
			return "", err
		}
		// Show a shortened result in the output; the model still
		// receives the full output.
		fmt.Fprintf(w, "\u001b[92mresult\u001b[0m: %s\n", truncateForDisplay(result))
		return result, nil
	}
	return "", fmt.Errorf("tool '%s' not found", toolUse.Name)
}

// maxDisplayChars caps what a tool result prints to the output.
const maxDisplayChars = 1000

// truncateForDisplay shortens long tool results shown to the user; the
// model always gets the full result.
func truncateForDisplay(s string) string {
	if len(s) <= maxDisplayChars {
		return s
	}
	return s[:maxDisplayChars] + fmt.Sprintf("... (%d chars total)", len(s))
}

// callModel sends the full conversation (and the tool registry) to the
// model via the Messages API. Depending on the snapshot's stream setting it
// either streams the response (text and thinking printed as they arrive)
// or waits for the complete response and renders it in one shot. All
// display output goes to w.
func (a *Agent) callModel(ctx context.Context, w io.Writer, conversation []anthropic.MessageParam) (*anthropic.Message, error) {
	// Take one snapshot: this request runs entirely with these settings,
	// even if a reload swaps in new ones mid-flight.
	s := a.settings.Load()

	anthropicTools := make([]anthropic.ToolUnionParam, 0, len(a.tools))
	for _, tool := range a.tools {
		anthropicTools = append(anthropicTools, anthropic.ToolUnionParam{
			OfTool: &anthropic.ToolParam{
				Name:        tool.Name,
				Description: anthropic.String(tool.Description),
				InputSchema: tool.InputSchema,
			},
		})
	}

	params := anthropic.MessageNewParams{
		Model:     s.model,
		MaxTokens: int64(s.maxTokens),
		Messages:  conversation,
		Tools:     anthropicTools,
	}
	if s.system != "" {
		params.System = []anthropic.TextBlockParam{{Text: s.system}}
	}

	logging.Debugf("Making API call with model: %s, max_tokens: %d and %d tools (streaming: %t)", params.Model, params.MaxTokens, len(anthropicTools), s.stream)
	logging.Debugf("==== >>>> Full request: sending %d messages to model ====", len(conversation))
	logJSON(conversation)

	// Bound concurrent model calls; waiting yields to a canceled context
	// (e.g. the browser disconnecting) immediately.
	select {
	case a.sem <- struct{}{}:
		defer func() { <-a.sem }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	if s.stream {
		return a.callModelStream(ctx, s.client, params, w)
	}
	return a.callModelBlocking(ctx, s.client, params, w)
}

// callModelBlocking waits for the complete response, then renders it in one
// shot to w. Callers rely on both response modes rendering here so the
// frontend stays agnostic of the transport.
func (a *Agent) callModelBlocking(ctx context.Context, client *anthropic.Client, params anthropic.MessageNewParams, w io.Writer) (*anthropic.Message, error) {
	message, err := withRetry(ctx, w, func() (*anthropic.Message, error) {
		return client.Messages.New(ctx, params)
	})
	if err != nil {
		logging.Errorf("API call failed: %v", err)
		return nil, err
	}

	logging.Debugf("==== <<<< Full response received from model ====")
	logJSON(message)
	logging.Debugf("Token usage: input=%d output=%d cache_write=%d cache_read=%d",
		message.Usage.InputTokens, message.Usage.OutputTokens,
		message.Usage.CacheCreationInputTokens, message.Usage.CacheReadInputTokens)

	for _, content := range message.Content {
		switch content.Type {
		case "text":
			fmt.Fprintf(w, "\u001b[93mAgent\u001b[0m: %s\n", content.Text)
		case "thinking":
			if content.Thinking != "" {
				fmt.Fprintf(w, "\u001b[90mAgent(thinking)\u001b[0m: %s\n", content.Thinking)
			}
		}
	}

	return message, nil
}

// callModelStream consumes the SSE event stream: text/thinking become
// visible as they are generated, tool inputs are assembled silently from
// input_json_delta events, and the fully assembled message is returned
// once the stream ends. All display output goes to w.
func (a *Agent) callModelStream(ctx context.Context, client *anthropic.Client, params anthropic.MessageNewParams, w io.Writer) (*anthropic.Message, error) {
	// Retry wraps the whole stream: a flaky stream restarts from scratch
	// (partial output above stays visible; the new attempt re-streams
	// the full response).
	return withRetry(ctx, w, func() (*anthropic.Message, error) {
		return a.consumeStream(ctx, client, params, w)
	})
}

// consumeStream opens one streaming request and assembles its message.
func (a *Agent) consumeStream(ctx context.Context, client *anthropic.Client, params anthropic.MessageNewParams, w io.Writer) (*anthropic.Message, error) {
	stream := client.Messages.NewStreaming(ctx, params)
	defer stream.Close()

	var message anthropic.Message
	var blocks []anthropic.ContentBlockUnion
	streamed := map[int64]bool{}

	for stream.Next() {
		event := stream.Current()
		switch event.Type {
		case "message_start":
			message = event.Message
			message.Content = nil
		case "content_block_start":
			block := anthropic.ContentBlockUnion{Type: event.ContentBlock.Type}
			if block.Type == "tool_use" {
				block.ID = event.ContentBlock.ID
				block.Name = event.ContentBlock.Name
			}
			blocks = append(blocks, block)
			if block.Type == "thinking" {
				// Thinking is delimited so frontends can render it as a
				// collapsible section; the REPL's writer translates the
				// markers back into its dim inline format.
				fmt.Fprint(w, "<thinking>\n")
			}
		case "content_block_delta":
			if int(event.Index) >= len(blocks) {
				continue
			}
			block := &blocks[event.Index]
			switch event.Delta.Type {
			case "text_delta":
				printPrefixOnce(w, streamed, event.Index, "\u001b[93mAgent\u001b[0m: ")
				block.Text += event.Delta.Text
				fmt.Fprint(w, event.Delta.Text)
			case "thinking_delta":
				block.Thinking += event.Delta.Thinking
				fmt.Fprint(w, event.Delta.Thinking)
			case "input_json_delta":
				block.Input = append(block.Input, event.Delta.PartialJSON...)
			case "signature_delta":
				block.Signature += event.Delta.Signature
			}
		case "content_block_stop":
			if int(event.Index) < len(blocks) && blocks[event.Index].Type == "thinking" {
				fmt.Fprint(w, "\n</thinking>\n")
			} else if streamed[event.Index] {
				fmt.Fprintln(w)
			}
		case "message_delta":
			message.StopReason = event.Delta.StopReason
			message.Usage.OutputTokens = event.Usage.OutputTokens
		}
	}

	if err := stream.Err(); err != nil {
		logging.Errorf("API call failed: %v", err)
		return nil, err
	}

	message.Content = blocks

	// Round-trip the assembled message through JSON. The SDK's variant
	// accessors (ContentBlockUnion.AsToolUse, Message.ToParam) rebuild
	// their values from the raw JSON captured at unmarshal time, not from
	// the exported fields we filled in while consuming the stream. Without
	// this re-unmarshal, tool names/ids silently vanish: tool execution
	// fails with "tool '' not found" and the conversation history that
	// goes back to the API degenerates into empty tool_use blocks.
	if data, err := json.Marshal(message); err != nil {
		logging.Errorf("Failed to re-assemble streamed message: %v", err)
	} else {
		var assembled anthropic.Message
		if err := json.Unmarshal(data, &assembled); err != nil {
			logging.Errorf("Failed to re-assemble streamed message: %v", err)
		} else {
			message = assembled
		}
	}

	logging.Debugf("==== <<<< Full response received from model ====")
	logJSON(message)
	logging.Debugf("Token usage: input=%d output=%d cache_write=%d cache_read=%d",
		message.Usage.InputTokens, message.Usage.OutputTokens,
		message.Usage.CacheCreationInputTokens, message.Usage.CacheReadInputTokens)

	return &message, nil
}

// printPrefixOnce prints prefix exactly once, before the first streamed
// delta of a content block is shown.
func printPrefixOnce(w io.Writer, streamed map[int64]bool, index int64, prefix string) {
	if streamed[index] {
		return
	}
	streamed[index] = true
	fmt.Fprint(w, prefix)
}

// replWriter translates the stream's thinking delimiters back into the
// REPL's dim inline format; everything else passes through unchanged.
type replWriter struct {
	w io.Writer
}

func (rw *replWriter) Write(p []byte) (int, error) {
	switch string(p) {
	case "<thinking>\n":
		fmt.Fprint(rw.w, "\u001b[90mAgent(thinking)\u001b[0m: ")
	case "\n</thinking>\n":
		fmt.Fprint(rw.w, "\n")
	default:
		if _, err := rw.w.Write(p); err != nil {
			return 0, err
		}
	}
	return len(p), nil
}

// logJSON marshals v to indented JSON and logs it at debug level.
func logJSON(v any) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		logging.Debugf("(failed to marshal to JSON: %v)", err)
		return
	}
	logging.Debugf("%s", data)
}
