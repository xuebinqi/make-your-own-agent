// Package tools defines the agent's tool set: each tool is a name,
// description, input schema and a local Go function that the agent
// executes when the model requests it via a tool_use block.
package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/invopop/jsonschema"

	"make-your-own-agent/internal/logging"
)

// ToolDefinition couples the protocol-facing tool description (what the model
// sees) with the local implementation (what actually runs).
type ToolDefinition struct {
	Name        string
	Description string
	InputSchema anthropic.ToolInputSchemaParam
	Function    func(input json.RawMessage) (string, error)
}

// maxListEntries caps list_files results to protect the context window.
const maxListEntries = 200

// maxOutputChars caps bash/code_search output sent back to the model.
const maxOutputChars = 20000

// bashTimeout caps bash command execution: a hung command (e.g. tail -f)
// would otherwise block the conversation's turn forever. It is a var so
// tests can shorten it.
var bashTimeout = 60 * time.Second

// All returns the agent's tool registry.
func All() []ToolDefinition {
	return []ToolDefinition{
		ReadFileDefinition,
		ListFilesDefinition,
		BashDefinition,
		EditFileDefinition,
		CodeSearchDefinition,
	}
}

// --- Tool definitions -----------------------------------------------------

var ReadFileDefinition = ToolDefinition{
	Name:        "read_file",
	Description: "Read the contents of a given relative file path. Use this when you want to see what's inside a file. Do not use this with directory names.",
	InputSchema: ReadFileInputSchema,
	Function:    ReadFile,
}

var ListFilesDefinition = ToolDefinition{
	Name:        "list_files",
	Description: "List files and directories at a given path (non-recursive, ignoring .git and other noise). If no path is provided, lists files in the current directory.",
	InputSchema: ListFilesInputSchema,
	Function:    ListFiles,
}

var BashDefinition = ToolDefinition{
	Name:        "bash",
	Description: "Execute a bash command and return its output. Use this to run shell commands. Prefer read-only commands unless the user asked for changes. Commands are capped at 60 seconds and killed after that; split long-running work into steps.",
	InputSchema: BashInputSchema,
	Function:    Bash,
}

var EditFileDefinition = ToolDefinition{
	Name: "edit_file",
	Description: `Make edits to a text file.

Replaces 'old_str' with 'new_str' in the given file. 'old_str' and 'new_str' MUST be different from each other.

If the file specified with path doesn't exist, it will be created.
`,
	InputSchema: EditFileInputSchema,
	Function:    EditFile,
}

var CodeSearchDefinition = ToolDefinition{
	Name: "code_search",
	Description: `Search for code patterns using ripgrep (rg).

Use this to find code patterns, function definitions, variable usage, or any text in the codebase.
You can search by pattern, file type, or directory.`,
	InputSchema: CodeSearchInputSchema,
	Function:    CodeSearch,
}

// --- Input schemas --------------------------------------------------------

type ReadFileInput struct {
	Path string `json:"path" jsonschema_description:"The relative path of a file in the working directory."`
}

var ReadFileInputSchema = GenerateSchema[ReadFileInput]()

type ListFilesInput struct {
	Path string `json:"path,omitempty" jsonschema_description:"Optional relative path to list files from. Defaults to current directory if not provided."`
}

var ListFilesInputSchema = GenerateSchema[ListFilesInput]()

type BashInput struct {
	Command string `json:"command" jsonschema_description:"The bash command to execute."`
}

var BashInputSchema = GenerateSchema[BashInput]()

type EditFileInput struct {
	Path   string `json:"path" jsonschema_description:"The path to the file"`
	OldStr string `json:"old_str" jsonschema_description:"Text to search for - must match exactly and must only have one match exactly"`
	NewStr string `json:"new_str" jsonschema_description:"Text to replace old_str with"`
}

var EditFileInputSchema = GenerateSchema[EditFileInput]()

type CodeSearchInput struct {
	Pattern       string `json:"pattern" jsonschema_description:"The search pattern or regex to look for"`
	Path          string `json:"path,omitempty" jsonschema_description:"Optional path to search in (file or directory)"`
	FileType      string `json:"file_type,omitempty" jsonschema_description:"Optional file extension to limit search to (e.g., 'go', 'js', 'py')"`
	CaseSensitive bool   `json:"case_sensitive,omitempty" jsonschema_description:"Whether the search should be case sensitive (default: false)"`
}

var CodeSearchInputSchema = GenerateSchema[CodeSearchInput]()

// --- Tool implementations ---------------------------------------------------

// ReadFile returns the contents of the file at the given path.
func ReadFile(input json.RawMessage) (string, error) {
	readFileInput := ReadFileInput{}
	if err := json.Unmarshal(input, &readFileInput); err != nil {
		return "", fmt.Errorf("invalid input for read_file: %w", err)
	}

	content, err := os.ReadFile(readFileInput.Path)
	if err != nil {
		return "", err
	}
	return truncate(string(content)), nil
}

// ListFiles lists the entries of a directory, skipping VCS/editor noise.
func ListFiles(input json.RawMessage) (string, error) {
	listFilesInput := ListFilesInput{}
	if err := json.Unmarshal(input, &listFilesInput); err != nil {
		return "", fmt.Errorf("invalid input for list_files: %w", err)
	}

	dir := "."
	if listFilesInput.Path != "" {
		dir = listFilesInput.Path
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}

	var files []string
	for _, e := range entries {
		// Skip VCS / editor / cache noise that would pollute the context.
		name := e.Name()
		if strings.HasPrefix(name, ".") && name != "." && name != ".." {
			continue
		}
		if e.IsDir() {
			files = append(files, name+"/")
		} else {
			files = append(files, name)
		}
		if len(files) >= maxListEntries {
			files = append(files, fmt.Sprintf("... (showing first %d entries)", maxListEntries))
			break
		}
	}

	result, err := json.Marshal(files)
	if err != nil {
		return "", err
	}
	return string(result), nil
}

// Bash executes a shell command and returns its combined output.
// Command failure is reported as content (not an error) so the model can
// see the failure and retry with a corrected command.
func Bash(input json.RawMessage) (string, error) {
	bashInput := BashInput{}
	if err := json.Unmarshal(input, &bashInput); err != nil {
		return "", fmt.Errorf("invalid input for bash: %w", err)
	}

	logging.Debugf("Executing bash command: %s", bashInput.Command)
	ctx, cancel := context.WithTimeout(context.Background(), bashTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "bash", "-c", bashInput.Command)
	output, err := cmd.CombinedOutput()
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return fmt.Sprintf("Command timed out after %s and was killed\nOutput: %s", bashTimeout, truncate(string(output))), nil
	}
	if err != nil {
		return fmt.Sprintf("Command failed with error: %s\nOutput: %s", err.Error(), truncate(string(output))), nil
	}
	return truncate(strings.TrimSpace(string(output))), nil
}

// EditFile replaces old_str with new_str in a file. With an empty old_str it
// appends (existing file) or creates the file. The match must be unique.
func EditFile(input json.RawMessage) (string, error) {
	editFileInput := EditFileInput{}
	if err := json.Unmarshal(input, &editFileInput); err != nil {
		return "", fmt.Errorf("invalid input for edit_file: %w", err)
	}

	if editFileInput.Path == "" || editFileInput.OldStr == editFileInput.NewStr {
		return "", fmt.Errorf("invalid input parameters")
	}

	logging.Debugf("Editing file: %s (replacing %d chars with %d chars)", editFileInput.Path, len(editFileInput.OldStr), len(editFileInput.NewStr))
	content, err := os.ReadFile(editFileInput.Path)
	if err != nil {
		if os.IsNotExist(err) && editFileInput.OldStr == "" {
			logging.Debugf("File does not exist, creating new file: %s", editFileInput.Path)
			return createNewFile(editFileInput.Path, editFileInput.NewStr)
		}
		return "", err
	}

	oldContent := string(content)

	var newContent string
	if editFileInput.OldStr == "" {
		// Special case: empty old_str means appending to the file.
		newContent = oldContent + editFileInput.NewStr
	} else {
		// Count occurrences first to ensure we have exactly one match.
		count := strings.Count(oldContent, editFileInput.OldStr)
		if count == 0 {
			return "", fmt.Errorf("old_str not found in file")
		}
		if count > 1 {
			return "", fmt.Errorf("old_str found %d times in file, must be unique", count)
		}
		newContent = strings.Replace(oldContent, editFileInput.OldStr, editFileInput.NewStr, 1)
	}

	if err := os.WriteFile(editFileInput.Path, []byte(newContent), 0644); err != nil {
		return "", err
	}

	logging.Debugf("Successfully edited file %s", editFileInput.Path)
	return "OK", nil
}

// createNewFile creates (and its parent directories, if needed) a new file.
func createNewFile(filePath, content string) (string, error) {
	logging.Debugf("Creating new file: %s (%d bytes)", filePath, len(content))
	dir := path.Dir(filePath)
	if dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return "", fmt.Errorf("failed to create directory: %w", err)
		}
	}

	if err := os.WriteFile(filePath, []byte(content), 0644); err != nil {
		return "", fmt.Errorf("failed to create file: %w", err)
	}
	return fmt.Sprintf("Successfully created file %s", filePath), nil
}

// CodeSearch searches the codebase with ripgrep. It returns at most 50
// matching lines; rg's "no matches" exit code is treated as a normal result.
func CodeSearch(input json.RawMessage) (string, error) {
	codeSearchInput := CodeSearchInput{}
	if err := json.Unmarshal(input, &codeSearchInput); err != nil {
		return "", fmt.Errorf("invalid input for code_search: %w", err)
	}

	if codeSearchInput.Pattern == "" {
		return "", fmt.Errorf("pattern is required")
	}

	logging.Debugf("Searching for pattern: %s", codeSearchInput.Pattern)

	args := []string{"rg", "--line-number", "--with-filename", "--color=never"}
	if !codeSearchInput.CaseSensitive {
		args = append(args, "--ignore-case")
	}
	if codeSearchInput.FileType != "" {
		args = append(args, "--type", codeSearchInput.FileType)
	}
	args = append(args, codeSearchInput.Pattern)
	if codeSearchInput.Path != "" {
		args = append(args, codeSearchInput.Path)
	} else {
		args = append(args, ".")
	}

	logging.Debugf("Executing ripgrep with args: %v", args)
	cmd := exec.Command(args[0], args[1:]...)
	output, err := cmd.Output()

	// ripgrep returns exit code 1 when no matches are found: not an error.
	if err != nil {
		if exitError, ok := err.(*exec.ExitError); ok && exitError.ExitCode() == 1 {
			return "No matches found", nil
		}
		return "", fmt.Errorf("search failed: %w", err)
	}

	result := strings.TrimSpace(string(output))
	lines := strings.Split(result, "\n")

	logging.Debugf("Found %d matches for pattern: %s", len(lines), codeSearchInput.Pattern)

	// Limit output to prevent overwhelming responses.
	if len(lines) > 50 {
		result = strings.Join(lines[:50], "\n") + fmt.Sprintf("\n... (showing first 50 of %d matches)", len(lines))
	}
	return truncate(result), nil
}

// truncate caps s at maxOutputChars so large tool results don't blow up the
// conversation history.
func truncate(s string) string {
	if len(s) <= maxOutputChars {
		return s
	}
	return s[:maxOutputChars] + fmt.Sprintf("\n... (output truncated, %d chars total)", len(s))
}

// GenerateSchema builds the JSON schema for a tool's input struct via
// reflection, so struct fields and schema never drift apart.
func GenerateSchema[T any]() anthropic.ToolInputSchemaParam {
	reflector := jsonschema.Reflector{
		AllowAdditionalProperties: false,
		DoNotReference:            true,
	}
	var v T

	schema := reflector.Reflect(v)

	return anthropic.ToolInputSchemaParam{
		Properties: schema.Properties,
	}
}
