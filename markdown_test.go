package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/charmbracelet/x/ansi"
)

func TestAssistantMarkdownDisplayPreservesSessionText(t *testing.T) {
	source := "# Changes\n\n**Updated** the *parser* in `search.go`.\n\n" +
		"3. Add tests\n   - Cover empty input\n4. Run checks\n\n" +
		"> [Details](https://example.test/docs)\n\n```go\nfunc run() {\n    check()\n}\n```"
	m := model{width: 80, sessionPath: filepath.Join(t.TempDir(), "session.json"), replyMarkdown: &markdownCache{}}
	updated, _ := m.Update(assistantMsg{msg: ChatMessage{Role: "assistant", Content: source}})
	m = updated.(model)
	styled := m.renderLogLine(m.logs[0])
	rendered := ansi.Strip(styled)
	for _, want := range []string{
		"assistant: Changes", "Updated the parser in search.go.", "3. Add tests", "   • Cover empty input", "4. Run checks",
		"│ Details (https://example.test/docs)", "\n             func run() {", "\n                 check()",
	} {
		if !strings.Contains(rendered, want) {
			t.Errorf("missing %q in %q", want, rendered)
		}
	}
	if rendered == styled || strings.Contains(rendered, "```") || strings.Contains(rendered, "**") {
		t.Fatalf("expected styled Markdown output, got %q", styled)
	}
	state, err := loadSession(m.sessionPath)
	if err != nil || len(state.Messages) != 1 || state.Messages[0].Content != source {
		t.Fatalf("saved session lost original Markdown: %+v, %v", state, err)
	}
	toolOutput := ansi.Strip(m.renderLogLine(logLine{Kind: "tool", Text: "# Output\n**literal**"}))
	if !strings.Contains(toolOutput, "# Output") || !strings.Contains(toolOutput, "**literal**") {
		t.Fatalf("tool output was interpreted as Markdown: %q", toolOutput)
	}
}

func TestMarkdownCacheRewrapsAtNewTerminalWidth(t *testing.T) {
	var cache markdownCache
	input := "**界面** words wrap cleanly around the terminal's edge."
	wide := cache.render(input, 60)
	narrow := cache.render(input, 18)
	if strings.Contains(wide, "\n") || !strings.Contains(narrow, "\n") || cache.width != 18 || cache.entries[input] != narrow {
		t.Fatalf("cached layouts have incorrect widths: wide=%q narrow=%q", wide, narrow)
	}
	for line := range strings.SplitSeq(narrow, "\n") {
		if ansi.StringWidth(line) > 18 {
			t.Fatalf("wrapped line exceeds terminal width: %q", line)
		}
	}
}

func TestAssistantMarkdownFiltersTerminalControls(t *testing.T) {
	got := renderAssistantMarkdown("Before\x1b[2J after\a &#27;[2J", 72)
	if strings.ContainsAny(got, "\x1b\a") || !strings.Contains(got, "Before after") {
		t.Fatalf("unexpected terminal controls or missing text: %q", got)
	}
}
