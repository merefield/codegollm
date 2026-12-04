package main

import (
	"strconv"
	"strings"
	"unicode"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
	"github.com/yuin/goldmark/v2/ast"
	"github.com/yuin/goldmark/v2/parser"
)

var assistantMarkdownParser = parser.New()

// Bubble Tea redraws while tools are running. Cache recent replies at the current width.
type markdownCache struct {
	width   int
	entries map[string]string
}

func (c *markdownCache) render(text string, width int) string {
	if c == nil {
		return renderAssistantMarkdown(text, width)
	}
	if c.width == width {
		if output, ok := c.entries[text]; ok {
			return output
		}
	}
	if c.width != width || c.entries == nil || len(c.entries) >= 32 {
		c.width, c.entries = width, make(map[string]string)
	}
	output := renderAssistantMarkdown(text, width)
	c.entries[text] = output
	return output
}

func renderAssistantMarkdown(text string, width int) string {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = markdownTerminalText(ansi.Strip(text))
	source := markdownSource(text)
	output := source.blocks(assistantMarkdownParser.Parse(source), width, "\n\n")
	if output == "" {
		return ansi.Wrap(text, width, "")
	}
	return output
}

type markdownSource []byte

func (source markdownSource) blocks(parent ast.Node, width int, separator string) string {
	var blocks []string
	for node := parent.FirstChild(); node != nil; node = node.NextSibling() {
		var block string
		switch node := node.(type) {
		case *ast.Heading:
			block = source.prose(node, width, lipgloss.NewStyle().Bold(true))
		case *ast.Paragraph:
			block = source.prose(node, width, lipgloss.NewStyle())
		case *ast.CodeBlock:
			code := strings.TrimSuffix(node.Value.Str(source), "\n")
			code = strings.ReplaceAll(code, "\t", "    ")
			block = prefixMarkdownLines(ansi.Hardwrap(code, max(1, width-2), true), "  ", "  ")
		case *ast.List:
			block = source.list(node, width)
		case *ast.Blockquote:
			quote := source.blocks(node, max(1, width-2), "\n\n")
			block = prefixMarkdownLines(quote, "│ ", "│ ")
		case *ast.ThematicBreak:
			block = strings.Repeat("─", min(12, width))
		case *ast.HTMLBlock:
			block = ansi.Wrap(strings.TrimSuffix(node.Value.Str(source), "\n"), width, "")
		}
		if block != "" {
			blocks = append(blocks, block)
		}
	}
	return strings.Join(blocks, separator)
}

func (source markdownSource) list(list *ast.List, width int) string {
	var items []string
	number := list.Start
	for item := list.FirstChild(); item != nil; item = item.NextSibling() {
		prefix := "• "
		if list.IsOrdered() {
			prefix = strconv.Itoa(number) + ". "
			number++
		}
		indent := ansi.StringWidth(prefix)
		content := source.blocks(item, max(1, width-indent), "\n")
		items = append(items, prefixMarkdownLines(content, prefix, strings.Repeat(" ", indent)))
	}
	return strings.Join(items, "\n")
}

func prefixMarkdownLines(text, first, rest string) string {
	return first + strings.ReplaceAll(text, "\n", "\n"+rest)
}

func (source markdownSource) prose(node ast.Node, width int, style lipgloss.Style) string {
	var b strings.Builder
	source.inlines(&b, node, style)
	return ansi.Wrap(b.String(), width, "")
}

func (source markdownSource) inlines(b *strings.Builder, parent ast.Node, style lipgloss.Style) {
	for node := parent.FirstChild(); node != nil; node = node.NextSibling() {
		switch node := node.(type) {
		case *ast.Text:
			b.WriteString(style.Render(markdownTerminalText(node.Value.Value(source))))
			if node.SoftLineBreak() || node.HardLineBreak() {
				b.WriteByte('\n')
			}
		case *ast.Strong:
			source.inlines(b, node, style.Bold(true))
		case *ast.Emphasis:
			source.inlines(b, node, style.Italic(true))
		case *ast.CodeSpan:
			b.WriteString(style.Reverse(true).Render(markdownTerminalText(node.Value.Value(source))))
		case *ast.Link:
			source.inlines(b, node, style.Underline(true))
			b.WriteString(" (" + markdownTerminalText(node.Destination.Value(source)) + ")")
		case *ast.Image:
			source.inlines(b, node, style)
			b.WriteString(" (" + markdownTerminalText(node.Destination.Value(source)) + ")")
		case *ast.AutoLink:
			b.WriteString(style.Underline(true).Render(markdownTerminalText(node.Label.Value(source))))
		case *ast.RawHTML:
			b.WriteString(style.Render(node.Value.Value(source)))
		}
	}
}

// Strip control characters from displayed text, including decoded character references.
func markdownTerminalText(text string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, text)
}
