package main

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestReadSearchAndFileListing(t *testing.T) {
	m := model{root: t.TempDir()}
	if err := os.MkdirAll(filepath.Join(m.root, "src", "nested"), 0755); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string]string{
		"src/a.txt":        "first\r\nTODO: build\r\ntodo: lowercase\r\n",
		"src/b.txt":        "feature TODO: test\n",
		"src/.env":         "TODO: secret\n",
		"src/c.bin":        "\x00TODO: binary\n",
		"src/nested/c.txt": "TODO: nested\n",
		"other.txt":        "TODO: unrelated\n",
	} {
		if err := os.WriteFile(filepath.Join(m.root, filepath.FromSlash(name)), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tt := range []struct {
		name, args, want string
		unordered        bool
	}{
		{"plain read", `{"path":"src/b.txt"}`, "feature TODO: test\n", false},
		{"literal search", `{"path":"src","pattern":"TODO:"}`, "src/a.txt:2:TODO: build\nsrc/b.txt:1:feature TODO: test\nsrc/nested/c.txt:1:TODO: nested\n", true},
		{"preserve spaces", `{"path":"src","pattern":" TODO:"}`, "src/b.txt:1:feature TODO: test\n", false},
		{"single file", `{"path":"src/a.txt","pattern":"build"}`, "src/a.txt:2:TODO: build\n", false},
		{"list files", `{"path":"src","list_files":true}`, "src/a.txt\nsrc/b.txt\nsrc/c.bin\nsrc/nested/c.txt\n", true},
		{"no matches", `{"path":".","pattern":"TODO.*"}`, "No matches.", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			request, err := m.prepareTool(ToolCall{Function: ToolFunction{Name: "read", Arguments: json.RawMessage(tt.args)}})
			if err != nil {
				t.Fatal(err)
			}
			got, err := runTool(context.Background(), m.root, request)
			matches := got == tt.want
			if tt.unordered {
				matches = slices.Equal(slices.Sorted(strings.SplitSeq(got, "\n")), slices.Sorted(strings.SplitSeq(tt.want, "\n")))
			}
			if err != nil || !matches {
				t.Fatalf("result = %q, err = %v, want %q", got, err, tt.want)
			}
		})
	}
}

func TestSearchDirectoryReadsOnlyTheRemainingEntryBudget(t *testing.T) {
	remaining := searchReadDirBatch + 3
	var requested []int
	visited := 0
	err := scanSearchDirectory(context.Background(), func(n int) ([]fs.DirEntry, error) {
		if n <= 0 || n > min(searchReadDirBatch, remaining) {
			t.Fatalf("unbounded directory read: requested %d with %d remaining", n, remaining)
		}
		requested = append(requested, n)
		return make([]fs.DirEntry, n), nil
	}, &remaining, func(fs.DirEntry) error {
		visited++
		return nil
	})
	if err != fs.SkipAll || remaining != 0 || !slices.Equal(requested, []int{searchReadDirBatch, 3}) || visited != searchReadDirBatch+3 {
		t.Fatalf("requested=%v visited=%d remaining=%d err=%v", requested, visited, remaining, err)
	}
}

func TestWorkspaceSearchTruncatesAtUTF8Boundaries(t *testing.T) {
	root := t.TempDir()
	line := "first:" + strings.Repeat("界", searchMaxLineBytes) + "last"
	if err := os.WriteFile(filepath.Join(root, "matches.txt"), []byte(line), 0600); err != nil {
		t.Fatal(err)
	}
	got, err := searchWorkspace(context.Background(), root, ".", "first")
	if err != nil || !utf8.ValidString(got) || !strings.HasPrefix(got, "matches.txt:1:first:") || !strings.HasSuffix(got, "last\n") || !strings.Contains(got, "line truncated") {
		t.Fatalf("truncated result = %q, %v", got, err)
	}
}

func TestWorkspaceSearchSkipsEscapingSymlinks(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("needle"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		if runtime.GOOS == "windows" {
			t.Skipf("unable to create symlink: %v", err)
		}
		t.Fatal(err)
	}
	got, err := searchWorkspace(context.Background(), root, ".", "needle")
	if err != nil || got != "No matches." {
		t.Fatalf("workspace search = %q, %v", got, err)
	}
	if got, err := searchWorkspace(context.Background(), root, "link/secret.txt", "needle"); err == nil || got != "" {
		t.Fatalf("search through an escaping symlink = %q, %v", got, err)
	}
}

func TestReadSearchRejectsInvalidArguments(t *testing.T) {
	m := model{root: t.TempDir()}
	for _, args := range []string{
		`{"path":".","pattern":""}`,
		`{"path":".","pattern":"two\nlines"}`,
		`{"path":".","pattern":"TODO","list_files":true}`,
		`{"path":".","list_files":1}`,
		`{"path":"../outside","pattern":"TODO"}`,
	} {
		_, err := m.prepareTool(ToolCall{Function: ToolFunction{Name: "read", Arguments: json.RawMessage(args)}})
		if err == nil {
			t.Errorf("accepted invalid arguments %s", args)
		}
	}
}

func TestWorkspaceSearchStopsAtResultLimitAndCancellation(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "matches.txt"), []byte(strings.Repeat("needle\n", searchMaxResults+10)), 0600); err != nil {
		t.Fatal(err)
	}
	got, err := searchWorkspace(context.Background(), root, ".", "needle")
	if err != nil || strings.Count(got, ":needle\n") != searchMaxResults || !strings.Contains(got, "limit reached") {
		t.Fatalf("result cap failed: %q, %v", got, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := searchWorkspace(ctx, root, ".", "needle"); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled search error = %v", err)
	}
}

func TestToolLoopSearchApproval(t *testing.T) {
	for _, tt := range []struct {
		name, tool, args string
		wantApproval     bool
	}{
		{"workspace search", "read", `{"path":".","pattern":"TODO"}`, false},
		{"bash search", "bash", `{"command":"rg TODO src/"}`, true},
		{"compound shell command", "bash", `{"command":"rg TODO src/ | head"}`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := model{root: t.TempDir(), messages: []ChatMessage{{Role: "assistant", ToolCalls: []ToolCall{{
				ID: "call-search", Function: ToolFunction{Name: tt.tool, Arguments: json.RawMessage(tt.args)},
			}}}}}
			updated, _ := m.handleNextToolCall()
			m = updated.(model)
			if (m.pending != nil) != tt.wantApproval || (m.activeTool != nil) == tt.wantApproval {
				t.Fatalf("pending = %v, active = %v, want approval = %v", m.pending, m.activeTool, tt.wantApproval)
			}
			if m.cancel != nil {
				m.cancel()
			}
		})
	}
}
