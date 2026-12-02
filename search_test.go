package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestReadSearchAndFileListing(t *testing.T) {
	m := model{root: t.TempDir()}
	if err := os.Mkdir(filepath.Join(m.root, "src"), 0755); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string]string{
		"src/a.txt": "first\r\nTODO: build\r\ntodo: lowercase\r\n",
		"src/b.txt": "feature TODO: test\n",
		"src/.env":  "TODO: secret\n",
		"src/c.bin": "\x00TODO: binary\n",
		"other.txt": "TODO: unrelated\n",
	} {
		if err := os.WriteFile(filepath.Join(m.root, filepath.FromSlash(name)), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tt := range []struct {
		name, args, want string
	}{
		{"plain read", `{"path":"src/b.txt"}`, "feature TODO: test\n"},
		{"literal search", `{"path":"src","pattern":"TODO:"}`, "src/a.txt:2:TODO: build\nsrc/b.txt:1:feature TODO: test\n"},
		{"preserve spaces", `{"path":"src","pattern":" TODO:"}`, "src/b.txt:1:feature TODO: test\n"},
		{"single file", `{"path":"src/a.txt","pattern":"build"}`, "src/a.txt:2:TODO: build\n"},
		{"list files", `{"path":"src","list_files":true}`, "src/a.txt\nsrc/b.txt\nsrc/c.bin\n"},
		{"no matches", `{"path":".","pattern":"TODO.*"}`, "No matches."},
	} {
		t.Run(tt.name, func(t *testing.T) {
			request, err := m.prepareTool(ToolCall{Function: ToolFunction{Name: "read", Arguments: json.RawMessage(tt.args)}})
			if err != nil {
				t.Fatal(err)
			}
			got, err := runTool(context.Background(), m.root, request)
			if err != nil || got != tt.want {
				t.Fatalf("result = %q, err = %v, want %q", got, err, tt.want)
			}
		})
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
