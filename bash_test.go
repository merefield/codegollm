package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestBashTimeoutConfigAndApproval(t *testing.T) {
	m := model{cfg: Config{BashTimeout: 90 * time.Second, BashMaxTimeout: 10 * time.Minute}}
	prepare := func(args string) (toolRequest, error) {
		return m.prepareTool(ToolCall{Function: ToolFunction{Name: "bash", Arguments: json.RawMessage(args)}})
	}
	standard, err := prepare(`{"command":"go test ./..."}`)
	if err != nil || standard.Timeout != 90*time.Second || approvalKey(standard) != "bash:go test ./..." {
		t.Fatalf("wrong default or legacy approval: %#v, %v", standard, err)
	}
	long, err := prepare(`{"command":"go test ./...","timeout":"5m"}`)
	if err != nil || long.Timeout != 5*time.Minute || approvalKey(long) == approvalKey(standard) {
		t.Fatalf("extended timeout inherited existing approval: %#v, %v", long, err)
	}
	m.pending = &long
	if !strings.Contains(m.View(), "Extended timeout 5m0s") {
		t.Fatal("approval does not show the extended timeout")
	}
	m.cfg.BashTimeout = 5 * time.Minute
	standard, err = prepare(`{"command":"go test ./..."}`)
	if err != nil || approvalKey(standard) != approvalKey(long) {
		t.Fatalf("increased default should have the same explicit approval as an equal override: %#v, %v", standard, err)
	}
	for _, timeout := range []string{"", "0s", "-1m", "soon", "11m"} {
		args, err := json.Marshal(map[string]string{"command": "true", "timeout": timeout})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := prepare(string(args)); err == nil {
			t.Errorf("accepted invalid or over-maximum timeout %q", timeout)
		}
	}
}

func TestLoadBashTimeouts(t *testing.T) {
	dir := t.TempDir()
	cfg, err := loadConfigFromDir(t, dir)
	if err != nil || cfg.BashTimeout != defaultBashTimeout || cfg.BashMaxTimeout != defaultBashMaxTimeout {
		t.Fatalf("unexpected default timeout configuration: %+v, %v", cfg, err)
	}
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte("bash_timeout: 40s\nbash_max_timeout: 6m\n"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, err = loadConfigFromDir(t, dir)
	if err != nil || cfg.BashTimeout != 40*time.Second || cfg.BashMaxTimeout != 6*time.Minute {
		t.Fatalf("invalid configured timeouts: %+v, %v", cfg, err)
	}
	if err := os.WriteFile(path, []byte("bash_timeout: 2m\nbash_max_timeout: 1m\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadConfigFromDir(t, dir); err == nil {
		t.Fatal("accepted a default timeout larger than the maximum")
	}
}

func TestBashTimeoutUsesEarliestDeadlineAndKeepsOutput(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash is required")
	}
	root := t.TempDir()
	for _, goalDeadline := range []bool{false, true} {
		parent, cancel := context.WithCancel(context.Background())
		timeout := 150 * time.Millisecond
		if goalDeadline {
			cancel()
			parent, cancel = context.WithTimeout(context.Background(), timeout)
			timeout = 10 * time.Second
		}
		req := toolRequest{Name: "bash", Timeout: timeout, Args: map[string]string{"command": "printf started; sleep 10"}}
		out, err := runTool(parent, root, req)
		cancel()
		if !errors.Is(err, context.DeadlineExceeded) || out != "started" {
			t.Fatalf("goal deadline=%v: got output %q, error %v", goalDeadline, out, err)
		}
		if got := strings.Contains(err.Error(), "command interrupted"); got != goalDeadline {
			t.Fatalf("goal deadline=%v: incorrect deadline source in %v", goalDeadline, err)
		}
	}
}

func TestBashSchemaKeepsFourToolsAndMakesTimeoutOptional(t *testing.T) {
	tools := toolSchemas()
	if len(tools) != 4 {
		t.Fatalf("tool count = %d", len(tools))
	}
	bash := responsesTools(tools)[3]
	if bash.Name != "bash" || bash.Strict || len(bash.Parameters["required"].([]string)) != 1 ||
		bash.Parameters["properties"].(map[string]any)["timeout"] == nil {
		t.Fatalf("bash timeout is not optional: %#v", bash)
	}
}
