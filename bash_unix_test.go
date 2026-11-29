//go:build unix

package main

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestBashCancellationStopsChildProcesses(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash is required")
	}
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	type outcome struct {
		output string
		err    error
	}
	result := make(chan outcome, 1)
	go func() {
		output, err := runBash(ctx, root, toolRequest{Timeout: 10 * time.Second, Args: map[string]string{
			"command": "printf codegollm-test-command-started; (touch ready; while [ ! -f release ]; do sleep 0.05; done; touch escaped) & wait",
		}})
		result <- outcome{output: output, err: err}
	}()
	for {
		_, err := os.Stat(filepath.Join(root, "ready"))
		if err == nil {
			break
		}
		if !errors.Is(err, os.ErrNotExist) || ctx.Err() != nil {
			t.Fatalf("child never became ready: %v", err)
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	select {
	case got := <-result:
		if !errors.Is(got.err, context.Canceled) || !strings.Contains(got.output, "codegollm-test-command-started") {
			t.Fatalf("cancellation returned output %q, error %v", got.output, got.err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled command did not exit")
	}
	if err := os.WriteFile(filepath.Join(root, "release"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	time.Sleep(150 * time.Millisecond)
	if _, err := os.Stat(filepath.Join(root, "escaped")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("child process survived cancellation: %v", err)
	}
}
