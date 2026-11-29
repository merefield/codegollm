package main

import (
	"context"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

const (
	defaultBashTimeout    = 2 * time.Minute
	defaultBashMaxTimeout = 30 * time.Minute
)

func (cfg Config) configureBashTimeout(req *toolRequest) error {
	defaultTimeout, maxTimeout := cfg.BashTimeout, cfg.BashMaxTimeout
	if defaultTimeout == 0 {
		defaultTimeout = defaultBashTimeout
	}
	if maxTimeout == 0 {
		maxTimeout = defaultBashMaxTimeout
	}
	req.Timeout = defaultTimeout
	if raw, supplied := req.Args["timeout"]; supplied {
		timeout, err := time.ParseDuration(strings.TrimSpace(raw))
		if err != nil || timeout <= 0 {
			return fmt.Errorf("bash timeout %q must be a positive duration, such as 30s or 5m", raw)
		}
		req.Timeout = timeout
	}
	if req.Timeout > maxTimeout {
		return fmt.Errorf("bash timeout %s exceeds configured maximum %s", req.Timeout, maxTimeout)
	}
	// Legacy approvals authorized at most the original two-minute execution time.
	req.ExtendedTimeout = req.Timeout > min(defaultTimeout, defaultBashTimeout)
	if req.ExtendedTimeout {
		req.Preview += "\nExtended timeout " + req.Timeout.String()
	} else {
		req.Preview += "\nTimeout " + req.Timeout.String()
	}
	return nil
}

func runBash(parent context.Context, root string, req toolRequest) (string, error) {
	timeout := req.Timeout
	if timeout == 0 {
		timeout = defaultBashTimeout
	}
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "bash", "-lc", req.Args["command"])
	cmd.Dir = root
	cmd.WaitDelay = time.Second
	cancelBashProcess(cmd)
	out, err := cmd.CombinedOutput()
	if parent.Err() != nil {
		return string(out), fmt.Errorf("command interrupted: %w", parent.Err())
	}
	if ctx.Err() == context.DeadlineExceeded {
		return string(out), fmt.Errorf("command timed out after %s: %w", timeout, ctx.Err())
	}
	return string(out), err
}
