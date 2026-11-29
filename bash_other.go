//go:build !unix

package main

import "os/exec"

// Use CommandContext's cancellation on platforms without Unix process groups.
func cancelBashProcess(*exec.Cmd) {}
