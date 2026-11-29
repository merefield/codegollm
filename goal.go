package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type goalStatus string

const (
	goalActive    goalStatus = "active"
	goalStopped   goalStatus = "stopped"
	goalCompleted goalStatus = "completed"
	goalBlocked   goalStatus = "blocked"
	goalExpired   goalStatus = "expired"
)

type goalState struct {
	Objective string        `json:"objective"`
	Status    goalStatus    `json:"status"`
	Deadline  time.Time     `json:"deadline"`
	Remaining time.Duration `json:"remaining"`
	Reason    string        `json:"reason,omitempty"`
}

type goalDeadlineMsg struct{}

func (goal goalState) remainingAt(now time.Time) time.Duration {
	if goal.Status == goalActive {
		return max(0, goal.Deadline.Sub(now))
	}
	return goal.Remaining
}

func restoreGoal(goal *goalState, now time.Time) *goalState {
	if goal == nil || goal.Status != goalActive {
		return goal
	}
	restored := *goal
	restored.Remaining = goal.remainingAt(now)
	restored.Deadline = time.Time{}
	if restored.Remaining > 0 {
		restored.Status, restored.Reason = goalStopped, "previous session ended"
	} else {
		restored.Status, restored.Reason = goalExpired, "time budget expired"
	}
	return &restored
}

func (m model) goalActive() bool {
	return m.goal != nil && m.goal.Status == goalActive
}

func (m model) goalInstructions() ChatMessage {
	return ChatMessage{Role: "system", Content: fmt.Sprintf(`Autonomous goal is active. Remaining time: %s. Original objective:
%s

Keep taking the next useful action until the objective is achieved or progress requires user intervention. Use the existing tools and approval process. When the full objective is achieved and verified where applicable, report the outcome and end your text response with GOAL_COMPLETE on its own line. If no useful action can proceed because of a genuine blocker, end with GOAL_BLOCKED: followed by the specific blocker on that line. The harness automatically continues after other replies. Reserve time for verification.`,
		m.goal.remainingAt(time.Now()).Round(time.Second), m.goal.Objective)}
}

func goalReply(text string) (string, goalStatus, string) {
	text = strings.TrimSpace(text)
	lastLine := strings.LastIndexByte(text, '\n') + 1
	switch line := strings.TrimSpace(text[lastLine:]); {
	case line == "GOAL_COMPLETE":
		return strings.TrimSpace(text[:lastLine]), goalCompleted, "objective achieved"
	case strings.HasPrefix(line, "GOAL_BLOCKED:"):
		if reason := strings.TrimSpace(strings.TrimPrefix(line, "GOAL_BLOCKED:")); reason != "" {
			return strings.TrimSpace(text[:lastLine]), goalBlocked, reason
		}
	}
	return text, "", ""
}

func (m model) handleGoalInput(msg tea.KeyMsg) (tea.Model, tea.Cmd, bool) {
	prompt := strings.TrimSpace(m.input.Value())
	awaitingApproval := m.pending != nil || m.steering != nil
	if awaitingApproval && (strings.HasPrefix(prompt, "/") || (prompt == "" && strings.HasPrefix(string(msg.Runes), "/"))) {
		switch msg.String() {
		case "esc", "ctrl+u":
			m.input.SetValue("")
			return m, nil, true
		case "enter":
			// Hand the command to the common submission path below.
		default:
			var cmd tea.Cmd
			m.input, cmd = m.input.Update(msg)
			return m, cmd, true
		}
	}
	if msg.String() != "enter" || !strings.HasPrefix(prompt, "/") {
		return m, nil, false
	}
	m.input.SetValue("")
	m = m.addPromptHistory(prompt)
	if strings.Fields(prompt)[0] != "/goal" {
		m.logs = append(m.logs, logLine{Kind: "system", Text: "use /goal status or /goal stop while a goal is active"})
		return m, nil, true
	}
	updated, cmd := m.handleSlashCommand(prompt)
	return updated, cmd, true
}

func (m model) handleGoalCommand(prompt string, fields []string) (tea.Model, tea.Cmd) {
	now := time.Now()
	if len(fields) == 2 {
		switch fields[1] {
		case "status":
			status := "no goal has been set"
			if m.goal != nil {
				status = fmt.Sprintf("goal %s | %s remaining | %s", m.goal.Status, m.goal.remainingAt(now).Round(time.Second), m.goal.Objective)
				if m.goal.Reason != "" {
					status += " | " + m.goal.Reason
				}
			}
			m.logs = append(m.logs, logLine{Kind: "system", Text: status})
			return m, nil
		case "stop":
			if m.goalActive() {
				return m.finishGoal(goalStopped, "stopped by user"), nil
			}
			m.logs = append(m.logs, logLine{Kind: "system", Text: "no active goal to stop"})
			return m, nil
		case "resume":
			if m.goal != nil && (m.goal.Status == goalStopped || m.goal.Status == goalBlocked) && m.goal.Remaining > 0 {
				return m.startGoal(m.goal.Objective, m.goal.Remaining)
			}
			m.logs = append(m.logs, logLine{Kind: "system", Text: "no stopped or blocked goal with time remaining to resume"})
			return m, nil
		}
	}
	if len(fields) >= 3 {
		if duration, err := time.ParseDuration(fields[1]); err == nil && duration > 0 {
			if m.goalActive() {
				m.logs = append(m.logs, logLine{Kind: "system", Text: "stop the active goal before starting another"})
				return m, nil
			}
			objective := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(strings.TrimPrefix(prompt, fields[0])), fields[1]))
			m.messages = append(m.messages, ChatMessage{Role: "user", Content: objective})
			m.logs = append(m.logs, logLine{Kind: "user", Text: objective})
			return m.startGoal(objective, duration)
		}
	}
	m.logs = append(m.logs, logLine{Kind: "system", Text: "usage: /goal 30m <objective>, /goal status, /goal stop, or /goal resume"})
	return m, nil
}

func (m model) startGoal(objective string, duration time.Duration) (tea.Model, tea.Cmd) {
	deadline := time.Now().Add(duration)
	m.goal = &goalState{Objective: objective, Status: goalActive, Deadline: deadline, Remaining: duration}
	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	m.goalContext, m.cancelGoal = ctx, cancel
	m.logs = append(m.logs, logLine{Kind: "system", Text: "goal active with " + duration.Round(time.Second).String() + " remaining"})
	m = m.saveSession()
	updated, cmd := m.advanceConversation(false)
	return updated, tea.Batch(cmd, func() tea.Msg {
		<-ctx.Done()
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return goalDeadlineMsg{}
		}
		return nil
	})
}

func (m model) finishGoal(status goalStatus, reason string) model {
	if m.cancelGoal != nil {
		m.cancelGoal()
		m.goalContext, m.cancelGoal = nil, nil
	}
	if m.busy || m.pending != nil || m.steering != nil {
		m = m.interruptRun("interrupted: " + reason)
	}
	goal := *m.goal
	goal.Remaining = goal.remainingAt(time.Now())
	if status == goalExpired || status == goalCompleted {
		goal.Remaining = 0
	}
	goal.Deadline = time.Time{}
	goal.Status, goal.Reason = status, reason
	m.goal = &goal
	m.logs = append(m.logs, logLine{Kind: "system", Text: "goal " + string(status) + " | " + reason})
	return m.saveSession()
}
