package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
)

func TestGoalAutomaticallyContinuesAndRecognizesFinalOutcome(t *testing.T) {
	for _, outcome := range []goalStatus{goalCompleted, goalBlocked} {
		t.Run(string(outcome), func(t *testing.T) {
			calls := 0
			objective := "Verify the workspace change"
			m := testConversation(t, func(ctx context.Context, req OllamaRequest) (ChatMessage, error) {
				calls++
				if deadline, ok := ctx.Deadline(); !ok || time.Until(deadline) > 3*time.Minute {
					t.Fatal("model request lacks the goal deadline")
				}
				instructions := req.Messages[1].Content
				if !strings.Contains(instructions, "Remaining time: ") || !strings.Contains(instructions, objective) {
					t.Fatalf("missing goal context: %q", instructions)
				}
				answer := "The changes are in place; verification is next."
				if calls == 2 {
					if outcome == goalCompleted {
						answer = "Verification passed.\nGOAL_COMPLETE"
					} else {
						answer = "GOAL_BLOCKED: verification requires a missing credential"
					}
				}
				return ChatMessage{Role: "assistant", Content: answer}, nil
			})
			updated, cmd := m.handleSlashCommand("/goal 3m " + objective)
			m = updated.(model)
			t.Cleanup(m.cancelGoal)
			if m.goal.remainingAt(time.Now()) < 2*time.Minute {
				t.Fatal("start did not accept the requested budget")
			}
			updated, cmd = m.Update(conversationResult(cmd))
			m = updated.(model)
			if cmd == nil || !m.goalActive() {
				t.Fatal("goal stopped after an intermediate update")
			}
			updated, cmd = m.Update(conversationResult(cmd))
			m = updated.(model)
			if cmd != nil || m.busy || m.goal.Status != outcome || calls != 2 {
				t.Fatalf("goal failed to stop at %s: goal=%#v calls=%d", outcome, m.goal, calls)
			}
			saved, err := loadSession(m.sessionPath)
			if err != nil || saved.Goal.Status != outcome || saved.Goal.Objective != objective {
				t.Fatalf("goal was not saved: %#v, %v", saved.Goal, err)
			}
		})
	}
}

func TestGoalStatusStopAndResumeWhileAwaitingApproval(t *testing.T) {
	m := testConversation(t, func(_ context.Context, _ OllamaRequest) (ChatMessage, error) {
		return ChatMessage{Role: "assistant", ToolCalls: []ToolCall{{
			ID: "call", Function: ToolFunction{Name: "bash", Arguments: json.RawMessage(`{"command":"touch approved"}`)},
		}}}, nil
	})
	updated, cmd := m.handleSlashCommand("/goal 3m Check local state")
	m = updated.(model)
	t.Cleanup(m.cancelGoal)
	updated, _ = m.Update(conversationResult(cmd))
	m = updated.(model)
	if m.pending == nil || !m.goalActive() {
		t.Fatal("goal bypassed the standard approval prompt")
	}
	for _, prompt := range []string{"/goal status", "/goal stop"} {
		if prompt == "/goal stop" {
			updated, _ = m.Update(tea.PasteMsg{Content: prompt})
			m = updated.(model)
		} else {
			for _, key := range prompt {
				updated, _ = m.Update(tea.KeyPressMsg{Code: key, Text: string(key)})
				m = updated.(model)
			}
		}
		updated, _ = m.Update(tea.KeyPressMsg{Code: tea.KeyEnter})
		m = updated.(model)
		if prompt == "/goal status" && (m.pending == nil || !strings.Contains(m.logs[len(m.logs)-1].Text, "goal active")) {
			t.Fatalf("status changed approval or did not report goal: %#v", m.logs)
		}
	}
	if m.pending != nil || m.goal.Status != goalStopped || m.goal.Remaining <= 0 {
		t.Fatalf("stop did not close approval and pause the budget: %#v", m.goal)
	}
	if _, err := os.Stat(filepath.Join(m.root, "approved")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unapproved command ran: %v", err)
	}
	saved, err := loadSession(m.sessionPath)
	if err != nil || saved.Goal.Status != goalStopped || saved.Messages[len(saved.Messages)-1].ToolCallID != "call" {
		t.Fatalf("stop did not save goal and closed tool batch: %#v, %v", saved, err)
	}
	m.goal = restoreGoal(saved.Goal, time.Now())
	updated, cmd = m.handleSlashCommand("/goal resume")
	m = updated.(model)
	t.Cleanup(m.cancelGoal)
	if cmd == nil || !m.goalActive() || m.goal.Objective != saved.Goal.Objective || m.goal.Remaining != saved.Goal.Remaining {
		t.Fatalf("resume did not use saved budget and objective: %#v", m.goal)
	}
}

func TestGoalDeadlineCancelsModelAndIgnoresLateResult(t *testing.T) {
	m := testConversation(t, func(ctx context.Context, _ OllamaRequest) (ChatMessage, error) {
		<-ctx.Done()
		return ChatMessage{}, ctx.Err()
	})
	updated, cmd := m.handleSlashCommand("/goal 100ms Wait for the model")
	m = updated.(model)
	t.Cleanup(m.cancelGoal)
	batch := cmd().(tea.BatchMsg)
	lateResult := conversationResult(batch[0])
	expired := batch[1]()
	updated, cmd = m.Update(expired)
	m = updated.(model)
	if cmd != nil || m.busy || m.goal.Status != goalExpired || m.goal.Remaining != 0 {
		t.Fatalf("deadline did not stop the goal: %#v", m.goal)
	}
	updated, cmd = m.Update(lateResult)
	if cmd != nil || updated.(model).goal.Status != goalExpired {
		t.Fatal("late request result changed the expired goal")
	}
}

func TestGoalDeadlineClosesPendingApproval(t *testing.T) {
	m := testConversation(t, nil)
	updated, cmd := m.handleSlashCommand("/goal 100ms Wait for approval")
	m = updated.(model)
	t.Cleanup(m.cancelGoal)
	call := ToolCall{ID: "call", Function: ToolFunction{Name: "bash", Arguments: json.RawMessage(`{"command":"true"}`)}}
	updated, _ = m.Update(assistantMsg{runID: m.runID, msg: ChatMessage{Role: "assistant", ToolCalls: []ToolCall{call}}})
	m = updated.(model)
	if m.pending == nil {
		t.Fatal("expected approval prompt")
	}
	deadline := cmd().(tea.BatchMsg)[1]()
	updated, _ = m.Update(deadline)
	m = updated.(model)
	if m.pending != nil || m.goal.Status != goalExpired || m.messages[len(m.messages)-1].ToolCallID != call.ID {
		t.Fatalf("deadline failed to close pending tool batch: %#v %#v", m.goal, m.pending)
	}
}
