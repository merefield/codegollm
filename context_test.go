package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
)

func testConversation(t *testing.T, handler func(context.Context, OllamaRequest) (ChatMessage, error)) model {
	t.Helper()
	client := http.DefaultClient
	http.DefaultClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		var request OllamaRequest
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			return nil, err
		}
		msg, err := handler(req.Context(), request)
		if err != nil {
			return nil, err
		}
		body, err := json.Marshal(OllamaResponse{Message: msg, Done: true})
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(string(body)))}, err
	})}
	t.Cleanup(func() { http.DefaultClient = client })
	root := t.TempDir()
	input := textinput.New()
	input.Focus()
	return model{
		cfg:  Config{Provider: "ollama", OllamaURL: "http://ollama.test", SystemPrompt: "system"},
		root: root, sessionPath: filepath.Join(root, "session.json"), input: input,
		messages: []ChatMessage{{Role: "system", Content: "system"}},
	}
}

// A conversation command precedes the accompanying spinner and deadline commands.
func conversationResult(cmd tea.Cmd) tea.Msg {
	for {
		msg := cmd()
		if batch, ok := msg.(tea.BatchMsg); ok {
			cmd = batch[0]
			continue
		}
		return msg
	}
}

func TestCompactsNewHistoryDuringToolBatch(t *testing.T) {
	var summarized strings.Builder
	m := testConversation(t, func(_ context.Context, req OllamaRequest) (ChatMessage, error) {
		if len(req.Tools) != 0 {
			t.Fatal("expected summary request before remaining tool runs")
		}
		prior, transcript, _ := strings.Cut(req.Messages[1].Content, "New transcript:\n")
		if !strings.Contains(prior, "prior summary") {
			t.Fatalf("summary request lost prior summary: %s", prior)
		}
		summarized.WriteString(transcript)
		return ChatMessage{Role: "assistant", Content: "prior summary and fresh detail"}, nil
	})
	m.cfg.ContextBudgetTokens = 1500
	m.summary, m.summaryThrough = "prior summary", 3
	first := ToolCall{ID: "first", Function: ToolFunction{Name: "read", Arguments: json.RawMessage(`{"path":"a"}`)}}
	second := ToolCall{ID: "second", Function: ToolFunction{Name: "bash", Arguments: json.RawMessage(`{"command":"true"}`)}}
	m.messages = append(m.messages,
		ChatMessage{Role: "user", Content: "original objective"},
		ChatMessage{Role: "assistant", Content: "archived detail"},
		ChatMessage{Role: "assistant", Content: "fresh detail " + strings.Repeat("x", 5300)},
		ChatMessage{Role: "assistant", ToolCalls: []ToolCall{first, second}},
	)
	m, runID, _ := m.beginRun(nil)
	updated, cmd := m.Update(toolResultMsg{runID: runID, req: reqFromCall(first), result: "active first result"})
	m = updated.(model)
	if m.pending != nil || m.summaryThrough != 3 {
		t.Fatalf("advanced before summary succeeded: pending=%v through=%d", m.pending, m.summaryThrough)
	}
	updated, _ = m.Update(conversationResult(cmd))
	m = updated.(model)
	if summarized.String() != formatMessageForSummary(m.messages[3])+"\n" {
		t.Fatal("summary should receive precisely the newly eligible history")
	}
	if m.summaryThrough != 4 || m.pending == nil || m.pending.Call.ID != "second" {
		t.Fatalf("compaction did not resume the pending batch: through=%d pending=%v", m.summaryThrough, m.pending)
	}
	context := m.contextMessages()
	if context[2].Content != "original objective" || len(context[3].ToolCalls) != 2 || context[4].ToolCallID != "first" {
		t.Fatalf("lost objective or tool context: %#v", context)
	}
	saved, err := loadSession(m.sessionPath)
	if err != nil || saved.SummaryThrough != 4 || saved.Messages[3].Content != m.messages[3].Content {
		t.Fatalf("saved history: %+v, %v", saved, err)
	}
}

func TestCompactionFailureKeepsHistory(t *testing.T) {
	for _, forced := range []bool{false, true} {
		name := "budget"
		if forced {
			name = "provider overflow"
		}
		t.Run(name, func(t *testing.T) {
			detail := "unsummarized " + strings.Repeat("x", 3000)
			m := testConversation(t, func(_ context.Context, req OllamaRequest) (ChatMessage, error) {
				if len(req.Tools) == 0 {
					return ChatMessage{}, errors.New("summary service unavailable")
				}
				if forced {
					return ChatMessage{}, errors.New("maximum context length exceeded")
				}
				if req.Messages[2].Content != detail {
					t.Fatal("fallback dropped unsummarized history")
				}
				return ChatMessage{Role: "assistant", Content: "answer with retained history"}, nil
			})
			if !forced {
				m.cfg.ContextBudgetTokens = 800
			}
			m.messages = append(m.messages,
				ChatMessage{Role: "user", Content: "objective"},
				ChatMessage{Role: "assistant", Content: detail},
				ChatMessage{Role: "user", Content: "follow-up"},
			)
			updated, cmd := m.advanceConversation(false)
			m = updated.(model)
			if forced {
				updated, cmd = m.Update(conversationResult(cmd))
				m = updated.(model)
			}
			updated, cmd = m.Update(conversationResult(cmd))
			m = updated.(model)
			if m.summaryThrough != 0 || m.contextMessages()[2].Content != detail ||
				!strings.Contains(m.logs[len(m.logs)-1].Text, "history retained") {
				t.Fatalf("summary failure lost history or was silent: through=%d logs=%#v", m.summaryThrough, m.logs)
			}
			if forced {
				if cmd != nil || m.busy {
					t.Fatal("retried a known-overflow request without a summary")
				}
			} else if answer, ok := conversationResult(cmd).(assistantMsg); !ok || answer.msg.Content != "answer with retained history" {
				t.Fatalf("unexpected intact-context retry: %#v", answer)
			}
		})
	}
}

func TestSummarizeLargeResultKeepsEntireTranscript(t *testing.T) {
	var transcript strings.Builder
	requests := 0
	m := testConversation(t, func(_ context.Context, req OllamaRequest) (ChatMessage, error) {
		requests++
		_, chunk, _ := strings.Cut(req.Messages[1].Content, "New transcript:\n")
		transcript.WriteString(chunk)
		return ChatMessage{Role: "assistant", Content: "updated summary"}, nil
	})
	messages := []ChatMessage{{Role: "tool", ToolName: "read", ToolCallID: "id", Content: strings.Repeat("日本語", 800) + "end"}}
	summary, err := summarizeHistory(context.Background(), m.cfg, "prior", messages, 1200)
	if err != nil || summary != "updated summary" || requests < 2 || transcript.String() != formatMessageForSummary(messages[0])+"\n" {
		t.Fatalf("chunking lost text: requests=%d summary=%q len=%d err=%v", requests, summary, transcript.Len(), err)
	}
}

func TestProviderOverflowRetriesWithSuccessfulCompaction(t *testing.T) {
	modelRequests := 0
	m := testConversation(t, func(_ context.Context, req OllamaRequest) (ChatMessage, error) {
		if len(req.Tools) == 0 {
			return ChatMessage{Role: "assistant", Content: "compacted detail"}, nil
		}
		modelRequests++
		if modelRequests == 1 {
			return ChatMessage{}, errors.New("context_length_exceeded")
		}
		if len(req.Messages) != 4 || !strings.Contains(req.Messages[1].Content, "compacted detail") ||
			req.Messages[2].Content != "objective" || req.Messages[3].Content != "follow-up" {
			t.Fatalf("overflow retry did not preserve objective and summary: %#v", req.Messages)
		}
		return ChatMessage{Role: "assistant", Content: "ok"}, nil
	})
	m.messages = append(m.messages,
		ChatMessage{Role: "user", Content: "objective"},
		ChatMessage{Role: "assistant", Content: strings.Repeat("detail ", 500)},
		ChatMessage{Role: "user", Content: "follow-up"},
	)
	updated, cmd := m.advanceConversation(false)
	for i := 0; i < 3; i++ {
		if cmd == nil {
			t.Fatal("conversation stopped before retry succeeded")
		}
		updated, cmd = updated.Update(conversationResult(cmd))
	}
	m = updated.(model)
	if cmd != nil || m.summaryThrough != 3 || modelRequests != 2 || m.messages[len(m.messages)-1].Content != "ok" {
		t.Fatalf("overflow retry failed: through=%d requests=%d logs=%#v", m.summaryThrough, modelRequests, m.logs)
	}
}

func TestRestoreLegacyContextCursorAndIDLessTools(t *testing.T) {
	state := SessionState{
		Summary: "covers the objective and tool call", SummaryThrough: 2,
		Messages: []ChatMessage{
			{Role: "user", Content: "legacy objective"},
			{Role: "assistant", ToolCalls: []ToolCall{{Function: ToolFunction{Name: "read"}}, {Function: ToolFunction{Name: "bash"}}}},
			{Role: "tool", ToolName: "read", Content: "existing read result"},
		},
	}
	messages, through, repaired := restoreHistory(state, "system")
	m := model{cfg: Config{SystemPrompt: "system"}, messages: messages, summary: state.Summary, summaryThrough: through}
	input := m.contextMessages()
	if through != 3 || repaired != 1 || len(input) != 6 || input[2].Content != "legacy objective" ||
		input[3].ToolCalls[0].ID != input[4].ToolCallID || input[3].ToolCalls[1].ID != input[5].ToolCallID {
		t.Fatalf("invalid restored tool history (through=%d repaired=%d): %#v", through, repaired, input)
	}
}
