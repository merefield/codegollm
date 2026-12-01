package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"
)

func chatGPTCatalogTestConfig(t *testing.T, transport roundTripFunc) Config {
	t.Helper()
	isolateAuthConfig(t)
	profile := AuthProfile{
		Provider:    providerOpenAIChatGPT,
		AuthType:    "oauth",
		AccessToken: "oauth-test-token",
		AccountID:   "test-workspace",
		ExpiresAt:   time.Now().Add(time.Hour),
	}
	if err := saveAuthProfiles(AuthProfiles{Profiles: map[string]AuthProfile{defaultChatGPTAuthProfile: profile}}); err != nil {
		t.Fatal(err)
	}
	oldClient := http.DefaultClient
	t.Cleanup(func() { http.DefaultClient = oldClient })
	http.DefaultClient = &http.Client{Transport: transport}
	return Config{
		Provider:            providerOpenAIChatGPT,
		Model:               "auto",
		ChatGPTCodexBaseURL: "https://chatgpt.test/backend-api/codex",
		OpenAIBaseURL:       "https://api.test/v1",
	}
}

func catalogTestResponse(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func TestChatGPTPickerDiscoversVisibleModels(t *testing.T) {
	cfg := chatGPTCatalogTestConfig(t, func(r *http.Request) (*http.Response, error) {
		if r.Method != http.MethodGet || r.URL.Host != "chatgpt.test" || r.URL.Path != "/backend-api/codex/models" {
			t.Fatalf("unexpected model request: %s %s", r.Method, r.URL)
		}
		if r.URL.Query().Get("client_version") != chatGPTCatalogClientVersion || r.URL.Query().Get("deployment") != "one" {
			t.Fatalf("unexpected query: %s", r.URL.RawQuery)
		}
		if r.Header.Get("Authorization") != "Bearer oauth-test-token" || r.Header.Get("ChatGPT-Account-Id") != "test-workspace" {
			t.Fatal("catalog request did not use ChatGPT workspace authentication")
		}
		return catalogTestResponse(http.StatusOK, `{"models":[
			{"slug":"gpt-6.2-sol","visibility":"list"},
			{"slug":"gpt-6.2-astra","visibility":"list"},
			{"slug":"gpt-6.2-astra","visibility":"list"},
			{"slug":"future-mini","visibility":"list"},
			{"slug":"hidden-model","visibility":"hide"},
			{"slug":""}
		]}`), nil
	})
	cfg.ChatGPTCodexBaseURL += "/?deployment=one"
	cfg.PreferredModels = []string{"missing-model", "gpt-6.2-astra"}
	models, recommended, total, err := listProviderModels(context.Background(), cfg, false)
	if err != nil {
		t.Fatal(err)
	}
	if recommended != "gpt-6.2-astra" || total != 3 || !slices.Equal(models, []string{"gpt-6.2-astra", "gpt-6.2-sol", "future-mini"}) {
		t.Fatalf("models = %v, recommended = %q, total = %d", models, recommended, total)
	}
	cfg.PreferredModels = []string{"missing-model"}
	cfg.Fast = true
	models, recommended, _, err = listProviderModels(context.Background(), cfg, false)
	if err != nil || recommended != "future-mini" || firstModel(models) != recommended {
		t.Fatalf("fast picker models = %v, recommended = %q, error = %v", models, recommended, err)
	}
}

func TestChatGPTResponsesUsesCatalog(t *testing.T) {
	const catalog = `{"models":[
		{"slug":"gpt-6.2-sol","visibility":"list","supported_reasoning_levels":[{"effort":"high"}]},
		{"slug":"gpt-6.2-astra","visibility":"list","supported_reasoning_levels":[{"effort":"high"},{"effort":"xhigh"}]},
		{"slug":"gpt-5.4-mini","visibility":"list","supported_reasoning_levels":[]},
		{"slug":"future-nano","visibility":"list","supported_reasoning_levels":[{"effort":"low"}]}
	]}`
	for _, tt := range []struct {
		name, model, preferred, level, wantModel, wantEffort string
		fast                                                 bool
	}{
		{name: "preferred", model: "auto", preferred: "gpt-6.2-astra", level: "xhigh", wantModel: "gpt-6.2-astra", wantEffort: "xhigh"},
		{name: "catalog order", model: "auto", level: "high", wantModel: "gpt-6.2-sol", wantEffort: "high"},
		{name: "fast fallback", model: "auto", fast: true, level: "low", wantModel: "future-nano", wantEffort: "low"},
		{name: "explicit model", model: "gpt-6.2-sol", level: "xhigh", wantModel: "gpt-6.2-sol", wantEffort: "high"},
		{name: "unsupported effort", model: "gpt-6.2-sol", level: "none", wantModel: "gpt-6.2-sol"},
		{name: "empty capabilities", model: "gpt-5.4-mini", level: "high", wantModel: "gpt-5.4-mini"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			cfg := chatGPTCatalogTestConfig(t, func(r *http.Request) (*http.Response, error) {
				requests = append(requests, r.Method+" "+r.URL.Path)
				if r.Method == http.MethodGet {
					return catalogTestResponse(http.StatusOK, catalog), nil
				}
				var input responsesRequest
				if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
					t.Fatal(err)
				}
				if input.Model != tt.wantModel {
					t.Fatalf("Responses model = %q, want %q", input.Model, tt.wantModel)
				}
				if tt.wantEffort == "" {
					if input.Reasoning != nil {
						t.Fatalf("unexpected Responses reasoning: %+v", input.Reasoning)
					}
				} else if input.Reasoning == nil || input.Reasoning.Effort != tt.wantEffort {
					t.Fatalf("Responses reasoning = %+v, want %q", input.Reasoning, tt.wantEffort)
				}
				return catalogTestResponse(http.StatusOK,
					`data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}}`+"\n\n"+
						`data: {"type":"response.completed","response":{}}`+"\n\n"), nil
			})
			cfg.Model = tt.model
			cfg.PreferredModels = []string{"retired-model"}
			if tt.preferred != "" {
				cfg.PreferredModels = append(cfg.PreferredModels, tt.preferred)
			}
			cfg.Fast = tt.fast
			cfg.ReasoningLevel = tt.level
			msg, err := callModel(context.Background(), cfg, nil, nil)
			if err != nil || msg.Content != "ok" {
				t.Fatalf("response = %#v, error = %v", msg, err)
			}
			want := []string{"GET /backend-api/codex/models", "POST /backend-api/codex/responses"}
			if !slices.Equal(requests, want) {
				t.Fatalf("requests = %v, want %v", requests, want)
			}
		})
	}
}

func TestChatGPTCatalogFailureSurfacesForPickerAndAuto(t *testing.T) {
	for _, test := range []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"unavailable", http.StatusServiceUnavailable, `{}`, "HTTP 503"},
		{"empty", http.StatusOK, `{"models":[]}`, "no selectable models"},
	} {
		t.Run(test.name, func(t *testing.T) {
			cfg := chatGPTCatalogTestConfig(t, func(r *http.Request) (*http.Response, error) {
				if r.Method != http.MethodGet {
					t.Fatalf("unexpected request after catalog failure: %s %s", r.Method, r.URL)
				}
				return catalogTestResponse(test.status, test.body), nil
			})
			models, _, _, err := listProviderModels(context.Background(), cfg, false)
			if len(models) > 0 || err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("picker models = %v, error = %v", models, err)
			}
			_, err = callModel(context.Background(), cfg, nil, nil)
			if err == nil || !strings.Contains(err.Error(), test.want) || !strings.Contains(err.Error(), "explicit model") {
				t.Fatalf("auto error = %v", err)
			}
		})
	}
}
