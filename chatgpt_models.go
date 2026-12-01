package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
)

// The catalog's compatibility version is separate from CodeGollm's release
// version. The public Codex catalog lists 0.166.0 as the minimum for GPT-6.2.
const chatGPTCatalogClientVersion = "0.166.0"

type chatGPTModel struct {
	Slug             string `json:"slug"`
	Visibility       string `json:"visibility"`
	SupportedEfforts []struct {
		Effort string `json:"effort"`
	} `json:"supported_reasoning_levels"`
}

func listChatGPTModels(ctx context.Context, cfg Config, auth resolvedAuth) ([]chatGPTModel, error) {
	endpoint, err := url.Parse(cfg.ChatGPTCodexBaseURL)
	if err != nil {
		return nil, fmt.Errorf("invalid ChatGPT backend URL: %w", err)
	}
	endpoint.Path = strings.TrimRight(endpoint.Path, "/") + "/models"
	query := endpoint.Query()
	query.Set("client_version", chatGPTCatalogClientVersion)
	endpoint.RawQuery = query.Encode()

	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint.String(), nil)
	if err != nil {
		return nil, err
	}
	if err := setOpenAIAuthHeaders(req, auth); err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", "codegollm/"+appVersion)
	client := *http.DefaultClient
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch ChatGPT model catalog: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ChatGPT model catalog returned HTTP %d", resp.StatusCode)
	}
	var catalog struct {
		Models []chatGPTModel `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&catalog); err != nil {
		return nil, fmt.Errorf("decode ChatGPT model catalog: %w", err)
	}
	seen := make(map[string]bool)
	var models []chatGPTModel
	for _, model := range catalog.Models {
		slug := strings.TrimSpace(model.Slug)
		if slug == "" || seen[slug] || (model.Visibility != "" && model.Visibility != "list") {
			continue
		}
		seen[slug] = true
		model.Slug = slug
		models = append(models, model)
	}
	if len(models) == 0 {
		return nil, errors.New("ChatGPT returned no selectable models")
	}
	return models, nil
}

func chatGPTModelNames(models []chatGPTModel) []string {
	names := make([]string, len(models))
	for i, model := range models {
		names[i] = model.Slug
	}
	return names
}

func recommendedChatGPTModel(cfg Config, models []string) string {
	if model := preferredModel(cfg, models); model != "" {
		return model
	}
	best := firstModel(models)
	if cfg.Fast {
		for _, model := range models {
			if isFastModel(model) && fastModelRank(model) < fastModelRank(best) {
				best = model
			}
		}
	}
	return best
}

func chatGPTReasoningEffort(cfg Config, modelName string, models []chatGPTModel) string {
	i := slices.IndexFunc(models, func(model chatGPTModel) bool { return model.Slug == modelName })
	if i == -1 || models[i].SupportedEfforts == nil {
		return reasoningEffortForRequest(cfg, modelName)
	}
	level := configuredReasoningEffort(cfg)
	fallback := ""
	for _, supported := range models[i].SupportedEfforts {
		if supported.Effort == level {
			return level
		}
		if level == "xhigh" && supported.Effort == "high" {
			fallback = "high"
		}
	}
	return fallback
}
