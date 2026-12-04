package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"go.yaml.in/yaml/v4"
)

var appVersion = "0.7.0"

const (
	configFile                  = "config.yaml"
	sessionFile                 = ".codegollm/session.json"
	authProfilesFile            = "auth-profiles.json"
	maxToolResultBytes          = 1024 * 1024
	providerOpenAI              = "openai"
	providerOpenAICompat        = "openai-compat"
	providerOpenAIChatGPT       = "openai-chatgpt"
	defaultAuthProfile          = "openai-api-key:default"
	defaultChatGPTAuthProfile   = "openai-chatgpt:default"
	defaultChatGPTIssuer        = "https://auth.openai.com"
	defaultChatGPTCodexBaseURL  = "https://chatgpt.com/backend-api/codex"
	defaultChatGPTOAuthClient   = "app_EMoamEEZ73f0CkXaXp7hrann"
	defaultChatGPTCallbackPort  = 1455
	fallbackChatGPTCallbackPort = 1457
)

type Config struct {
	Model                     string        `yaml:"model"`
	Provider                  string        `yaml:"provider"`
	AuthProfile               string        `yaml:"auth_profile"`
	PreferredModels           []string      `yaml:"preferred_models"`
	ReasoningLevel            string        `yaml:"reasoning_level"`
	IncludeReasoningInContext bool          `yaml:"include_reasoning_in_context"`
	Fast                      bool          `yaml:"fast"`
	OllamaURL                 string        `yaml:"ollama_url"`
	OpenAIBaseURL             string        `yaml:"openai_base_url"`
	OpenAIAPIKeyEnv           string        `yaml:"openai_api_key_env"`
	ChatGPTIssuer             string        `yaml:"chatgpt_issuer"`
	ChatGPTCodexBaseURL       string        `yaml:"chatgpt_codex_base_url"`
	ChatGPTOAuthClientID      string        `yaml:"chatgpt_oauth_client_id"`
	ChatGPTWorkspaceID        string        `yaml:"chatgpt_workspace_id"`
	ContextBudgetTokens       int           `yaml:"context_budget_tokens,omitempty"`
	BashTimeout               time.Duration `yaml:"bash_timeout,omitempty"`
	BashMaxTimeout            time.Duration `yaml:"bash_max_timeout,omitempty"`
	ApprovedTools             []string      `yaml:"approved_tools"`
	SystemPrompt              string        `yaml:"system_prompt"`
}

type AuthProfiles struct {
	Profiles map[string]AuthProfile `json:"profiles"`
}

type AuthProfile struct {
	Provider     string    `json:"provider"`
	AuthType     string    `json:"auth_type"`
	Env          string    `json:"env,omitempty"`
	APIKey       string    `json:"api_key,omitempty"`
	AccessToken  string    `json:"access_token,omitempty"`
	RefreshToken string    `json:"refresh_token,omitempty"`
	IDToken      string    `json:"id_token,omitempty"`
	AccountID    string    `json:"account_id,omitempty"`
	ExpiresAt    time.Time `json:"expires_at,omitempty"`
	CreatedAt    time.Time `json:"created_at,omitempty"`
	UpdatedAt    time.Time `json:"updated_at,omitempty"`
}

type resolvedAuth struct {
	ProfileID   string
	Provider    string
	APIKey      string
	BearerToken string
	AccountID   string
}

type cliOverrides struct {
	showVersion  bool
	reasoning    string
	reasoningSet bool
	fast         bool
	fastSet      bool
}

type OllamaTagsResponse struct {
	Models []struct {
		Name string `json:"name"`
	} `json:"models"`
}

type ChatMessage struct {
	Role             string          `json:"role"`
	Content          string          `json:"content"`
	ToolCalls        []ToolCall      `json:"tool_calls,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
	ToolName         string          `json:"tool_name,omitempty"`
	Thinking         json.RawMessage `json:"thinking,omitempty"`
	Reasoning        json.RawMessage `json:"reasoning,omitempty"`
	ReasoningSummary json.RawMessage `json:"reasoning_summary,omitempty"`
}

type ToolCall struct {
	ID       string          `json:"id,omitempty"`
	Type     string          `json:"type,omitempty"`
	Function ToolFunction    `json:"function"`
	RawArgs  json.RawMessage `json:"-"`
}

type ToolFunction struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type ToolSchema struct {
	Type     string           `json:"type"`
	Function ToolFunctionSpec `json:"function"`
}

type ToolFunctionSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type OllamaRequest struct {
	Model    string        `json:"model"`
	Stream   bool          `json:"stream"`
	Think    bool          `json:"think,omitempty"`
	Messages []ChatMessage `json:"messages"`
	Tools    []ToolSchema  `json:"tools"`
}

type OllamaResponse struct {
	Message ChatMessage `json:"message"`
	Done    bool        `json:"done"`
	Error   string      `json:"error,omitempty"`
}

type OpenAIChatRequest struct {
	Model           string              `json:"model"`
	Messages        []OpenAIChatMessage `json:"messages"`
	Tools           []ToolSchema        `json:"tools,omitempty"`
	ReasoningEffort string              `json:"reasoning_effort,omitempty"`
}

type OpenAIChatMessage struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

type OpenAIChatResponse struct {
	Choices []struct {
		Message ChatMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
}

type responsesRequest struct {
	Model             string               `json:"model"`
	Instructions      string               `json:"instructions,omitempty"`
	Input             []responsesInputItem `json:"input"`
	Tools             []responsesTool      `json:"tools,omitempty"`
	ToolChoice        string               `json:"tool_choice,omitempty"`
	Reasoning         *responsesReasoning  `json:"reasoning,omitempty"`
	ParallelToolCalls bool                 `json:"parallel_tool_calls"`
	Store             bool                 `json:"store"`
	Stream            bool                 `json:"stream"`
}

type responsesReasoning struct {
	Effort string `json:"effort,omitempty"`
}

type responsesInputItem struct {
	Type      string                 `json:"type"`
	Role      string                 `json:"role,omitempty"`
	Content   []responsesContentPart `json:"content,omitempty"`
	CallID    string                 `json:"call_id,omitempty"`
	Name      string                 `json:"name,omitempty"`
	Arguments string                 `json:"arguments,omitempty"`
	Output    *string                `json:"output,omitempty"`
}

type responsesContentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type responsesTool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
	Strict      bool           `json:"strict"`
}

type responsesResponse struct {
	Output []responsesOutputItem `json:"output"`
	Error  *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
}

type responsesOutputItem struct {
	Type      string                 `json:"type"`
	Role      string                 `json:"role,omitempty"`
	Content   []responsesContentPart `json:"content,omitempty"`
	Summary   []responsesContentPart `json:"summary,omitempty"`
	CallID    string                 `json:"call_id,omitempty"`
	Name      string                 `json:"name,omitempty"`
	Arguments string                 `json:"arguments,omitempty"`
}

type responsesStreamEvent struct {
	Type     string               `json:"type"`
	Item     *responsesOutputItem `json:"item,omitempty"`
	Response *responsesResponse   `json:"response,omitempty"`
	Error    *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
	Delta string `json:"delta,omitempty"`
}

type OpenAIModelsResponse struct {
	Data []struct {
		ID string `json:"id"`
	} `json:"data"`
	Error json.RawMessage `json:"error,omitempty"`
}

type toolRequest struct {
	Call            ToolCall
	Name            string
	Args            map[string]string
	Preview         string
	Diff            string
	Timeout         time.Duration
	ExtendedTimeout bool
}

type logLine struct {
	Kind string
	Text string
}

type SessionState struct {
	Messages       []ChatMessage `json:"messages"`
	Summary        string        `json:"summary"`
	SummaryThrough int           `json:"summary_through"`
	Goal           *goalState    `json:"goal,omitempty"`
	UpdatedAt      time.Time     `json:"updated_at"`
}

type model struct {
	cfg              Config
	configPath       string
	sessionPath      string
	root             string
	input            textinput.Model
	promptHistory    []string
	promptHistoryPos int
	promptDraft      string
	messages         []ChatMessage
	summary          string
	summaryThrough   int
	goal             *goalState
	goalContext      context.Context
	cancelGoal       context.CancelFunc
	logs             []logLine
	replyMarkdown    *markdownCache
	busy             bool
	workingFrame     int
	pending          *toolRequest
	steering         *toolRequest
	modelChoices     []string
	modelCursor      int
	modelScroll      int
	modelRecommended string
	modelTotal       int
	modelAll         bool
	width            int
	height           int
	runID            int
	cancel           context.CancelFunc
	activeTool       *toolRequest
	toolDone         <-chan struct{}
	err              error
}

type assistantMsg struct {
	runID int
	msg   ChatMessage
}
type toolResultMsg struct {
	runID  int
	req    toolRequest
	result string
}
type summaryMsg struct {
	runID        int
	summary      string
	through      int
	contextRetry bool
	err          error
}
type modelsMsg struct {
	runID       int
	models      []string
	recommended string
	total       int
	all         bool
}
type authMsg struct {
	runID int
	text  string
	err   error
}
type errMsg struct {
	runID        int
	err          error
	contextRetry bool
}
type workingTickMsg struct {
	runID int
}

var (
	titleStyle     = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("212"))
	userStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("86"))
	assistantStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("229"))
	toolStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("111"))
	errStyle       = lipgloss.NewStyle().Foreground(lipgloss.Color("203"))
	addStyle       = lipgloss.NewStyle().Foreground(lipgloss.Color("42"))
	delStyle       = lipgloss.NewStyle().Foreground(lipgloss.Color("203"))
	metaStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("244"))
	boxStyle       = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(0, 1)
)

func main() {
	overrides, err := parseCLIOverrides(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "args: %v\n", err)
		os.Exit(2)
	}
	if overrides.showVersion {
		fmt.Println("codegollm " + appVersion)
		return
	}
	cfg, configPath, err := loadConfig()
	if err != nil {
		fmt.Fprintf(os.Stderr, "config: %v\n", err)
		os.Exit(1)
	}
	cfg = applyCLIOverrides(cfg, overrides)
	root, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "cwd: %v\n", err)
		os.Exit(1)
	}
	root, _ = filepath.Abs(root)

	envLogs := loadEnvFiles(root, configPath)

	ti := textinput.New()
	ti.Placeholder = "Ask codegollm to change code..."
	ti.Focus()
	ti.CharLimit = 4096
	ti.SetWidth(80)

	sessionPath := filepath.Join(root, sessionFile)
	messages := []ChatMessage{{
		Role:    "system",
		Content: cfg.SystemPrompt,
	}}
	var summary string
	var summaryThrough int
	var goal *goalState
	logs := []logLine{{Kind: "system", Text: fmt.Sprintf("workspace: %s | provider: %s | model: %s | reasoning: %s | fast: %v", root, cfg.Provider, cfg.Model, cfg.ReasoningLevel, cfg.Fast)}}
	logs = append(logs, envLogs...)
	if session, err := loadSession(sessionPath); err == nil {
		var repaired int
		messages, summaryThrough, repaired = restoreHistory(session, cfg.SystemPrompt)
		if repaired > 0 {
			logs = append(logs, logLine{Kind: "system", Text: fmt.Sprintf("repaired %d unanswered tool call(s) in saved session", repaired)})
		}
		summary = session.Summary
		goal = restoreGoal(session.Goal, time.Now())
		logs = append(logs, logLine{Kind: "system", Text: "resumed session from " + sessionPath})
	} else if !errors.Is(err, os.ErrNotExist) {
		logs = append(logs, logLine{Kind: "error", Text: "could not load session: " + err.Error()})
	}

	m := model{
		cfg:              cfg,
		configPath:       configPath,
		sessionPath:      sessionPath,
		root:             root,
		input:            ti,
		promptHistoryPos: -1,
		messages:         messages,
		summary:          summary,
		summaryThrough:   summaryThrough,
		goal:             goal,
		logs:             logs,
		replyMarkdown:    &markdownCache{},
	}
	m = m.saveSession()

	finalModel, err := tea.NewProgram(m).Run()
	if final, ok := finalModel.(model); ok {
		final = final.endSession()
		if final.toolDone != nil {
			// Give a cancelled tool time to terminate before the TUI process exits.
			select {
			case <-final.toolDone:
			case <-time.After(time.Second):
			}
		}
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "tui: %v\n", err)
		os.Exit(1)
	}
}

func loadConfig() (Config, string, error) {
	cfg := Config{
		Model:                     "gpt-4.1-mini",
		Provider:                  providerOpenAI,
		AuthProfile:               defaultAuthProfile,
		PreferredModels:           defaultPreferredModels(),
		ReasoningLevel:            "medium",
		IncludeReasoningInContext: false,
		Fast:                      false,
		OllamaURL:                 "http://localhost:11434",
		OpenAIBaseURL:             "https://api.openai.com/v1",
		OpenAIAPIKeyEnv:           "OPENAI_API_KEY",
		ChatGPTIssuer:             defaultChatGPTIssuer,
		ChatGPTCodexBaseURL:       defaultChatGPTCodexBaseURL,
		ChatGPTOAuthClientID:      defaultChatGPTOAuthClient,
		ContextBudgetTokens:       defaultContextBudget,
		BashTimeout:               defaultBashTimeout,
		BashMaxTimeout:            defaultBashMaxTimeout,
		SystemPrompt:              "You are codegollm, a minimal local coding agent with read, write, edit, and bash tools. Use read with a pattern for workspace text searches, or with list_files for file discovery. Use Markdown lists, inline code, and fenced code blocks when they make a reply easier to read.",
	}
	path := findConfigPath()
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return cfg, path, nil
	}
	if err != nil {
		return cfg, path, err
	}
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return cfg, path, err
	}
	providerSet := yamlHasKey(data, "provider")
	if cfg.Model == "" {
		cfg.Model = "gpt-4.1-mini"
	}
	if cfg.Provider == "" {
		cfg.Provider = providerOpenAI
	}
	if cfg.AuthProfile == "" {
		cfg.AuthProfile = defaultAuthProfile
	}
	if len(cfg.PreferredModels) == 0 {
		cfg.PreferredModels = defaultPreferredModels()
	}
	if cfg.ReasoningLevel == "" {
		cfg.ReasoningLevel = "medium"
	}
	if err := validateReasoningLevel(cfg.ReasoningLevel); err != nil {
		return cfg, path, err
	}
	if !providerSet && looksLikeOllamaModel(cfg.Model) {
		cfg.Provider = "ollama"
	}
	if cfg.OllamaURL == "" {
		cfg.OllamaURL = "http://localhost:11434"
	}
	if cfg.OpenAIBaseURL == "" {
		cfg.OpenAIBaseURL = "https://api.openai.com/v1"
	}
	if cfg.OpenAIAPIKeyEnv == "" {
		cfg.OpenAIAPIKeyEnv = "OPENAI_API_KEY"
	}
	if cfg.ChatGPTIssuer == "" {
		cfg.ChatGPTIssuer = defaultChatGPTIssuer
	}
	if cfg.ChatGPTCodexBaseURL == "" {
		cfg.ChatGPTCodexBaseURL = defaultChatGPTCodexBaseURL
	}
	if cfg.ChatGPTOAuthClientID == "" {
		cfg.ChatGPTOAuthClientID = defaultChatGPTOAuthClient
	}
	if cfg.ContextBudgetTokens <= 0 {
		return cfg, path, errors.New("context_budget_tokens must be positive")
	}
	if cfg.BashTimeout <= 0 || cfg.BashMaxTimeout < cfg.BashTimeout {
		return cfg, path, errors.New("bash_timeout must be positive and no greater than bash_max_timeout")
	}
	return cfg, path, nil
}

func parseCLIOverrides(args []string) (cliOverrides, error) {
	var out cliOverrides
	fs := flag.NewFlagSet("codegollm", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.BoolVar(&out.showVersion, "version", false, "print the CodeGollm version")
	fs.Func("reasoning", "reasoning level: none, minimal, low, medium, high, xhigh", func(value string) error {
		value = strings.ToLower(strings.TrimSpace(value))
		if err := validateReasoningLevel(value); err != nil {
			return err
		}
		out.reasoning = value
		out.reasoningSet = true
		return nil
	})
	fast := fs.Bool("fast", false, "prefer lower-latency models when model is auto")
	noFast := fs.Bool("no-fast", false, "disable fast model preference")
	if err := fs.Parse(args); err != nil {
		return out, err
	}
	if *fast && *noFast {
		return out, errors.New("use only one of --fast or --no-fast")
	}
	if *fast || *noFast {
		out.fast = *fast
		out.fastSet = true
	}
	if fs.NArg() > 0 {
		return out, fmt.Errorf("unexpected argument: %s", fs.Arg(0))
	}
	return out, nil
}

func applyCLIOverrides(cfg Config, overrides cliOverrides) Config {
	if overrides.reasoningSet {
		cfg.ReasoningLevel = overrides.reasoning
	}
	if overrides.fastSet {
		cfg.Fast = overrides.fast
	}
	return cfg
}

func validateReasoningLevel(level string) error {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "none", "minimal", "low", "medium", "high", "xhigh":
		return nil
	default:
		return fmt.Errorf("invalid reasoning level %q; use none, minimal, low, medium, high, or xhigh", level)
	}
}

func defaultPreferredModels() []string {
	return []string{
		"gpt-5.5",
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-5.2-codex",
		"gpt-5.1-codex",
		"gpt-5-codex",
		"gpt-5",
		"gpt-4.1",
		"gpt-4.1-mini",
	}
}

func yamlHasKey(data []byte, key string) bool {
	var raw map[string]any
	if err := yaml.Unmarshal(data, &raw); err != nil {
		return false
	}
	_, ok := raw[key]
	return ok
}

func looksLikeOllamaModel(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if strings.Contains(model, "/") || strings.Contains(model, ":") {
		return true
	}
	prefixes := []string{"gemma", "llama", "mistral", "qwen", "deepseek", "phi", "codellama"}
	for _, prefix := range prefixes {
		if strings.HasPrefix(model, prefix) {
			return true
		}
	}
	return false
}

func findConfigPath() string {
	cwdConfig := filepath.Join(".", configFile)
	if _, err := os.Stat(cwdConfig); err == nil {
		return cwdConfig
	}
	exe, err := os.Executable()
	if err == nil {
		exeConfig := filepath.Join(filepath.Dir(exe), configFile)
		if _, err := os.Stat(exeConfig); err == nil {
			return exeConfig
		}
	}
	return cwdConfig
}

func saveConfig(path string, cfg Config) error {
	data, err := yaml.Marshal(cfg)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func authProfilesPath() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "codegollm", authProfilesFile), nil
}

func loadAuthProfiles() (AuthProfiles, error) {
	path, err := authProfilesPath()
	if err != nil {
		return AuthProfiles{}, err
	}
	var store AuthProfiles
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		store.Profiles = defaultAuthProfiles()
		return store, nil
	}
	if err != nil {
		return store, err
	}
	if err := json.Unmarshal(data, &store); err != nil {
		return store, err
	}
	if store.Profiles == nil {
		store.Profiles = map[string]AuthProfile{}
	}
	for id, profile := range defaultAuthProfiles() {
		if _, ok := store.Profiles[id]; !ok {
			store.Profiles[id] = profile
		}
	}
	return store, nil
}

func saveAuthProfiles(store AuthProfiles) error {
	path, err := authProfilesPath()
	if err != nil {
		return err
	}
	if store.Profiles == nil {
		store.Profiles = map[string]AuthProfile{}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(store, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		return err
	}
	return os.Chmod(path, 0600)
}

func defaultAuthProfiles() map[string]AuthProfile {
	now := time.Now().UTC()
	return map[string]AuthProfile{
		defaultAuthProfile: {
			Provider:  providerOpenAI,
			AuthType:  "api_key_env",
			Env:       "OPENAI_API_KEY",
			CreatedAt: now,
			UpdatedAt: now,
		},
	}
}

func authProfileIDs(store AuthProfiles) []string {
	ids := make([]string, 0, len(store.Profiles))
	for id := range store.Profiles {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func registerEnvAPIKeyProfile(id, envName string) error {
	id = strings.TrimSpace(id)
	if id == "" {
		id = defaultAuthProfile
	}
	envName = strings.TrimSpace(envName)
	if envName == "" {
		envName = "OPENAI_API_KEY"
	}
	store, err := loadAuthProfiles()
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	profile := store.Profiles[id]
	if profile.CreatedAt.IsZero() {
		profile.CreatedAt = now
	}
	profile.Provider = providerOpenAI
	profile.AuthType = "api_key_env"
	profile.Env = envName
	profile.UpdatedAt = now
	store.Profiles[id] = profile
	return saveAuthProfiles(store)
}

func deleteAuthProfile(id string) error {
	store, err := loadAuthProfiles()
	if err != nil {
		return err
	}
	delete(store.Profiles, strings.TrimSpace(id))
	return saveAuthProfiles(store)
}

func resolveAuth(ctx context.Context, cfg Config) (resolvedAuth, error) {
	provider := strings.ToLower(strings.TrimSpace(cfg.Provider))
	if provider == "" {
		provider = providerOpenAI
	}
	if provider == "ollama" {
		return resolvedAuth{Provider: "ollama"}, nil
	}
	store, err := loadAuthProfiles()
	if err != nil {
		return resolvedAuth{}, err
	}
	profileID := strings.TrimSpace(cfg.AuthProfile)
	if profileID == "" {
		if provider == providerOpenAIChatGPT {
			profileID = defaultChatGPTAuthProfile
		} else {
			profileID = defaultAuthProfile
		}
	}
	profile, ok := store.Profiles[profileID]
	if !ok {
		return resolvedAuth{}, fmt.Errorf("auth profile %q not found; run /login openai-api-key or /login openai-chatgpt", profileID)
	}
	switch profile.AuthType {
	case "api_key_env":
		envName := profile.Env
		if envName == "" {
			envName = cfg.OpenAIAPIKeyEnv
		}
		apiKey := strings.TrimSpace(os.Getenv(envName))
		if apiKey == "" {
			return resolvedAuth{}, fmt.Errorf("missing OpenAI API key: set %s in your shell environment", envName)
		}
		return resolvedAuth{ProfileID: profileID, Provider: providerOpenAI, APIKey: apiKey}, nil
	case "api_key":
		if strings.TrimSpace(profile.APIKey) == "" {
			return resolvedAuth{}, fmt.Errorf("auth profile %q has no API key", profileID)
		}
		return resolvedAuth{ProfileID: profileID, Provider: providerOpenAI, APIKey: strings.TrimSpace(profile.APIKey)}, nil
	case "oauth":
		updated, changed, err := refreshOAuthProfileIfNeeded(ctx, cfg, profile)
		if err != nil {
			return resolvedAuth{}, err
		}
		if changed {
			store.Profiles[profileID] = updated
			if err := saveAuthProfiles(store); err != nil {
				return resolvedAuth{}, err
			}
			profile = updated
		}
		if strings.TrimSpace(profile.APIKey) != "" {
			return resolvedAuth{ProfileID: profileID, Provider: providerOpenAI, APIKey: strings.TrimSpace(profile.APIKey), AccountID: profile.AccountID}, nil
		}
		if strings.TrimSpace(profile.AccessToken) == "" {
			return resolvedAuth{}, fmt.Errorf("auth profile %q has no access token", profileID)
		}
		return resolvedAuth{
			ProfileID:   profileID,
			Provider:    providerOpenAIChatGPT,
			BearerToken: strings.TrimSpace(profile.AccessToken),
			AccountID:   profile.AccountID,
		}, nil
	default:
		return resolvedAuth{}, fmt.Errorf("auth profile %q has unsupported auth_type %q", profileID, profile.AuthType)
	}
}

func authStatus(cfg Config) string {
	store, err := loadAuthProfiles()
	if err != nil {
		return "auth store error: " + err.Error()
	}
	path, _ := authProfilesPath()
	var b strings.Builder
	b.WriteString("auth profiles: ")
	ids := authProfileIDs(store)
	if len(ids) == 0 {
		b.WriteString("none")
	} else {
		b.WriteString(strings.Join(ids, ", "))
	}
	b.WriteString(" | active: ")
	if cfg.AuthProfile == "" {
		b.WriteString(defaultAuthProfile)
	} else {
		b.WriteString(cfg.AuthProfile)
	}
	b.WriteString(" | store: ")
	b.WriteString(path)
	return b.String()
}

func jwtStringClaim(jwt, name string) string {
	claims, err := decodeJWTPayload(jwt)
	if err != nil {
		return ""
	}
	if value, ok := claims[name].(string); ok {
		return value
	}
	if auth, ok := claims["https://api.openai.com/auth"].(map[string]any); ok {
		if value, ok := auth[name].(string); ok {
			return value
		}
	}
	return ""
}

func chatGPTOrganizations(idToken string) []chatGPTOrganization {
	claims, err := decodeJWTPayload(idToken)
	if err != nil {
		return nil
	}
	auth, ok := claims["https://api.openai.com/auth"].(map[string]any)
	if !ok {
		return nil
	}
	rawOrgs, ok := auth["organizations"].([]any)
	if !ok {
		return nil
	}
	var orgs []chatGPTOrganization
	for _, raw := range rawOrgs {
		obj, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		org := chatGPTOrganization{}
		if id, ok := obj["id"].(string); ok {
			org.ID = id
		}
		if title, ok := obj["title"].(string); ok {
			org.Title = title
		} else if name, ok := obj["name"].(string); ok {
			org.Title = name
		}
		if isDefault, ok := obj["is_default"].(bool); ok {
			org.IsDefault = isDefault
		}
		if org.ID != "" {
			orgs = append(orgs, org)
		}
	}
	return orgs
}

func chatGPTWorkspaceHint(profileID, idToken string) string {
	orgs := chatGPTOrganizations(idToken)
	if len(orgs) == 0 {
		return ""
	}
	var parts []string
	for _, org := range orgs {
		label := org.ID
		if org.Title != "" {
			label += " (" + org.Title + ")"
		}
		if org.IsDefault {
			label += " default"
		}
		parts = append(parts, "/login openai-chatgpt "+profileID+" "+org.ID+" for "+label)
	}
	return " Choose a workspace and rerun " + strings.Join(parts, " or ") + "."
}

func jwtExpiration(jwt string) time.Time {
	claims, err := decodeJWTPayload(jwt)
	if err != nil {
		return time.Time{}
	}
	switch exp := claims["exp"].(type) {
	case float64:
		return time.Unix(int64(exp), 0).UTC()
	case int64:
		return time.Unix(exp, 0).UTC()
	default:
		return time.Time{}
	}
}

func decodeJWTPayload(jwt string) (map[string]any, error) {
	parts := strings.Split(jwt, ".")
	if len(parts) < 2 || parts[1] == "" {
		return nil, errors.New("invalid JWT")
	}
	data, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return nil, err
	}
	var claims map[string]any
	if err := json.Unmarshal(data, &claims); err != nil {
		return nil, err
	}
	return claims, nil
}

type oauthTokenResponse struct {
	IDToken      string `json:"id_token"`
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int    `json:"expires_in"`
}

type oauthLogin struct {
	ProfileID   string
	Listener    net.Listener
	RedirectURI string
	PKCE        pkceCodes
	State       string
	AuthURL     string
}

type chatGPTOrganization struct {
	ID        string
	Title     string
	IsDefault bool
}

func refreshOAuthProfileIfNeeded(ctx context.Context, cfg Config, profile AuthProfile) (AuthProfile, bool, error) {
	if profile.RefreshToken == "" {
		return profile, false, nil
	}
	if !profile.ExpiresAt.IsZero() && time.Until(profile.ExpiresAt) > time.Minute {
		return profile, false, nil
	}
	tokens, err := refreshOAuthTokens(ctx, cfg, profile.RefreshToken)
	if err != nil {
		return profile, false, err
	}
	updated := profileFromOAuthTokens(profile, tokens)
	if apiKey, err := obtainChatGPTAPIKey(ctx, cfg, updated.IDToken); err == nil && apiKey != "" {
		updated.APIKey = apiKey
	}
	return updated, true, nil
}

func profileFromOAuthTokens(profile AuthProfile, tokens oauthTokenResponse) AuthProfile {
	now := time.Now().UTC()
	if profile.CreatedAt.IsZero() {
		profile.CreatedAt = now
	}
	profile.Provider = providerOpenAIChatGPT
	profile.AuthType = "oauth"
	if tokens.IDToken != "" {
		profile.IDToken = tokens.IDToken
	}
	if tokens.AccessToken != "" {
		profile.AccessToken = tokens.AccessToken
	}
	if tokens.RefreshToken != "" {
		profile.RefreshToken = tokens.RefreshToken
	}
	if tokens.ExpiresIn > 0 {
		profile.ExpiresAt = now.Add(time.Duration(tokens.ExpiresIn) * time.Second)
	} else if exp := jwtExpiration(profile.AccessToken); !exp.IsZero() {
		profile.ExpiresAt = exp
	}
	if accountID := jwtStringClaim(profile.IDToken, "chatgpt_account_id"); accountID != "" {
		profile.AccountID = accountID
	} else if accountID := jwtStringClaim(profile.AccessToken, "chatgpt_account_id"); accountID != "" {
		profile.AccountID = accountID
	}
	profile.UpdatedAt = now
	return profile
}

func refreshOAuthTokens(ctx context.Context, cfg Config, refreshToken string) (oauthTokenResponse, error) {
	values := map[string]string{
		"grant_type":    "refresh_token",
		"client_id":     cfg.ChatGPTOAuthClientID,
		"refresh_token": refreshToken,
	}
	return postOAuthForm(ctx, cfg, values)
}

func exchangeCodeForOAuthTokens(ctx context.Context, cfg Config, redirectURI, codeVerifier, code string) (oauthTokenResponse, error) {
	values := map[string]string{
		"grant_type":    "authorization_code",
		"code":          code,
		"redirect_uri":  redirectURI,
		"client_id":     cfg.ChatGPTOAuthClientID,
		"code_verifier": codeVerifier,
	}
	return postOAuthForm(ctx, cfg, values)
}

func postOAuthForm(ctx context.Context, cfg Config, values map[string]string) (oauthTokenResponse, error) {
	var body strings.Builder
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	for i, key := range keys {
		if i > 0 {
			body.WriteString("&")
		}
		body.WriteString(urlQueryEscape(key))
		body.WriteString("=")
		body.WriteString(urlQueryEscape(values[key]))
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	url := strings.TrimRight(cfg.ChatGPTIssuer, "/") + "/oauth/token"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(body.String()))
	if err != nil {
		return oauthTokenResponse{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return oauthTokenResponse{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return oauthTokenResponse{}, err
	}
	if resp.StatusCode >= 300 {
		return oauthTokenResponse{}, fmt.Errorf("oauth token status %d: %s", resp.StatusCode, string(data))
	}
	var out oauthTokenResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return out, err
	}
	return out, nil
}

func obtainChatGPTAPIKey(ctx context.Context, cfg Config, idToken string) (string, error) {
	if strings.TrimSpace(idToken) == "" {
		return "", errors.New("missing id token")
	}
	values := map[string]string{
		"grant_type":         "urn:ietf:params:oauth:grant-type:token-exchange",
		"client_id":          cfg.ChatGPTOAuthClientID,
		"requested_token":    "openai-api-key",
		"subject_token":      idToken,
		"subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
	}
	tokens, err := postOAuthForm(ctx, cfg, values)
	if err != nil {
		return "", err
	}
	return tokens.AccessToken, nil
}

func urlQueryEscape(s string) string {
	return url.QueryEscape(s)
}

type pkceCodes struct {
	Verifier  string
	Challenge string
}

func generatePKCE() (pkceCodes, error) {
	verifier, err := randomURLToken(32)
	if err != nil {
		return pkceCodes{}, err
	}
	sum := sha256.Sum256([]byte(verifier))
	return pkceCodes{
		Verifier:  verifier,
		Challenge: base64.RawURLEncoding.EncodeToString(sum[:]),
	}, nil
}

func randomURLToken(size int) (string, error) {
	buf := make([]byte, size)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(buf), nil
}

func chatGPTAuthorizeURL(cfg Config, redirectURI, state string, pkce pkceCodes) string {
	values := url.Values{}
	values.Set("response_type", "code")
	values.Set("client_id", cfg.ChatGPTOAuthClientID)
	values.Set("redirect_uri", redirectURI)
	values.Set("scope", "openid profile email offline_access api.connectors.read api.connectors.invoke")
	values.Set("code_challenge", pkce.Challenge)
	values.Set("code_challenge_method", "S256")
	values.Set("id_token_add_organizations", "true")
	values.Set("codex_cli_simplified_flow", "true")
	values.Set("state", state)
	values.Set("originator", "codegollm")
	if workspaceID := strings.TrimSpace(cfg.ChatGPTWorkspaceID); workspaceID != "" {
		values.Set("allowed_workspace_id", workspaceID)
	}
	return strings.TrimRight(cfg.ChatGPTIssuer, "/") + "/oauth/authorize?" + values.Encode()
}

func newChatGPTLogin(cfg Config, profileID, workspaceID string) (oauthLogin, error) {
	if strings.TrimSpace(profileID) == "" {
		profileID = defaultChatGPTAuthProfile
	}
	if strings.TrimSpace(workspaceID) != "" {
		cfg.ChatGPTWorkspaceID = strings.TrimSpace(workspaceID)
	}
	listener, redirectURI, err := listenOAuthCallback()
	if err != nil {
		return oauthLogin{}, err
	}

	pkce, err := generatePKCE()
	if err != nil {
		_ = listener.Close()
		return oauthLogin{}, err
	}
	state, err := randomURLToken(32)
	if err != nil {
		_ = listener.Close()
		return oauthLogin{}, err
	}
	authURL := chatGPTAuthorizeURL(cfg, redirectURI, state, pkce)
	return oauthLogin{
		ProfileID:   profileID,
		Listener:    listener,
		RedirectURI: redirectURI,
		PKCE:        pkce,
		State:       state,
		AuthURL:     authURL,
	}, nil
}

func runChatGPTLogin(ctx context.Context, cfg Config, profileID string) (string, error) {
	login, err := newChatGPTLogin(cfg, profileID, "")
	if err != nil {
		return "", err
	}
	_ = openBrowser(login.AuthURL)
	return completeChatGPTLogin(ctx, cfg, login)
}

func completeChatGPTLogin(ctx context.Context, cfg Config, login oauthLogin) (string, error) {
	defer login.Listener.Close()

	codeCh := make(chan string, 1)
	errCh := make(chan error, 1)
	server := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/auth/callback" {
				http.NotFound(w, r)
				return
			}
			if got := r.URL.Query().Get("state"); got != login.State {
				http.Error(w, "state mismatch", http.StatusBadRequest)
				select {
				case errCh <- errors.New("oauth state mismatch"):
				default:
				}
				return
			}
			if errText := r.URL.Query().Get("error"); errText != "" {
				desc := r.URL.Query().Get("error_description")
				http.Error(w, "login failed", http.StatusBadRequest)
				select {
				case errCh <- fmt.Errorf("oauth error: %s %s", errText, desc):
				default:
				}
				return
			}
			code := r.URL.Query().Get("code")
			if code == "" {
				http.Error(w, "missing code", http.StatusBadRequest)
				select {
				case errCh <- errors.New("oauth callback missing code"):
				default:
				}
				return
			}
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			_, _ = io.WriteString(w, "CodeGollm login complete. You can close this tab.")
			select {
			case codeCh <- code:
			default:
			}
		}),
	}
	serveDone := make(chan struct{})
	go func() {
		_ = server.Serve(login.Listener)
		close(serveDone)
	}()
	defer func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownCtx)
		<-serveDone
	}()

	var code string
	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case err := <-errCh:
		return "", err
	case code = <-codeCh:
	}
	tokens, err := exchangeCodeForOAuthTokens(ctx, cfg, login.RedirectURI, login.PKCE.Verifier, code)
	if err != nil {
		return "", err
	}
	profile := profileFromOAuthTokens(AuthProfile{}, tokens)
	if apiKey, err := obtainChatGPTAPIKey(ctx, cfg, profile.IDToken); err == nil && apiKey != "" {
		profile.APIKey = apiKey
	}
	store, err := loadAuthProfiles()
	if err != nil {
		return "", err
	}
	store.Profiles[login.ProfileID] = profile
	if err := saveAuthProfiles(store); err != nil {
		return "", err
	}
	msg := fmt.Sprintf("logged in ChatGPT profile %s using account %s", login.ProfileID, emptyDash(profile.AccountID))
	if profile.APIKey == "" {
		msg += "; using ChatGPT Responses backend"
	}
	return msg, nil
}

func listenOAuthCallback() (net.Listener, string, error) {
	for _, port := range []int{defaultChatGPTCallbackPort, fallbackChatGPTCallbackPort} {
		addr := fmt.Sprintf("127.0.0.1:%d", port)
		listener, err := net.Listen("tcp", addr)
		if err == nil {
			return listener, fmt.Sprintf("http://localhost:%d/auth/callback", port), nil
		}
	}
	return nil, "", errors.New("could not bind OAuth callback on 127.0.0.1:1455 or 127.0.0.1:1457")
}

func openBrowser(target string) error {
	commands := [][]string{
		{"xdg-open", target},
		{"open", target},
	}
	for _, command := range commands {
		cmd := exec.Command(command[0], command[1:]...)
		if err := cmd.Start(); err == nil {
			return nil
		}
	}
	return errors.New("no browser opener found")
}

func emptyDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func loadEnvFiles(root, configPath string) []logLine {
	var logs []logLine
	seen := map[string]bool{}
	paths := []string{
		filepath.Join(root, ".env"),
		filepath.Join(filepath.Dir(configPath), ".env"),
	}
	for _, path := range paths {
		abs, err := filepath.Abs(path)
		if err != nil {
			continue
		}
		if seen[abs] {
			continue
		}
		seen[abs] = true
		loaded, err := loadEnvFile(abs)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			logs = append(logs, logLine{Kind: "error", Text: "could not load " + abs + ": " + err.Error()})
			continue
		}
		if loaded > 0 {
			logs = append(logs, logLine{Kind: "system", Text: fmt.Sprintf("loaded %d environment variable(s) from %s", loaded, abs)})
		}
	}
	return logs
}

func loadEnvFile(path string) (int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	loaded := 0
	for lineNo, line := range strings.Split(string(data), "\n") {
		key, value, ok, err := parseEnvLine(line)
		if err != nil {
			return loaded, fmt.Errorf("line %d: %w", lineNo+1, err)
		}
		if !ok {
			continue
		}
		if _, exists := os.LookupEnv(key); exists {
			continue
		}
		if err := os.Setenv(key, value); err != nil {
			return loaded, err
		}
		loaded++
	}
	return loaded, nil
}

func parseEnvLine(line string) (string, string, bool, error) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return "", "", false, nil
	}
	line = strings.TrimPrefix(line, "export ")
	parts := strings.SplitN(line, "=", 2)
	if len(parts) != 2 {
		return "", "", false, errors.New("expected KEY=value")
	}
	key := strings.TrimSpace(parts[0])
	if key == "" {
		return "", "", false, errors.New("empty key")
	}
	value := strings.TrimSpace(parts[1])
	quoted := false
	if len(value) >= 2 {
		quote := value[0]
		if (quote == '"' || quote == '\'') && value[len(value)-1] == quote {
			value = value[1 : len(value)-1]
			quoted = true
		}
	}
	if !quoted {
		if hash := strings.Index(value, " #"); hash >= 0 {
			value = strings.TrimSpace(value[:hash])
		}
	}
	return key, value, true, nil
}

func loadSession(path string) (SessionState, error) {
	var state SessionState
	data, err := os.ReadFile(path)
	if err != nil {
		return state, err
	}
	if err := json.Unmarshal(data, &state); err != nil {
		return state, err
	}
	return state, nil
}

func saveSession(path string, state SessionState) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	state.UpdatedAt = time.Now()
	data, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return err
	}
	file, err := os.CreateTemp(filepath.Dir(path), ".session-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	_, writeErr := file.Write(data)
	if err := errors.Join(writeErr, file.Close()); err != nil {
		return err
	}
	// Go's Windows implementation uses MoveFileEx with MOVEFILE_REPLACE_EXISTING.
	return os.Rename(file.Name(), path)
}

func ensureSystemMessage(messages []ChatMessage, systemPrompt string) []ChatMessage {
	copied := append([]ChatMessage(nil), messages...)
	if len(copied) == 0 {
		return []ChatMessage{{Role: "system", Content: systemPrompt}}
	}
	if copied[0].Role == "system" {
		copied[0].Content = systemPrompt
		return copied
	}
	return append([]ChatMessage{{Role: "system", Content: systemPrompt}}, copied...)
}

func (m model) saveSession() model {
	if err := saveSession(m.sessionPath, SessionState{
		Messages:       m.messages,
		Summary:        m.summary,
		SummaryThrough: m.summaryThrough,
		Goal:           m.goal,
	}); err != nil {
		m.logs = append(m.logs, logLine{Kind: "error", Text: "could not save session: " + err.Error()})
	}
	return m
}

func repairUnansweredToolCalls(messages []ChatMessage) ([]ChatMessage, int) {
	out, repaired, _ := repairToolHistory(messages, 0, "tool call was not executed before the previous session ended")
	return out, repaired
}

func repairToolHistory(messages []ChatMessage, through int, result string) ([]ChatMessage, int, int) {
	repaired := 0
	adjustedThrough := through
	var out []ChatMessage
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		out = append(out, msg)
		if msg.Role != "assistant" || len(msg.ToolCalls) == 0 {
			continue
		}
		answered := map[string]bool{}
		j := i + 1
		for ; j < len(messages); j++ {
			if messages[j].Role == "assistant" || messages[j].Role == "user" {
				break
			}
			if messages[j].Role == "tool" && messages[j].ToolCallID != "" {
				answered[messages[j].ToolCallID] = true
			}
			out = append(out, messages[j])
		}
		for _, call := range msg.ToolCalls {
			if call.ID == "" || answered[call.ID] {
				continue
			}
			out = append(out, ChatMessage{
				Role:       "tool",
				Content:    result,
				ToolName:   call.Function.Name,
				ToolCallID: call.ID,
			})
			repaired++
			if j < through {
				adjustedThrough++
			}
		}
		i = j - 1
	}
	return out, repaired, adjustedThrough
}

func (m model) Init() tea.Cmd {
	return textinput.Blink
}

func workingTickCmd(runID int) tea.Cmd {
	return tea.Tick(180*time.Millisecond, func(time.Time) tea.Msg {
		return workingTickMsg{runID: runID}
	})
}

func (m model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.goalActive() && !time.Now().Before(m.goal.Deadline) {
		m = m.finishGoal(goalExpired, "time budget expired")
	}
	switch msg := msg.(type) {
	case goalDeadlineMsg:
		return m, nil
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
	case workingTickMsg:
		if !m.busy || msg.runID != m.runID {
			return m, nil
		}
		m.workingFrame++
		return m, workingTickCmd(m.runID)
	case tea.PasteMsg:
		if len(m.modelChoices) > 0 {
			return m, nil
		}
		if m.pending != nil && (!m.goalActive() || !strings.HasPrefix(strings.TrimSpace(m.input.Value()+msg.Content), "/")) {
			return m, nil
		}
	case tea.KeyPressMsg:
		if msg.String() == "ctrl+c" && len(m.modelChoices) == 0 {
			return m.endSession(), tea.Quit
		}
		if m.goalActive() {
			if updated, cmd, handled := m.handleGoalInput(msg); handled {
				return updated, cmd
			}
		}
		if m.steering != nil {
			switch msg.String() {
			case "enter":
				instruction := strings.TrimSpace(m.input.Value())
				if instruction == "" {
					return m, nil
				}
				req := *m.steering
				m.steering = nil
				m.input.SetValue("")
				m.input.Placeholder = "Ask codegollm to change code..."
				m.busy = true
				m.logs = append(m.logs, logLine{Kind: "user", Text: "instead of " + formatTool(req) + ": " + instruction})
				m.messages = append(m.messages, ChatMessage{
					Role:       "tool",
					Content:    "tool call denied by user. Requested alternate instruction: " + instruction,
					ToolName:   req.Name,
					ToolCallID: req.Call.ID,
				})
				m = m.closeOutstandingCalls("tool call skipped after the user denied another call in this batch")
				m.messages = append(m.messages, ChatMessage{
					Role: "user",
					Content: "Do not run the proposed tool call " + formatTool(req) + ". Instead: " + instruction +
						". Continue using tools as needed.",
				})
				m = m.saveSession()
				return m.advanceConversation(false)
			case "esc":
				m.pending = m.steering
				m.steering = nil
				m.input.SetValue("")
				m.input.Placeholder = "Ask codegollm to change code..."
				return m, nil
			}
			var cmd tea.Cmd
			m.input, cmd = m.input.Update(msg)
			return m, cmd
		}
		if len(m.modelChoices) > 0 {
			switch msg.String() {
			case "up", "k":
				if m.modelCursor > 0 {
					m.modelCursor--
				}
			case "down", "j":
				if m.modelCursor < len(m.modelChoices)-1 {
					m.modelCursor++
				}
			case "pgup":
				m.modelCursor -= m.modelPageSize()
				if m.modelCursor < 0 {
					m.modelCursor = 0
				}
			case "pgdown":
				m.modelCursor += m.modelPageSize()
				if m.modelCursor >= len(m.modelChoices) {
					m.modelCursor = len(m.modelChoices) - 1
				}
			case "home":
				m.modelCursor = 0
			case "end":
				m.modelCursor = len(m.modelChoices) - 1
			case "enter":
				selected := m.modelChoices[m.modelCursor]
				m.cfg.Model = selected
				m.modelChoices = nil
				m.modelCursor = 0
				m.modelScroll = 0
				m.modelRecommended = ""
				m.modelTotal = 0
				m.modelAll = false
				if err := saveConfig(m.configPath, m.cfg); err != nil {
					m.logs = append(m.logs, logLine{Kind: "error", Text: "model switched to " + selected + " but config save failed: " + err.Error()})
				} else {
					m.logs = append(m.logs, logLine{Kind: "system", Text: "model switched to " + selected + " and saved to " + m.configPath})
				}
			case "esc", "ctrl+c":
				m.modelChoices = nil
				m.modelCursor = 0
				m.modelScroll = 0
				m.modelRecommended = ""
				m.modelTotal = 0
				m.modelAll = false
			}
			m = m.ensureModelCursorVisible()
			return m, nil
		}
		if m.pending != nil {
			switch msg.String() {
			case "y", "enter":
				req := *m.pending
				m.pending = nil
				m.logs = append(m.logs, logLine{Kind: "tool", Text: "approved " + formatTool(req)})
				return m.beginTool(req)
			case "a":
				req := *m.pending
				m.pending = nil
				key := approvalKey(req)
				if !hasApproval(m.cfg.ApprovedTools, key) {
					m.cfg.ApprovedTools = append(m.cfg.ApprovedTools, key)
					if err := saveConfig(m.configPath, m.cfg); err != nil {
						m.logs = append(m.logs, logLine{Kind: "error", Text: "approval saved in memory but config save failed: " + err.Error()})
					}
				}
				m.logs = append(m.logs, logLine{Kind: "tool", Text: "approved always " + formatTool(req)})
				return m.beginTool(req)
			case "n", "esc":
				req := *m.pending
				m.pending = nil
				m.steering = &req
				m.input.SetValue("")
				m.input.Placeholder = "Tell codegollm what to do differently..."
				m.input.Focus()
				m.logs = append(m.logs, logLine{Kind: "system", Text: "denied approval; enter revised instruction"})
				return m, nil
			}
			return m, nil
		}
		switch msg.String() {
		case "esc":
			if m.busy {
				if m.goalActive() {
					return m.finishGoal(goalStopped, "interrupted by user"), nil
				}
				return m.interruptRun("interrupted by user").saveSession(), nil
			}
		case "ctrl+u":
			m.input.SetValue("")
			m.promptHistoryPos = -1
			m.promptDraft = ""
			return m, nil
		case "up":
			if !m.busy {
				return m.historyPrev(), nil
			}
		case "down":
			if !m.busy {
				return m.historyNext(), nil
			}
		case "enter":
			if m.busy {
				return m, nil
			}
			prompt := strings.TrimSpace(m.input.Value())
			if prompt == "" {
				return m, nil
			}
			m = m.addPromptHistory(prompt)
			m.input.SetValue("")
			if strings.HasPrefix(prompt, "/") {
				return m.handleSlashCommand(prompt)
			}
			m.busy = true
			m.messages = append(m.messages, ChatMessage{Role: "user", Content: prompt})
			m.logs = append(m.logs, logLine{Kind: "user", Text: prompt})
			m = m.saveSession()
			return m.advanceConversation(false)
		}
	case assistantMsg:
		var ok bool
		m, ok = m.finishRun(msg.runID)
		if !ok {
			return m, nil
		}
		m.busy = false
		if reasoning := reasoningTextFromMessage(msg.msg); m.cfg.IncludeReasoningInContext && reasoning != "" {
			reasoningMsg := ChatMessage{Role: "assistant", Content: reasoning}
			m.messages = append(m.messages, reasoningMsg)
			m.logs = append(m.logs, logLine{Kind: "assistant", Text: reasoning})
		}
		msg.msg = clearReasoningMetadata(msg.msg)
		assignToolCallIDs(msg.msg.ToolCalls, len(m.messages))
		var outcome goalStatus
		var reason string
		if m.goalActive() && len(msg.msg.ToolCalls) == 0 {
			msg.msg.Content, outcome, reason = goalReply(msg.msg.Content)
		}
		if outcome == "" || msg.msg.Content != "" {
			m.messages = append(m.messages, msg.msg)
		}
		if msg.msg.Content != "" {
			m.logs = append(m.logs, logLine{Kind: "assistant", Text: msg.msg.Content})
		}
		if outcome != "" {
			return m.finishGoal(outcome, reason), nil
		}
		m = m.saveSession()
		if len(msg.msg.ToolCalls) > 0 {
			return m.handleNextToolCall()
		}
		if m.goalActive() {
			return m.advanceConversation(false)
		}
		if shouldForceToolUse(msg.msg.Content) {
			nudge := ChatMessage{
				Role: "user",
				Content: strings.Join([]string{
					"Do not ask me to provide code, file contents, patches, commands, or implementation details.",
					"You are the coding agent. Continue by using your tools to inspect the workspace, write the needed code, and run relevant checks.",
					"Use project lint, format, and test commands when available; add suitable lint tooling if the project lacks it and the language warrants it.",
					"Only ask a question if the requirement is genuinely ambiguous and cannot be resolved by reading files or making a reasonable implementation choice.",
					"Always test a change after making it, preferably with automated tests.  If those pass run the whole suite.  Run the code yourself if the environment allows and you can inspect the results.  Fix errors that occur.  Examine tool output for errors and follow up to fix them.  Always rerun tests you edit.",
				}, " "),
			}
			m.messages = append(m.messages, nudge)
			m.logs = append(m.logs, logLine{Kind: "system", Text: "prompted model to continue with tools"})
			m = m.saveSession()
			return m.advanceConversation(false)
		}
		return m, nil
	case toolResultMsg:
		var ok bool
		m, ok = m.finishRun(msg.runID)
		if !ok {
			return m, nil
		}
		m.busy = true
		msg.result = truncateToolResult(msg.result)
		m.messages = append(m.messages, ChatMessage{Role: "tool", Content: msg.result, ToolName: msg.req.Name, ToolCallID: msg.req.Call.ID})
		m.logs = append(m.logs, logLine{Kind: "tool", Text: previewContent(strings.TrimSpace(msg.result))})
		m = m.saveSession()
		return m.advanceConversation(false)
	case summaryMsg:
		return m.applyCompaction(msg)
	case modelsMsg:
		var ok bool
		m, ok = m.finishRun(msg.runID)
		if !ok {
			return m, nil
		}
		m.busy = false
		if len(msg.models) == 0 {
			m.logs = append(m.logs, logLine{Kind: "error", Text: "no models found"})
			return m, nil
		}
		m.modelChoices = msg.models
		m.modelRecommended = msg.recommended
		m.modelTotal = msg.total
		m.modelAll = msg.all
		m.modelCursor = 0
		m.modelScroll = 0
		for i, name := range msg.models {
			if name == m.cfg.Model {
				m.modelCursor = i
				break
			}
		}
		m = m.ensureModelCursorVisible()
	case authMsg:
		var ok bool
		m, ok = m.finishRun(msg.runID)
		if !ok {
			return m, nil
		}
		m.busy = false
		if msg.err != nil {
			m.logs = append(m.logs, logLine{Kind: "error", Text: msg.err.Error()})
			return m, nil
		}
		m.logs = append(m.logs, logLine{Kind: "system", Text: msg.text})
	case errMsg:
		var ok bool
		m, ok = m.finishRun(msg.runID)
		if !ok {
			return m, nil
		}
		if isContextWindowError(msg.err) {
			if !msg.contextRetry && m.compactionThrough(true) > m.historyStart() {
				m.logs = append(m.logs, logLine{Kind: "system", Text: "context exceeded selected model; compacting unprocessed history before retry"})
				return m.advanceConversation(true)
			}
			msg.err = fmt.Errorf("model context limit exceeded with preserved history: %w", msg.err)
		}
		return m.failConversation(msg.err), nil
	}
	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)
	return m, cmd
}

func (m model) View() tea.View {
	var b strings.Builder
	b.WriteString(titleStyle.Render("CodeGollm " + appVersion))
	b.WriteString("\n")
	b.WriteString(fmt.Sprintf("root: %s | provider: %s | model: %s | saved approvals: %d\n\n", m.root, m.cfg.Provider, m.cfg.Model, len(m.cfg.ApprovedTools)))
	if m.goalActive() {
		b.WriteString("Goal active | " + m.goal.remainingAt(time.Now()).Round(time.Second).String() + " left | /goal status or /goal stop\n\n")
	}

	maxLogs := 18
	if len(m.modelChoices) > 0 {
		maxLogs = 6
	}
	start := 0
	if len(m.logs) > maxLogs {
		start = len(m.logs) - maxLogs
	}
	for _, l := range m.logs[start:] {
		b.WriteString(m.renderLogLine(l))
		b.WriteString("\n\n")
	}

	if m.steering != nil {
		b.WriteString(boxStyle.Render("Tell codegollm what to do differently for:\n\n" + formatTool(*m.steering) + "\n\n[enter] send instruction  [esc] back to approval"))
		b.WriteString("\n\n")
	} else if m.pending != nil {
		help := "[y/enter] approve once  [a] always approve exact operation  [n/esc] deny and tell me what to do differently"
		approval := "Approval required\n\n" + m.pending.Preview
		if m.pending.Name == "bash" && m.goalActive() {
			approval += "\nExecution also ends at the goal deadline."
		}
		if m.pending.Diff != "" {
			approval += "\n\n" + renderDiff(m.pending.Diff)
		}
		approval += "\n\n" + help
		b.WriteString(boxStyle.Render(approval))
		b.WriteString("\n\n")
	} else if len(m.modelChoices) > 0 {
		var list strings.Builder
		start, end := m.modelVisibleRange()
		shown := end - start
		mode := "curated"
		if m.modelAll {
			mode = "all"
		}
		total := m.modelTotal
		if total <= 0 {
			total = len(m.modelChoices)
		}
		list.WriteString(fmt.Sprintf("Select model (%s, showing %d of %d, %d-%d)\n\n", mode, shown, total, start+1, end))
		for i := start; i < end; i++ {
			name := m.modelChoices[i]
			cursor := "  "
			if i == m.modelCursor {
				cursor = "> "
			}
			list.WriteString(cursor)
			list.WriteString(name)
			if name == m.cfg.Model {
				list.WriteString("  current")
			} else if name == m.modelRecommended {
				list.WriteString("  recommended")
			}
			list.WriteString("\n")
		}
		list.WriteString("\n[up/down] move  [pgup/pgdn] page  [home/end] jump  [enter] select  [esc] cancel")
		if !m.modelAll && total > len(m.modelChoices) {
			list.WriteString("\nUse /model all to browse every available model.")
		}
		b.WriteString(boxStyle.Render(list.String()))
		b.WriteString("\n\n")
	} else if m.busy {
		b.WriteString(toolStyle.Render(m.workingText()))
		b.WriteString("\n\n")
	}

	b.WriteString(m.input.View())
	b.WriteString("\n")
	if m.busy && m.pending == nil && m.steering == nil && len(m.modelChoices) == 0 {
		b.WriteString("enter sends | esc interrupts | ctrl+c quits")
	} else {
		b.WriteString("enter sends | up/down history | ctrl+u clears | ctrl+c quits")
	}
	return tea.NewView(b.String())
}

func (m model) renderLogLine(line logLine) string {
	style := assistantStyle
	label := "assistant"
	switch line.Kind {
	case "user":
		style = userStyle
		label = "you"
	case "tool":
		style = toolStyle
		label = "tool"
	case "error":
		style = errStyle
		label = "error"
	case "system":
		style = titleStyle
		label = "system"
	}
	prefix := label + ": "
	width := m.width
	if width <= 0 {
		width = 100
	}
	textWidth := width - len(prefix)
	if textWidth < 20 {
		textWidth = 20
	}
	var wrapped string
	if line.Kind == "assistant" {
		wrapped = m.replyMarkdown.render(line.Text, textWidth)
	} else {
		wrapped = wrapText(line.Text, textWidth)
	}
	lines := strings.Split(wrapped, "\n")
	var b strings.Builder
	for i, text := range lines {
		if i == 0 {
			b.WriteString(style.Render(prefix))
		} else {
			b.WriteString(strings.Repeat(" ", len(prefix)))
		}
		b.WriteString(text)
		if i < len(lines)-1 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

func (m model) addPromptHistory(prompt string) model {
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return m
	}
	if len(m.promptHistory) == 0 || m.promptHistory[len(m.promptHistory)-1] != prompt {
		m.promptHistory = append(m.promptHistory, prompt)
	}
	const maxPromptHistory = 100
	if len(m.promptHistory) > maxPromptHistory {
		m.promptHistory = append([]string(nil), m.promptHistory[len(m.promptHistory)-maxPromptHistory:]...)
	}
	m.promptHistoryPos = -1
	m.promptDraft = ""
	return m
}

func (m model) historyPrev() model {
	if len(m.promptHistory) == 0 {
		return m
	}
	if m.promptHistoryPos == -1 {
		m.promptDraft = m.input.Value()
		m.promptHistoryPos = len(m.promptHistory) - 1
	} else if m.promptHistoryPos > 0 {
		m.promptHistoryPos--
	}
	m.input.SetValue(m.promptHistory[m.promptHistoryPos])
	return m
}

func (m model) historyNext() model {
	if len(m.promptHistory) == 0 || m.promptHistoryPos == -1 {
		return m
	}
	if m.promptHistoryPos < len(m.promptHistory)-1 {
		m.promptHistoryPos++
		m.input.SetValue(m.promptHistory[m.promptHistoryPos])
		return m
	}
	m.promptHistoryPos = -1
	m.input.SetValue(m.promptDraft)
	m.promptDraft = ""
	return m
}

func (m model) workingText() string {
	frames := []string{"working   ", "working.  ", "working.. ", "working..."}
	return frames[m.workingFrame%len(frames)]
}

func (m model) modelPageSize() int {
	size := 10
	if m.height > 0 {
		size = m.height - 14
	}
	if size < 5 {
		return 5
	}
	if size > 12 {
		return 12
	}
	return size
}

func (m model) ensureModelCursorVisible() model {
	if len(m.modelChoices) == 0 {
		m.modelCursor = 0
		m.modelScroll = 0
		return m
	}
	if m.modelCursor < 0 {
		m.modelCursor = 0
	}
	if m.modelCursor >= len(m.modelChoices) {
		m.modelCursor = len(m.modelChoices) - 1
	}
	pageSize := m.modelPageSize()
	if m.modelCursor < m.modelScroll {
		m.modelScroll = m.modelCursor
	}
	if m.modelCursor >= m.modelScroll+pageSize {
		m.modelScroll = m.modelCursor - pageSize + 1
	}
	if m.modelScroll < 0 {
		m.modelScroll = 0
	}
	maxScroll := len(m.modelChoices) - pageSize
	if maxScroll < 0 {
		maxScroll = 0
	}
	if m.modelScroll > maxScroll {
		m.modelScroll = maxScroll
	}
	return m
}

func (m model) modelVisibleRange() (int, int) {
	m = m.ensureModelCursorVisible()
	start := m.modelScroll
	end := start + m.modelPageSize()
	if end > len(m.modelChoices) {
		end = len(m.modelChoices)
	}
	return start, end
}

func wrapText(text string, width int) string {
	if width <= 0 {
		return text
	}
	var out []string
	for _, paragraph := range strings.Split(text, "\n") {
		out = append(out, wrapParagraph(paragraph, width)...)
	}
	return strings.Join(out, "\n")
}

func wrapParagraph(text string, width int) []string {
	if text == "" {
		return []string{""}
	}
	words := strings.Fields(text)
	if len(words) == 0 {
		return []string{""}
	}
	var lines []string
	current := words[0]
	for _, word := range words[1:] {
		if len([]rune(current))+1+len([]rune(word)) <= width {
			current += " " + word
			continue
		}
		lines = append(lines, current)
		current = word
		for len([]rune(current)) > width {
			runes := []rune(current)
			lines = append(lines, string(runes[:width]))
			current = string(runes[width:])
		}
	}
	for len([]rune(current)) > width {
		runes := []rune(current)
		lines = append(lines, string(runes[:width]))
		current = string(runes[width:])
	}
	if current != "" {
		lines = append(lines, current)
	}
	return lines
}

func (m model) beginRun(active *toolRequest) (model, int, context.Context) {
	if m.cancel != nil {
		m.cancel()
	}
	parent := context.Background()
	if m.goalActive() {
		parent = m.goalContext
	}
	ctx, cancel := context.WithCancel(parent)
	m.runID++
	m.cancel = cancel
	m.activeTool = active
	m.busy = true
	m.workingFrame = 0
	return m, m.runID, ctx
}

func (m model) finishRun(runID int) (model, bool) {
	if runID != 0 && runID != m.runID {
		return m, false
	}
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}
	m.activeTool = nil
	return m, true
}

func (m model) interruptRun(reason string) model {
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}
	m.runID++
	if m.activeTool != nil {
		m.logs = append(m.logs, logLine{Kind: "system", Text: "interrupted " + formatTool(*m.activeTool)})
		m.activeTool = nil
	} else if m.busy || m.pending != nil || m.steering != nil || !m.goalActive() {
		m.logs = append(m.logs, logLine{Kind: "system", Text: "interrupted current response"})
	}
	m.busy = false
	if m.steering != nil {
		m.input.Placeholder = "Ask codegollm to change code..."
	}
	m.pending = nil
	m.steering = nil
	return m.closeOutstandingCalls("tool call " + reason)
}

func (m model) closeOutstandingCalls(result string) model {
	m.messages, _, m.summaryThrough = repairToolHistory(m.messages, m.summaryThrough, result)
	return m
}

func (m model) endSession() model {
	if m.goalActive() {
		m = m.finishGoal(goalStopped, "session closed by user")
	} else if m.busy || m.pending != nil || m.steering != nil {
		m = m.interruptRun("interrupted because the session closed").saveSession()
	}
	return m
}

func (m model) handleSlashCommand(prompt string) (tea.Model, tea.Cmd) {
	fields := strings.Fields(prompt)
	cmd := fields[0]
	switch cmd {
	case "/goal":
		return m.handleGoalCommand(prompt, fields)
	case "/auth":
		m.logs = append(m.logs, logLine{Kind: "system", Text: authStatus(m.cfg)})
		return m, nil
	case "/login":
		if len(fields) < 2 {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "usage: /login openai-chatgpt [profile] [workspace_id] or /login openai-api-key [profile] [env]"})
			return m, nil
		}
		kind := strings.ToLower(fields[1])
		switch kind {
		case "openai-api-key", "api-key":
			profileID := defaultAuthProfile
			if len(fields) >= 3 {
				profileID = fields[2]
			}
			envName := m.cfg.OpenAIAPIKeyEnv
			if len(fields) >= 4 {
				envName = fields[3]
			}
			if err := registerEnvAPIKeyProfile(profileID, envName); err != nil {
				m.logs = append(m.logs, logLine{Kind: "error", Text: err.Error()})
				return m, nil
			}
			m.cfg.Provider = providerOpenAI
			m.cfg.AuthProfile = profileID
			m.cfg.OpenAIAPIKeyEnv = envName
			if err := saveConfig(m.configPath, m.cfg); err != nil {
				m.logs = append(m.logs, logLine{Kind: "error", Text: "auth profile saved but config save failed: " + err.Error()})
				return m, nil
			}
			m.logs = append(m.logs, logLine{Kind: "system", Text: fmt.Sprintf("using OpenAI API key profile %s from env %s", profileID, envName)})
			return m, nil
		case providerOpenAIChatGPT:
			profileID := defaultChatGPTAuthProfile
			if len(fields) >= 3 {
				profileID = fields[2]
			}
			workspaceID := ""
			if len(fields) >= 4 {
				workspaceID = fields[3]
			}
			login, err := newChatGPTLogin(m.cfg, profileID, workspaceID)
			if err != nil {
				m.logs = append(m.logs, logLine{Kind: "error", Text: err.Error()})
				return m, nil
			}
			m.cfg.Provider = providerOpenAIChatGPT
			m.cfg.AuthProfile = login.ProfileID
			if workspaceID != "" {
				m.cfg.ChatGPTWorkspaceID = workspaceID
			}
			if err := saveConfig(m.configPath, m.cfg); err != nil {
				_ = login.Listener.Close()
				m.logs = append(m.logs, logLine{Kind: "error", Text: "could not save config: " + err.Error()})
				return m, nil
			}
			_ = openBrowser(login.AuthURL)
			m.logs = append(m.logs, logLine{Kind: "system", Text: "opened ChatGPT login; if no browser appears, open this URL: " + login.AuthURL})
			m, runID, ctx := m.beginRun(nil)
			return m, tea.Batch(chatGPTLoginCmd(ctx, m.cfg, login, runID), workingTickCmd(runID))
		default:
			m.logs = append(m.logs, logLine{Kind: "error", Text: "unknown login provider: " + fields[1]})
			return m, nil
		}
	case "/logout":
		profileID := m.cfg.AuthProfile
		if len(fields) >= 2 {
			profileID = fields[1]
		}
		if strings.TrimSpace(profileID) == "" {
			profileID = defaultAuthProfile
		}
		if err := deleteAuthProfile(profileID); err != nil {
			m.logs = append(m.logs, logLine{Kind: "error", Text: err.Error()})
			return m, nil
		}
		if m.cfg.AuthProfile == profileID {
			m.cfg.Provider = providerOpenAI
			m.cfg.AuthProfile = defaultAuthProfile
			if err := saveConfig(m.configPath, m.cfg); err != nil {
				m.logs = append(m.logs, logLine{Kind: "error", Text: "profile removed but config save failed: " + err.Error()})
				return m, nil
			}
		}
		m.logs = append(m.logs, logLine{Kind: "system", Text: "removed auth profile " + profileID})
		return m, nil
	case "/model":
		if len(fields) >= 2 && strings.EqualFold(fields[1], "auto") {
			m.cfg.Model = "auto"
			if err := saveConfig(m.configPath, m.cfg); err != nil {
				m.logs = append(m.logs, logLine{Kind: "error", Text: "model switched to auto but config save failed: " + err.Error()})
			} else {
				m.logs = append(m.logs, logLine{Kind: "system", Text: "model switched to auto; CodeGollm will use the first available preferred model"})
			}
			return m, nil
		}
		allModels := len(fields) >= 2 && strings.EqualFold(fields[1], "all")
		if len(fields) >= 2 && !allModels {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "usage: /model, /model all, or /model auto"})
			return m, nil
		}
		if allModels {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "loading all models for " + providerName(m.cfg) + "..."})
		} else {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "loading curated models for " + providerName(m.cfg) + "..."})
		}
		m, runID, ctx := m.beginRun(nil)
		return m, tea.Batch(listModelsCmd(ctx, m.cfg, runID, allModels), workingTickCmd(runID))
	case "/reasoning":
		if len(fields) < 2 {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "reasoning: " + m.cfg.ReasoningLevel + " | usage: /reasoning none|minimal|low|medium|high|xhigh"})
			return m, nil
		}
		level := strings.ToLower(strings.TrimSpace(fields[1]))
		if err := validateReasoningLevel(level); err != nil {
			m.logs = append(m.logs, logLine{Kind: "error", Text: err.Error()})
			return m, nil
		}
		m.cfg.ReasoningLevel = level
		if err := saveConfig(m.configPath, m.cfg); err != nil {
			m.logs = append(m.logs, logLine{Kind: "error", Text: "reasoning changed to " + level + " but config save failed: " + err.Error()})
		} else {
			m.logs = append(m.logs, logLine{Kind: "system", Text: "reasoning changed to " + level})
		}
		return m, nil
	case "/fast":
		if len(fields) < 2 || strings.EqualFold(fields[1], "toggle") {
			m.cfg.Fast = !m.cfg.Fast
		} else {
			switch strings.ToLower(strings.TrimSpace(fields[1])) {
			case "on", "true", "yes", "1":
				m.cfg.Fast = true
			case "off", "false", "no", "0":
				m.cfg.Fast = false
			default:
				m.logs = append(m.logs, logLine{Kind: "system", Text: "fast: " + fmt.Sprint(m.cfg.Fast) + " | usage: /fast [on|off|toggle]"})
				return m, nil
			}
		}
		if err := saveConfig(m.configPath, m.cfg); err != nil {
			m.logs = append(m.logs, logLine{Kind: "error", Text: fmt.Sprintf("fast changed to %v but config save failed: %v", m.cfg.Fast, err)})
		} else {
			m.logs = append(m.logs, logLine{Kind: "system", Text: fmt.Sprintf("fast changed to %v", m.cfg.Fast)})
		}
		return m, nil
	case "/help":
		m.logs = append(m.logs, logLine{Kind: "system", Text: "commands: /auth, /login openai-chatgpt [profile] [workspace_id], /login openai-api-key [profile] [env], /logout [profile], /model, /model all, /model auto, /reasoning [none|minimal|low|medium|high|xhigh], /fast [on|off|toggle], /goal 30m <objective>, /goal status, /goal stop, /goal resume, /help"})
		return m, nil
	default:
		m.logs = append(m.logs, logLine{Kind: "error", Text: "unknown command: " + cmd})
		return m, nil
	}
}

func (m model) prepareTool(call ToolCall) (toolRequest, error) {
	req := reqFromCall(call)
	args, err := parseToolArgs(call.Function.Arguments)
	if err != nil {
		return req, err
	}
	req.Args = args
	switch req.Name {
	case "read":
		path, err := cleanPath(m.root, argValue(req.Args, "path", "file_path", "filepath", "file", "filename"))
		if err != nil {
			return req, err
		}
		req.Args["path"] = path
		if err := validateSearchArgs(req.Args); err != nil {
			return req, err
		}
		req.Preview = formatTool(req)
	case "write":
		path, err := cleanPath(m.root, argValue(req.Args, "path", "file_path", "filepath", "file", "filename"))
		if err != nil {
			return req, err
		}
		content := argValue(req.Args, "content", "contents", "text", "body", "data")
		if content == "" {
			return req, errors.New("content is empty")
		}
		req.Args["path"] = path
		req.Args["content"] = content
		req.Preview = "write " + path
		req.Diff = m.writePreviewDiff(path, content)
	case "edit":
		path, err := cleanPath(m.root, argValue(req.Args, "path", "file_path", "filepath", "file", "filename"))
		if err != nil {
			return req, err
		}
		oldText := argValue(req.Args, "old", "old_text", "before", "search", "find")
		newText := argValue(req.Args, "new", "new_text", "after", "replace", "replacement")
		if oldText == "" {
			return req, errors.New("old text is empty")
		}
		req.Args["path"] = path
		req.Args["old"] = oldText
		req.Args["new"] = newText
		req.Preview = "edit " + path
		req.Diff = replacementDiff(oldText, newText)
	case "bash":
		command := argValue(req.Args, "command", "cmd", "shell", "script")
		if strings.TrimSpace(command) == "" {
			return req, errors.New("bash command is empty")
		}
		req.Args["command"] = command
		req.Preview = "$ " + req.Args["command"]
		if err := m.cfg.configureBashTimeout(&req); err != nil {
			return req, err
		}
	default:
		return req, errors.New("unknown tool: " + req.Name)
	}
	return req, nil
}

func reqFromCall(call ToolCall) toolRequest {
	return toolRequest{Call: call, Name: call.Function.Name, Args: map[string]string{}}
}

func parseToolArgs(raw json.RawMessage) (map[string]string, error) {
	args := map[string]string{}
	if len(raw) == 0 || string(raw) == "null" {
		return args, nil
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return nil, fmt.Errorf("invalid arguments: %w; raw=%s", err, string(raw))
	}
	if s, ok := value.(string); ok {
		if err := json.Unmarshal([]byte(s), &value); err != nil {
			return nil, fmt.Errorf("arguments were a string, not a JSON object: %s", s)
		}
	}
	flattenArgs("", value, args)
	return args, nil
}

func flattenArgs(prefix string, value any, out map[string]string) {
	if prefix == "timeout" && value != nil {
		out[prefix] = fmt.Sprint(value)
		return
	}
	switch v := value.(type) {
	case map[string]any:
		for key, nested := range v {
			normalized := normalizeArgName(key)
			if prefix == "" || prefix == "input" || prefix == "args" || prefix == "arguments" {
				flattenArgs(normalized, nested, out)
			} else {
				flattenArgs(prefix+"_"+normalized, nested, out)
			}
		}
	case string:
		if prefix != "" {
			out[prefix] = v
		}
	case float64, bool:
		if prefix != "" {
			out[prefix] = fmt.Sprint(v)
		}
	}
}

func normalizeArgName(name string) string {
	name = strings.TrimSpace(strings.ToLower(name))
	name = strings.ReplaceAll(name, "-", "_")
	name = strings.ReplaceAll(name, " ", "_")
	return name
}

func argValue(args map[string]string, names ...string) string {
	for _, name := range names {
		if value := strings.TrimSpace(args[normalizeArgName(name)]); value != "" {
			return value
		}
	}
	return ""
}

func formatTool(req toolRequest) string {
	switch req.Name {
	case "read":
		if pattern, ok := req.Args["pattern"]; ok {
			return fmt.Sprintf("search %s for %q", req.Args["path"], pattern)
		}
		if req.Args["list_files"] == "true" {
			return "list files in " + req.Args["path"]
		}
		return "read " + req.Args["path"]
	case "write", "edit":
		return req.Name + " " + req.Args["path"]
	case "bash":
		return "bash " + req.Args["command"]
	default:
		return req.Name
	}
}

func approvalKey(req toolRequest) string {
	switch req.Name {
	case "read":
		return "read:" + req.Args["path"]
	case "write":
		return "write:" + req.Args["path"] + ":" + req.Args["content"]
	case "edit":
		return "edit:" + req.Args["path"] + ":" + req.Args["old"] + "=>" + req.Args["new"]
	case "bash":
		if req.ExtendedTimeout {
			return "bash-timeout:" + req.Timeout.String() + ":" + strings.TrimSpace(req.Args["command"])
		}
		return "bash:" + strings.TrimSpace(req.Args["command"])
	default:
		return req.Name + ":" + fmt.Sprint(req.Args)
	}
}

func hasApproval(approvals []string, key string) bool {
	for _, approval := range approvals {
		if approval == key {
			return true
		}
	}
	return false
}

func cleanPath(root, p string) (string, error) {
	if strings.TrimSpace(p) == "" {
		return "", errors.New("path is empty")
	}
	if filepath.IsAbs(p) {
		return "", errors.New("absolute paths are not allowed")
	}
	abs, err := filepath.Abs(filepath.Join(root, p))
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(root, abs)
	if err != nil {
		return "", err
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", errors.New("path escapes workspace root")
	}
	return rel, nil
}

func previewContent(s string) string {
	if len(s) > 3000 {
		return s[:3000] + "\n... truncated ..."
	}
	return s
}

func truncateToolResult(s string) string {
	return truncateWithMiddle(s, maxToolResultBytes, "tool output")
}

func truncateWithMiddle(s string, maxBytes int, label string) string {
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s
	}
	headEnd := maxBytes / 2
	tailStart := len(s) - (maxBytes - headEnd)
	for headEnd > 0 && !utf8.RuneStart(s[headEnd]) {
		headEnd--
	}
	for tailStart < len(s) && !utf8.RuneStart(s[tailStart]) {
		tailStart++
	}
	head, tail := s[:headEnd], s[tailStart:]
	return fmt.Sprintf("%s\n... %s truncated from %d bytes to %d bytes; showing start and end only ...\n%s", head, label, len(s), len(head)+len(tail), tail)
}

func (m model) writePreviewDiff(path, content string) string {
	current, err := os.ReadFile(filepath.Join(m.root, path))
	if err != nil {
		return addedFileDiff(content)
	}
	return simpleLineDiff(string(current), content)
}

func addedFileDiff(content string) string {
	var b strings.Builder
	b.WriteString("--- /dev/null\n")
	b.WriteString("+++ proposed\n")
	for _, line := range splitLines(content) {
		b.WriteString("+")
		b.WriteString(line)
		b.WriteString("\n")
	}
	return previewContent(b.String())
}

func replacementDiff(oldText, newText string) string {
	var b strings.Builder
	b.WriteString("--- old\n")
	b.WriteString("+++ new\n")
	for _, line := range splitLines(oldText) {
		b.WriteString("-")
		b.WriteString(line)
		b.WriteString("\n")
	}
	for _, line := range splitLines(newText) {
		b.WriteString("+")
		b.WriteString(line)
		b.WriteString("\n")
	}
	return previewContent(b.String())
}

func simpleLineDiff(oldText, newText string) string {
	oldLines := splitLines(oldText)
	newLines := splitLines(newText)
	if strings.Join(oldLines, "\n") == strings.Join(newLines, "\n") {
		return "no textual change"
	}
	table := make([][]int, len(oldLines)+1)
	for i := range table {
		table[i] = make([]int, len(newLines)+1)
	}
	for i := len(oldLines) - 1; i >= 0; i-- {
		for j := len(newLines) - 1; j >= 0; j-- {
			if oldLines[i] == newLines[j] {
				table[i][j] = table[i+1][j+1] + 1
			} else if table[i+1][j] >= table[i][j+1] {
				table[i][j] = table[i+1][j]
			} else {
				table[i][j] = table[i][j+1]
			}
		}
	}
	var b strings.Builder
	b.WriteString("--- current\n")
	b.WriteString("+++ proposed\n")
	i, j := 0, 0
	for i < len(oldLines) && j < len(newLines) {
		switch {
		case oldLines[i] == newLines[j]:
			b.WriteString(" ")
			b.WriteString(oldLines[i])
			b.WriteString("\n")
			i++
			j++
		case table[i+1][j] >= table[i][j+1]:
			b.WriteString("-")
			b.WriteString(oldLines[i])
			b.WriteString("\n")
			i++
		default:
			b.WriteString("+")
			b.WriteString(newLines[j])
			b.WriteString("\n")
			j++
		}
	}
	for ; i < len(oldLines); i++ {
		b.WriteString("-")
		b.WriteString(oldLines[i])
		b.WriteString("\n")
	}
	for ; j < len(newLines); j++ {
		b.WriteString("+")
		b.WriteString(newLines[j])
		b.WriteString("\n")
	}
	return previewContent(b.String())
}

func splitLines(s string) []string {
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return []string{""}
	}
	return strings.Split(s, "\n")
}

func renderDiff(diff string) string {
	var b strings.Builder
	for _, line := range strings.Split(diff, "\n") {
		switch {
		case strings.HasPrefix(line, "+++") || strings.HasPrefix(line, "---"):
			b.WriteString(metaStyle.Render(line))
		case strings.HasPrefix(line, "+"):
			b.WriteString(addStyle.Render(line))
		case strings.HasPrefix(line, "-"):
			b.WriteString(delStyle.Render(line))
		default:
			b.WriteString(line)
		}
		b.WriteString("\n")
	}
	return strings.TrimSuffix(b.String(), "\n")
}

func shouldForceToolUse(content string) bool {
	text := strings.ToLower(content)
	if strings.TrimSpace(text) == "" {
		return false
	}
	phrases := []string{
		"please provide the code",
		"please provide code",
		"provide the code",
		"provide the file",
		"provide the contents",
		"provide the html",
		"provide the css",
		"provide the javascript",
		"send me the code",
		"paste the code",
		"you can replace",
		"you should replace",
		"you need to replace",
		"you can run",
		"you should run",
		"you need to run",
		"run the following",
		"copy this into",
		"save this as",
	}
	for _, phrase := range phrases {
		if strings.Contains(text, phrase) {
			return true
		}
	}
	return strings.Contains(text, "please") &&
		(strings.Contains(text, "provide") || strings.Contains(text, "paste")) &&
		(strings.Contains(text, "code") || strings.Contains(text, "file") || strings.Contains(text, "html") || strings.Contains(text, "javascript") || strings.Contains(text, "css"))
}

func isContextWindowError(err error) bool {
	if err == nil {
		return false
	}
	text := strings.ToLower(err.Error())
	return strings.Contains(text, "context window") ||
		strings.Contains(text, "context length") ||
		strings.Contains(text, "context_length_exceeded") ||
		strings.Contains(text, "input exceeds") ||
		strings.Contains(text, "maximum context")
}

func (m model) handleNextToolCall() (tea.Model, tea.Cmd) {
	call, ok := m.nextUnansweredToolCall()
	if !ok {
		return m.requestModel(false)
	}
	req, err := m.prepareTool(call)
	if err != nil {
		rejected := reqFromCall(call)
		result := fmt.Sprintf("tool rejected: %s. Tool %q must use valid JSON object arguments. Raw arguments: %s", err.Error(), rejected.Name, string(call.Function.Arguments))
		m, runID, _ := m.beginRun(nil)
		return m, func() tea.Msg { return toolResultMsg{runID: runID, req: rejected, result: result} }
	}
	if req.Name == "read" || hasApproval(m.cfg.ApprovedTools, approvalKey(req)) {
		m.logs = append(m.logs, logLine{Kind: "tool", Text: "running " + formatTool(req)})
		return m.beginTool(req)
	}
	m.busy = false
	m.pending = &req
	m.logs = append(m.logs, logLine{Kind: "tool", Text: "approval requested for " + formatTool(req)})
	return m, nil
}

func (m model) nextUnansweredToolCall() (ToolCall, bool) {
	for i := len(m.messages) - 1; i >= 0; i-- {
		msg := m.messages[i]
		if msg.Role == "user" || (msg.Role == "assistant" && len(msg.ToolCalls) == 0) {
			break
		}
		if msg.Role != "assistant" {
			continue
		}
		answered := map[string]bool{}
		for j := i + 1; j < len(m.messages); j++ {
			if m.messages[j].Role == "assistant" || m.messages[j].Role == "user" {
				break
			}
			if m.messages[j].Role == "tool" && m.messages[j].ToolCallID != "" {
				answered[m.messages[j].ToolCallID] = true
			}
		}
		for _, call := range msg.ToolCalls {
			if call.ID == "" || !answered[call.ID] {
				return call, true
			}
		}
		return ToolCall{}, false
	}
	return ToolCall{}, false
}

func callModelCmd(ctx context.Context, cfg Config, messages []ChatMessage, runID int, contextRetry bool) tea.Cmd {
	return func() tea.Msg {
		msg, err := callModel(ctx, cfg, messages, toolSchemas())
		if err != nil {
			return errMsg{runID: runID, err: err, contextRetry: contextRetry}
		}
		return assistantMsg{runID: runID, msg: msg}
	}
}

func callModel(ctx context.Context, cfg Config, messages []ChatMessage, tools []ToolSchema) (ChatMessage, error) {
	switch strings.ToLower(strings.TrimSpace(cfg.Provider)) {
	case "", providerOpenAI:
		return callOpenAIResponses(ctx, cfg, messages, tools)
	case providerOpenAICompat:
		return callOpenAI(ctx, cfg, messages, tools)
	case providerOpenAIChatGPT:
		return callChatGPTCodexResponses(ctx, cfg, messages, tools)
	case "ollama":
		return callOllama(ctx, cfg, messages, tools)
	default:
		return ChatMessage{}, errors.New("unknown provider: " + cfg.Provider)
	}
}

func callOpenAIResponses(ctx context.Context, cfg Config, messages []ChatMessage, tools []ToolSchema) (ChatMessage, error) {
	auth, err := resolveAuth(ctx, cfg)
	if err != nil {
		return ChatMessage{}, err
	}
	if auth.APIKey == "" {
		return ChatMessage{}, errors.New("OpenAI Responses provider requires an API key auth profile")
	}
	modelName := strings.TrimSpace(cfg.Model)
	if modelName == "" || strings.EqualFold(modelName, "auto") {
		models, err := listOpenAIModels(ctx, cfg)
		if err != nil {
			return ChatMessage{}, err
		}
		modelName = recommendedModel(cfg, models)
		if modelName == "" {
			return ChatMessage{}, errors.New("no suitable OpenAI model found")
		}
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	request := responsesRequest{
		Model:             modelName,
		Instructions:      responsesInstructions(messages),
		Input:             responsesInput(messages),
		Tools:             responsesTools(tools),
		ToolChoice:        "auto",
		ParallelToolCalls: false,
		Store:             false,
		Stream:            true,
	}
	if effort := reasoningEffortForRequest(cfg, modelName); effort != "" {
		request.Reasoning = &responsesReasoning{Effort: effort}
	}
	body, err := json.Marshal(request)
	if err != nil {
		return ChatMessage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.OpenAIBaseURL, "/")+"/responses", bytes.NewReader(body))
	if err != nil {
		return ChatMessage{}, err
	}
	if err := setOpenAIAuthHeaders(req, auth); err != nil {
		return ChatMessage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ChatMessage{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ChatMessage{}, err
	}
	if resp.StatusCode >= 300 {
		var out responsesResponse
		_ = json.Unmarshal(data, &out)
		if out.Error != nil && out.Error.Message != "" {
			return ChatMessage{}, fmt.Errorf("openai responses status %d: %s", resp.StatusCode, out.Error.Message)
		}
		return ChatMessage{}, fmt.Errorf("openai responses status %d: %s", resp.StatusCode, string(data))
	}
	out, err := parseResponsesStream(data)
	if err != nil {
		return ChatMessage{}, err
	}
	if out.Error != nil && out.Error.Message != "" {
		return ChatMessage{}, errors.New(out.Error.Message)
	}
	msg := chatMessageFromResponses(out)
	if msg.Content == "" && len(msg.ToolCalls) == 0 {
		return ChatMessage{}, errors.New("openai responses returned no output")
	}
	return msg, nil
}

func callOpenAI(ctx context.Context, cfg Config, messages []ChatMessage, tools []ToolSchema) (ChatMessage, error) {
	auth, err := resolveAuth(ctx, cfg)
	if err != nil {
		return ChatMessage{}, err
	}
	if auth.Provider == providerOpenAIChatGPT && auth.APIKey == "" {
		return ChatMessage{}, errors.New("ChatGPT OAuth profiles use the Responses backend; call the openai-chatgpt provider through callModel")
	}
	modelName := strings.TrimSpace(cfg.Model)
	if modelName == "" || strings.EqualFold(modelName, "auto") {
		models, err := listOpenAIModels(ctx, cfg)
		if err != nil {
			return ChatMessage{}, err
		}
		modelName = recommendedModel(cfg, models)
		if modelName == "" {
			return ChatMessage{}, errors.New("no suitable OpenAI model found")
		}
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	request := OpenAIChatRequest{
		Model:    modelName,
		Messages: openAIMessages(messages),
		Tools:    tools,
	}
	if effort := reasoningEffortForRequest(cfg, modelName); effort != "" {
		request.ReasoningEffort = effort
	}
	body, err := json.Marshal(request)
	if err != nil {
		return ChatMessage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.OpenAIBaseURL, "/")+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return ChatMessage{}, err
	}
	if err := setOpenAIAuthHeaders(req, auth); err != nil {
		return ChatMessage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ChatMessage{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ChatMessage{}, err
	}
	var out OpenAIChatResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return ChatMessage{}, err
	}
	if resp.StatusCode >= 300 {
		if out.Error != nil && out.Error.Message != "" {
			return ChatMessage{}, fmt.Errorf("openai status %d: %s", resp.StatusCode, out.Error.Message)
		}
		return ChatMessage{}, fmt.Errorf("openai status %d: %s", resp.StatusCode, string(data))
	}
	if out.Error != nil && out.Error.Message != "" {
		return ChatMessage{}, errors.New(out.Error.Message)
	}
	if len(out.Choices) == 0 {
		return ChatMessage{}, errors.New("openai returned no choices")
	}
	msg := out.Choices[0].Message
	for i := range msg.ToolCalls {
		if msg.ToolCalls[i].Type == "" {
			msg.ToolCalls[i].Type = "function"
		}
	}
	return msg, nil
}

func callChatGPTCodexResponses(ctx context.Context, cfg Config, messages []ChatMessage, tools []ToolSchema) (ChatMessage, error) {
	auth, err := resolveAuth(ctx, cfg)
	if err != nil {
		return ChatMessage{}, err
	}
	if auth.BearerToken == "" {
		return callOpenAI(ctx, cfg, messages, tools)
	}
	modelName := strings.TrimSpace(cfg.Model)
	// An explicit model can still respond if its catalog is unavailable.
	models, catalogErr := listChatGPTModels(ctx, cfg, auth)
	if modelName == "" || strings.EqualFold(modelName, "auto") {
		if catalogErr != nil {
			return ChatMessage{}, fmt.Errorf("automatic model selection failed: %w. Set an explicit model in config.yaml to continue", catalogErr)
		}
		modelName = recommendedChatGPTModel(cfg, chatGPTModelNames(models))
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	request := responsesRequest{
		Model:             modelName,
		Instructions:      responsesInstructions(messages),
		Input:             responsesInput(messages),
		Tools:             responsesTools(tools),
		ToolChoice:        "auto",
		ParallelToolCalls: false,
		Store:             false,
		Stream:            true,
	}
	if effort := chatGPTReasoningEffort(cfg, modelName, models); effort != "" {
		request.Reasoning = &responsesReasoning{Effort: effort}
	}
	body, err := json.Marshal(request)
	if err != nil {
		return ChatMessage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.ChatGPTCodexBaseURL, "/")+"/responses", bytes.NewReader(body))
	if err != nil {
		return ChatMessage{}, err
	}
	req.Header.Set("Authorization", "Bearer "+auth.BearerToken)
	if auth.AccountID != "" {
		req.Header.Set("ChatGPT-Account-Id", auth.AccountID)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ChatMessage{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ChatMessage{}, err
	}
	if resp.StatusCode >= 300 {
		var out responsesResponse
		_ = json.Unmarshal(data, &out)
		if out.Error != nil && out.Error.Message != "" {
			return ChatMessage{}, fmt.Errorf("chatgpt responses status %d: %s", resp.StatusCode, out.Error.Message)
		}
		return ChatMessage{}, fmt.Errorf("chatgpt responses status %d: %s", resp.StatusCode, string(data))
	}
	out, err := parseResponsesStream(data)
	if err != nil {
		return ChatMessage{}, err
	}
	if out.Error != nil && out.Error.Message != "" {
		return ChatMessage{}, errors.New(out.Error.Message)
	}
	msg := chatMessageFromResponses(out)
	if msg.Content == "" && len(msg.ToolCalls) == 0 {
		return ChatMessage{}, errors.New("chatgpt responses returned no output")
	}
	return msg, nil
}

func responsesInstructions(messages []ChatMessage) string {
	var parts []string
	for _, msg := range messages {
		if msg.Role == "system" && strings.TrimSpace(msg.Content) != "" {
			parts = append(parts, msg.Content)
		}
	}
	return strings.Join(parts, "\n\n")
}

func responsesInput(messages []ChatMessage) []responsesInputItem {
	messages, _ = repairUnansweredToolCalls(messages)
	out := make([]responsesInputItem, 0, len(messages))
	pendingToolCalls := map[string]bool{}
	for _, msg := range messages {
		switch msg.Role {
		case "system":
			continue
		case "tool":
			if msg.ToolCallID == "" || !pendingToolCalls[msg.ToolCallID] {
				out = append(out, responsesMessageItem("user", "Prior tool result from "+msg.ToolName+": "+msg.Content))
				continue
			}
			delete(pendingToolCalls, msg.ToolCallID)
			out = append(out, responsesInputItem{Type: "function_call_output", CallID: msg.ToolCallID, Output: stringPtr(msg.Content)})
		case "assistant":
			if strings.TrimSpace(msg.Content) != "" {
				out = append(out, responsesMessageItem("assistant", msg.Content))
			}
			for _, call := range msg.ToolCalls {
				if strings.TrimSpace(call.ID) == "" {
					continue
				}
				args := strings.TrimSpace(string(call.Function.Arguments))
				if args == "" {
					args = "{}"
				}
				out = append(out, responsesInputItem{
					Type:      "function_call",
					CallID:    call.ID,
					Name:      call.Function.Name,
					Arguments: args,
				})
				pendingToolCalls[call.ID] = true
			}
		default:
			out = append(out, responsesMessageItem(msg.Role, msg.Content))
			pendingToolCalls = map[string]bool{}
		}
	}
	return out
}

func stringPtr(value string) *string {
	return &value
}

func responsesMessageItem(role, text string) responsesInputItem {
	contentType := "input_text"
	if role == "assistant" {
		contentType = "output_text"
	}
	return responsesInputItem{
		Type: "message",
		Role: role,
		Content: []responsesContentPart{{
			Type: contentType,
			Text: text,
		}},
	}
}

func responsesTools(tools []ToolSchema) []responsesTool {
	if len(tools) == 0 {
		return nil
	}
	out := make([]responsesTool, 0, len(tools))
	for _, tool := range tools {
		params := tool.Function.Parameters
		properties, _ := params["properties"].(map[string]any)
		required, _ := params["required"].([]string)
		out = append(out, responsesTool{
			Type:        "function",
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			Parameters:  params,
			Strict:      len(required) == len(properties),
		})
	}
	return out
}

func parseResponsesStream(data []byte) (responsesResponse, error) {
	var out responsesResponse
	var textDeltas []string
	var reasoningDeltas []string
	scanner := bufio.NewScanner(bytes.NewReader(data))
	scanner.Buffer(make([]byte, 0, 64*1024), 10*1024*1024)
	var eventLines []string
	flush := func() error {
		if len(eventLines) == 0 {
			return nil
		}
		raw := strings.Join(eventLines, "\n")
		eventLines = nil
		if strings.TrimSpace(raw) == "[DONE]" {
			return nil
		}
		var event responsesStreamEvent
		if err := json.Unmarshal([]byte(raw), &event); err != nil {
			return err
		}
		if event.Error != nil {
			out.Error = event.Error
			return nil
		}
		switch event.Type {
		case "response.output_item.done":
			if event.Item != nil {
				out.Output = append(out.Output, *event.Item)
			}
		case "response.completed":
			if event.Response != nil && len(event.Response.Output) > 0 {
				out.Output = event.Response.Output
			}
			if event.Response != nil && event.Response.Error != nil {
				out.Error = event.Response.Error
			}
		case "response.output_text.delta":
			if event.Delta != "" {
				textDeltas = append(textDeltas, event.Delta)
			}
		case "response.reasoning_summary_text.delta":
			if event.Delta != "" {
				reasoningDeltas = append(reasoningDeltas, event.Delta)
			}
		}
		return nil
	}
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			if err := flush(); err != nil {
				return out, err
			}
			continue
		}
		if strings.HasPrefix(line, "data:") {
			eventLines = append(eventLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	if err := scanner.Err(); err != nil {
		return out, err
	}
	if err := flush(); err != nil {
		return out, err
	}
	if len(out.Output) == 0 && len(textDeltas) > 0 {
		out.Output = append(out.Output, responsesOutputItem{
			Type: "message",
			Role: "assistant",
			Content: []responsesContentPart{{
				Type: "output_text",
				Text: strings.Join(textDeltas, ""),
			}},
		})
	}
	if len(reasoningDeltas) > 0 && !hasResponsesOutputType(out.Output, "reasoning") {
		out.Output = append(out.Output, responsesOutputItem{
			Type: "reasoning",
			Summary: []responsesContentPart{{
				Type: "summary_text",
				Text: strings.Join(reasoningDeltas, ""),
			}},
		})
	}
	return out, nil
}

func hasResponsesOutputType(items []responsesOutputItem, itemType string) bool {
	for _, item := range items {
		if item.Type == itemType {
			return true
		}
	}
	return false
}

func chatMessageFromResponses(out responsesResponse) ChatMessage {
	msg := ChatMessage{Role: "assistant"}
	var textParts []string
	var reasoningParts []string
	for _, item := range out.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				if part.Text != "" {
					textParts = append(textParts, part.Text)
				}
			}
		case "reasoning":
			reasoningParts = append(reasoningParts, textFromContentParts(item.Summary)...)
			reasoningParts = append(reasoningParts, textFromContentParts(item.Content)...)
		case "function_call":
			args := strings.TrimSpace(item.Arguments)
			if args == "" {
				args = "{}"
			}
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID:   item.CallID,
				Type: "function",
				Function: ToolFunction{
					Name:      item.Name,
					Arguments: json.RawMessage(args),
				},
			})
		}
	}
	msg.Content = strings.Join(textParts, "\n")
	if reasoning := strings.TrimSpace(strings.Join(reasoningParts, "\n")); reasoning != "" {
		msg.ReasoningSummary = json.RawMessage(strconv.Quote(reasoning))
	}
	return msg
}

func reasoningTextFromMessage(msg ChatMessage) string {
	parts := []string{
		rawTextValue(msg.Thinking),
		rawTextValue(msg.ReasoningSummary),
		rawTextValue(msg.Reasoning),
	}
	var out []string
	for _, part := range parts {
		if strings.TrimSpace(part) != "" {
			out = append(out, strings.TrimSpace(part))
		}
	}
	return strings.Join(out, "\n")
}

func clearReasoningMetadata(msg ChatMessage) ChatMessage {
	msg.Thinking = nil
	msg.Reasoning = nil
	msg.ReasoningSummary = nil
	return msg
}

func rawTextValue(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return text
	}
	var parts []string
	collectRawText(raw, &parts)
	return strings.Join(parts, "\n")
}

func collectRawText(raw json.RawMessage, out *[]string) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return
	}
	collectTextValue(value, out)
}

func collectTextValue(value any, out *[]string) {
	switch value := value.(type) {
	case string:
		if strings.TrimSpace(value) != "" {
			*out = append(*out, value)
		}
	case []any:
		for _, item := range value {
			collectTextValue(item, out)
		}
	case map[string]any:
		for _, key := range []string{"text", "summary_text", "content"} {
			if nested, ok := value[key]; ok {
				collectTextValue(nested, out)
			}
		}
		for _, key := range []string{"summary", "reasoning", "thinking"} {
			if nested, ok := value[key]; ok {
				collectTextValue(nested, out)
			}
		}
	}
}

func textFromContentParts(parts []responsesContentPart) []string {
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		if strings.TrimSpace(part.Text) != "" {
			out = append(out, part.Text)
		}
	}
	return out
}

func configuredReasoningEffort(cfg Config) string {
	level := strings.ToLower(strings.TrimSpace(cfg.ReasoningLevel))
	if level == "" {
		return "medium"
	}
	return level
}

func reasoningEffortForRequest(cfg Config, modelName string) string {
	level := configuredReasoningEffort(cfg)
	if !supportsReasoningEffort(modelName) {
		return ""
	}
	if level == "none" && !supportsNoReasoningEffort(modelName) {
		return ""
	}
	if level == "xhigh" && !supportsXHighReasoningEffort(modelName) {
		return "high"
	}
	if strings.EqualFold(modelName, "gpt-5-pro") {
		return "high"
	}
	return level
}

func supportsReasoningEffort(modelName string) bool {
	id := strings.ToLower(strings.TrimSpace(modelName))
	return strings.HasPrefix(id, "gpt-5") || strings.HasPrefix(id, "o") || strings.Contains(id, "codex")
}

func supportsNoReasoningEffort(modelName string) bool {
	id := strings.ToLower(strings.TrimSpace(modelName))
	return strings.HasPrefix(id, "gpt-5.1") ||
		strings.HasPrefix(id, "gpt-5.2") ||
		strings.HasPrefix(id, "gpt-5.4") ||
		strings.HasPrefix(id, "gpt-5.5")
}

func supportsXHighReasoningEffort(modelName string) bool {
	id := strings.ToLower(strings.TrimSpace(modelName))
	return strings.Contains(id, "gpt-5.1-codex-max") ||
		strings.HasPrefix(id, "gpt-5.2") ||
		strings.HasPrefix(id, "gpt-5.4") ||
		strings.HasPrefix(id, "gpt-5.5")
}

func setOpenAIAuthHeaders(req *http.Request, auth resolvedAuth) error {
	if auth.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+auth.APIKey)
		return nil
	}
	if auth.BearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+auth.BearerToken)
		if auth.AccountID != "" {
			req.Header.Set("ChatGPT-Account-ID", auth.AccountID)
		}
		return nil
	}
	return errors.New("no OpenAI credential available")
}

func openAIMessages(messages []ChatMessage) []OpenAIChatMessage {
	messages, _ = repairUnansweredToolCalls(messages)
	out := make([]OpenAIChatMessage, 0, len(messages))
	pendingToolCalls := map[string]bool{}
	for _, msg := range messages {
		if msg.Role == "tool" && (msg.ToolCallID == "" || !pendingToolCalls[msg.ToolCallID]) {
			out = append(out, OpenAIChatMessage{
				Role:    "user",
				Content: "Prior tool result from " + msg.ToolName + ": " + msg.Content,
			})
			continue
		} else if msg.Role == "tool" {
			delete(pendingToolCalls, msg.ToolCallID)
		}
		if msg.Role == "assistant" && hasToolCallWithoutID(msg.ToolCalls) {
			pendingToolCalls = map[string]bool{}
			out = append(out, OpenAIChatMessage{
				Role:    "assistant",
				Content: formatMessageForSummary(msg),
			})
			continue
		}
		if msg.Role != "tool" {
			pendingToolCalls = map[string]bool{}
		}
		converted := OpenAIChatMessage{
			Role:       msg.Role,
			Content:    msg.Content,
			ToolCalls:  openAIToolCalls(msg.ToolCalls),
			ToolCallID: msg.ToolCallID,
		}
		out = append(out, converted)
		if msg.Role == "assistant" {
			for _, call := range converted.ToolCalls {
				if call.ID != "" {
					pendingToolCalls[call.ID] = true
				}
			}
		}
	}
	return out
}

func hasToolCallWithoutID(calls []ToolCall) bool {
	for _, call := range calls {
		if strings.TrimSpace(call.ID) == "" {
			return true
		}
	}
	return false
}

func openAIToolCalls(calls []ToolCall) []ToolCall {
	if len(calls) == 0 {
		return nil
	}
	converted := make([]ToolCall, len(calls))
	for i, call := range calls {
		converted[i] = call
		if converted[i].Type == "" {
			converted[i].Type = "function"
		}
		args := strings.TrimSpace(string(converted[i].Function.Arguments))
		if args != "" && !strings.HasPrefix(args, "\"") {
			encoded, err := json.Marshal(args)
			if err == nil {
				converted[i].Function.Arguments = encoded
			}
		}
	}
	return converted
}

func callOllama(ctx context.Context, cfg Config, messages []ChatMessage, tools []ToolSchema) (ChatMessage, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	body, err := json.Marshal(OllamaRequest{
		Model:    cfg.Model,
		Stream:   false,
		Think:    ollamaThinkingEnabled(cfg),
		Messages: messages,
		Tools:    tools,
	})
	if err != nil {
		return ChatMessage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.OllamaURL, "/")+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return ChatMessage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ChatMessage{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ChatMessage{}, err
	}
	if resp.StatusCode >= 300 {
		return ChatMessage{}, fmt.Errorf("ollama status %d: %s", resp.StatusCode, string(data))
	}
	var out OllamaResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return ChatMessage{}, err
	}
	if out.Error != "" {
		return ChatMessage{}, errors.New(out.Error)
	}
	return out.Message, nil
}

func ollamaThinkingEnabled(cfg Config) bool {
	level := strings.ToLower(strings.TrimSpace(cfg.ReasoningLevel))
	return level != "" && level != "none"
}

func listModelsCmd(ctx context.Context, cfg Config, runID int, all bool) tea.Cmd {
	return func() tea.Msg {
		models, recommended, total, err := listProviderModels(ctx, cfg, all)
		if err != nil {
			return errMsg{runID: runID, err: err}
		}
		return modelsMsg{runID: runID, models: models, recommended: recommended, total: total, all: all}
	}
}

func chatGPTLoginCmd(ctx context.Context, cfg Config, login oauthLogin, runID int) tea.Cmd {
	return func() tea.Msg {
		text, err := completeChatGPTLogin(ctx, cfg, login)
		return authMsg{runID: runID, text: text, err: err}
	}
}

func listProviderModels(ctx context.Context, cfg Config, all bool) ([]string, string, int, error) {
	var models []string
	var recommended string
	var err error
	switch strings.ToLower(strings.TrimSpace(cfg.Provider)) {
	case "ollama":
		models, err := listModelsFromCLI(ctx)
		if err != nil {
			models, err = listModelsFromAPI(ctx, cfg)
		}
		if err != nil {
			return nil, "", 0, err
		}
		sort.Strings(models)
		total := len(models)
		if !all {
			models = curateModelChoices(cfg, models, firstModel(models), 15)
		}
		return models, firstModel(models), total, nil
	case providerOpenAIChatGPT:
		auth, authErr := resolveAuth(ctx, cfg)
		if authErr != nil {
			return nil, "", 0, authErr
		}
		if auth.BearerToken != "" {
			var catalog []chatGPTModel
			catalog, err = listChatGPTModels(ctx, cfg, auth)
			models = chatGPTModelNames(catalog)
			recommended = recommendedChatGPTModel(cfg, models)
		} else {
			models, err = listOpenAIModelsWithAuth(ctx, cfg, auth)
			recommended = recommendedModel(cfg, models)
		}
	case "", providerOpenAI, providerOpenAICompat:
		models, err = listOpenAIModels(ctx, cfg)
		recommended = recommendedModel(cfg, models)
	default:
		return nil, "", 0, errors.New("unknown provider: " + cfg.Provider)
	}
	if err != nil {
		return nil, "", 0, err
	}
	ordered := orderOpenAIModels(cfg, models, recommended)
	total := len(ordered)
	if !all {
		ordered = curateModelChoices(cfg, ordered, recommended, 15)
	}
	return ordered, recommended, total, nil
}

func listModelsFromCLI(ctx context.Context) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "ollama", "list")
	out, err := cmd.Output()
	if err != nil {
		return nil, err
	}
	var models []string
	for i, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || i == 0 {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) > 0 {
			models = append(models, fields[0])
		}
	}
	if len(models) == 0 {
		return nil, errors.New("ollama list returned no models")
	}
	return models, nil
}

func listModelsFromAPI(ctx context.Context, cfg Config) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(cfg.OllamaURL, "/")+"/api/tags", nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("ollama tags status %d: %s", resp.StatusCode, string(data))
	}
	var tags OllamaTagsResponse
	if err := json.Unmarshal(data, &tags); err != nil {
		return nil, err
	}
	var models []string
	for _, model := range tags.Models {
		if model.Name != "" {
			models = append(models, model.Name)
		}
	}
	if len(models) == 0 {
		return nil, errors.New("Ollama returned no models")
	}
	return models, nil
}

func listOpenAIModels(ctx context.Context, cfg Config) ([]string, error) {
	auth, err := resolveAuth(ctx, cfg)
	if err != nil {
		return nil, err
	}
	return listOpenAIModelsWithAuth(ctx, cfg, auth)
}

func listOpenAIModelsWithAuth(ctx context.Context, cfg Config, auth resolvedAuth) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(cfg.OpenAIBaseURL, "/")+"/models", nil)
	if err != nil {
		return nil, err
	}
	if err := setOpenAIAuthHeaders(req, auth); err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		if msg := openAIErrorMessage(data); msg != "" {
			return nil, fmt.Errorf("openai models status %d: %s", resp.StatusCode, msg)
		}
		return nil, fmt.Errorf("openai models status %d: %s", resp.StatusCode, string(data))
	}
	var out OpenAIModelsResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var models []string
	for _, model := range out.Data {
		id := strings.TrimSpace(model.ID)
		if id == "" || seen[id] || !isUsefulCodingModel(id) {
			continue
		}
		seen[id] = true
		models = append(models, id)
	}
	if len(models) == 0 {
		return nil, errors.New("OpenAI returned no suitable chat models")
	}
	return models, nil
}

func openAIErrorMessage(data []byte) string {
	var raw struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(data, &raw); err != nil || len(raw.Error) == 0 {
		return ""
	}
	var text string
	if err := json.Unmarshal(raw.Error, &text); err == nil {
		return text
	}
	var obj struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(raw.Error, &obj); err == nil {
		return obj.Message
	}
	return ""
}

func orderOpenAIModels(cfg Config, models []string, recommended string) []string {
	seen := map[string]bool{}
	available := map[string]bool{}
	for _, model := range models {
		available[model] = true
	}
	var ordered []string
	add := func(model string) {
		if model == "" || seen[model] || !available[model] {
			return
		}
		seen[model] = true
		ordered = append(ordered, model)
	}
	add(recommended)
	for _, model := range cfg.PreferredModels {
		add(model)
	}
	rest := append([]string(nil), models...)
	sort.SliceStable(rest, func(i, j int) bool {
		return modelRank(rest[i]) < modelRank(rest[j])
	})
	for _, model := range rest {
		add(model)
	}
	return ordered
}

func curateModelChoices(cfg Config, models []string, recommended string, limit int) []string {
	if limit <= 0 || len(models) <= limit {
		return append([]string(nil), models...)
	}
	available := map[string]bool{}
	for _, model := range models {
		available[model] = true
	}
	seen := map[string]bool{}
	var curated []string
	add := func(model string) {
		if model == "" || seen[model] || !available[model] || len(curated) >= limit {
			return
		}
		seen[model] = true
		curated = append(curated, model)
	}
	add(cfg.Model)
	add(recommended)
	for _, model := range cfg.PreferredModels {
		add(model)
	}
	for _, model := range models {
		add(model)
	}
	return curated
}

func preferredModel(cfg Config, models []string) string {
	available := map[string]bool{}
	for _, model := range models {
		available[model] = true
	}
	if cfg.Fast {
		for _, model := range cfg.PreferredModels {
			if available[model] && isFastModel(model) {
				return model
			}
		}
	}
	for _, model := range cfg.PreferredModels {
		if available[model] {
			return model
		}
	}
	return ""
}

func recommendedModel(cfg Config, models []string) string {
	if model := preferredModel(cfg, models); model != "" {
		return model
	}
	best := ""
	bestRank := 1 << 30
	for _, model := range models {
		rank := modelRank(model)
		if cfg.Fast {
			rank = fastModelRank(model)
		}
		if rank < bestRank {
			best = model
			bestRank = rank
		}
	}
	return best
}

func fastModelRank(model string) int {
	id := strings.ToLower(model)
	switch {
	case strings.Contains(id, "nano"):
		return 0
	case strings.Contains(id, "mini"):
		return 1
	default:
		return 10 + modelRank(model)
	}
}

func isFastModel(model string) bool {
	id := strings.ToLower(model)
	return strings.Contains(id, "mini") || strings.Contains(id, "nano")
}

func modelRank(model string) int {
	id := strings.ToLower(model)
	switch {
	case strings.Contains(id, "codex"):
		return 0
	case strings.HasPrefix(id, "gpt-5.5"):
		return 1
	case strings.HasPrefix(id, "gpt-5.4"):
		return 2
	case strings.HasPrefix(id, "gpt-5."):
		return 3
	case strings.HasPrefix(id, "gpt-5"):
		return 4
	case strings.HasPrefix(id, "gpt-4.1"):
		return 5
	case strings.HasPrefix(id, "gpt-4o"):
		return 6
	case strings.HasPrefix(id, "o"):
		return 7
	case strings.HasPrefix(id, "gpt-"):
		return 8
	default:
		return 100
	}
}

func isUsefulCodingModel(model string) bool {
	id := strings.ToLower(model)
	if !strings.HasPrefix(id, "gpt-") && !strings.HasPrefix(id, "o") && !strings.Contains(id, "codex") && !strings.HasPrefix(id, "chat-latest") {
		return false
	}
	excluded := []string{
		"audio",
		"tts",
		"transcribe",
		"whisper",
		"image",
		"realtime",
		"embedding",
		"moderation",
		"search",
		"computer-use",
		"vision",
		"dall-e",
		"sora",
	}
	for _, term := range excluded {
		if strings.Contains(id, term) {
			return false
		}
	}
	return true
}

func firstModel(models []string) string {
	if len(models) == 0 {
		return ""
	}
	return models[0]
}

func providerName(cfg Config) string {
	provider := strings.TrimSpace(cfg.Provider)
	if provider == "" {
		return providerOpenAI
	}
	return provider
}

func (m model) beginTool(req toolRequest) (tea.Model, tea.Cmd) {
	m, runID, ctx := m.beginRun(&req)
	done := make(chan struct{})
	m.toolDone = done
	return m, tea.Batch(runToolCmd(ctx, m.root, req, runID, done), workingTickCmd(runID))
}

func runToolCmd(ctx context.Context, root string, req toolRequest, runID int, done chan<- struct{}) tea.Cmd {
	return func() tea.Msg {
		defer close(done)
		result, err := runTool(ctx, root, req)
		if err != nil {
			if result != "" {
				result = "error: " + err.Error() + "\n" + result
			} else {
				result = "error: " + err.Error()
			}
		}
		result = truncateToolResult(result)
		return toolResultMsg{runID: runID, req: req, result: result}
	}
}

func runTool(ctx context.Context, root string, req toolRequest) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	switch req.Name {
	case "read":
		if _, search := req.Args["pattern"]; search || req.Args["list_files"] == "true" {
			return searchWorkspace(ctx, root, req.Args["path"], req.Args["pattern"])
		}
		data, err := os.ReadFile(filepath.Join(root, req.Args["path"]))
		if err != nil {
			return "", err
		}
		return string(data), nil
	case "write":
		path := filepath.Join(root, req.Args["path"])
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			return "", err
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if err := os.WriteFile(path, []byte(req.Args["content"]), 0644); err != nil {
			return "", err
		}
		return "wrote " + req.Args["path"], nil
	case "edit":
		path := filepath.Join(root, req.Args["path"])
		data, err := os.ReadFile(path)
		if err != nil {
			return "", err
		}
		oldText := req.Args["old"]
		newText := req.Args["new"]
		current := string(data)
		if oldText == "" {
			return "", errors.New("old text is empty")
		}
		if !strings.Contains(current, oldText) {
			return "", errors.New("old text not found")
		}
		updated := strings.Replace(current, oldText, newText, 1)
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if err := os.WriteFile(path, []byte(updated), 0644); err != nil {
			return "", err
		}
		return "edited " + req.Args["path"], nil
	case "bash":
		return runBash(ctx, root, req)
	default:
		return "", errors.New("unknown tool: " + req.Name)
	}
}

func toolSchemas() []ToolSchema {
	stringProp := func(desc string) map[string]any {
		return map[string]any{"type": "string", "description": desc}
	}
	object := func(props map[string]any, required []string) map[string]any {
		return map[string]any{
			"type":                 "object",
			"properties":           props,
			"required":             required,
			"additionalProperties": false,
		}
	}
	return []ToolSchema{
		{Type: "function", Function: ToolFunctionSpec{
			Name:        "read",
			Description: `Read a UTF-8 file or inspect the workspace. Prefer this tool to bash for basic rg searches and rg --files. For example, {"path":"src","pattern":"TODO"} recursively finds lines containing the literal text. Use {"path":".","list_files":true} to find files.`,
			Parameters: object(map[string]any{
				"path":       stringProp("Workspace-relative file or directory. Use . for the workspace root."),
				"pattern":    stringProp("Optional case-sensitive literal text to find. Omit to read a file or list files."),
				"list_files": map[string]any{"type": "boolean", "description": "Recursively list files instead of reading or searching their contents."},
			}, []string{"path"}),
		}},
		{Type: "function", Function: ToolFunctionSpec{
			Name:        "write",
			Description: "Create or replace a UTF-8 text file under the workspace root.",
			Parameters: object(map[string]any{
				"path":    stringProp("Relative file path to write."),
				"content": stringProp("Complete file content."),
			}, []string{"path", "content"}),
		}},
		{Type: "function", Function: ToolFunctionSpec{
			Name:        "edit",
			Description: "Replace the first exact occurrence of old text with new text in a file under the workspace root.",
			Parameters: object(map[string]any{
				"path": stringProp("Relative file path to edit."),
				"old":  stringProp("Exact text to replace."),
				"new":  stringProp("Replacement text."),
			}, []string{"path", "old", "new"}),
		}},
		{Type: "function", Function: ToolFunctionSpec{
			Name:        "bash",
			Description: "Run a shell command from the workspace root.",
			Parameters: object(map[string]any{
				"command": stringProp("Command to run with bash -lc."),
				"timeout": stringProp("Optional execution timeout as a duration, e.g. 30s or 5m. Subject to the configured maximum and any active goal deadline."),
			}, []string{"command"}),
		}},
	}
}
