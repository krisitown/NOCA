// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package harnesscli

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"github.com/NVIDIA/NOCA/internal/mcpbroker"
	"github.com/NVIDIA/NOCA/internal/openshell"
	"github.com/NVIDIA/NOCA/internal/sandboxcfg"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
)

const (
	DefaultRunsDir = "/app/.noca_runs"
	noTTYFlag      = "--no-tty"
	pythonBinary   = "python3"
	sandboxCommand = "sandbox"
	taskIDFlag     = "--task-id"
	timeoutFlag    = "--timeout"
)

var activeStates = map[string]struct{}{
	"starting":          {},
	"running":           {},
	"awaiting_feedback": {},
	"paused":            {},
	"interrupted":       {},
}

type Runner interface {
	Run(context.Context, ...string) (openshell.Result, error)
}

type Client struct {
	Runtime        Runner
	AgentRuntime   string
	ModelProfiles  map[string]string
	ModelOverrides sandboxcfg.ModelOverrides
	ApproveTools   bool
	Unattended     bool
	MCPBroker      *mcpbroker.Client
	// Capabilities are scoped to this client's sandbox targets, not package versions.
	nativeMCPSupport *sync.Map
}

var nativeCacheInitMu sync.Mutex

func (c *Client) nativeCapabilityCache() *sync.Map {
	// Some callers copy Client values. Keep the concurrent cache behind a pointer
	// and guard its lazy initialization instead of embedding a non-copyable lock.
	nativeCacheInitMu.Lock()
	defer nativeCacheInitMu.Unlock()
	if c.nativeMCPSupport == nil {
		c.nativeMCPSupport = &sync.Map{}
	}
	return c.nativeMCPSupport
}

type TaskSummary struct {
	TaskID        string `json:"task_id"`
	State         string `json:"state"`
	OriginalQuery string `json:"original_query"`
}

type LiteRequest struct {
	Service string
	Method  string
	Path    string
	JSON    string
	Params  []string
	// Timeout is the response wait in seconds; zero uses the agent default.
	Timeout int
}

type LiteSessionStartOptions struct {
	SessionID string
	Force     bool
}

type LiteSessionTerminateOptions struct {
	Status string
}

type LiteSessionStatusOptions struct {
	SessionID string
	Limit     int
}

type listResponse struct {
	Tasks []map[string]any `json:"tasks"`
}

type statusResponse struct {
	TaskID string `json:"task_id"`
	State  string `json:"state"`
}

func (c *Client) Start(ctx context.Context, target, taskID, query, runsDir string) error {
	if c.ApproveTools {
		if c.AgentRuntime == sandboxpkg.RuntimeCodex {
			return fmt.Errorf("--approve-tools cannot be used with a Codex sandbox: Codex runs without approval prompts by default")
		}
		if c.AgentRuntime != sandboxpkg.RuntimeNative {
			return fmt.Errorf("--approve-tools requires the native agent runtime")
		}
	}
	if c.Unattended && c.AgentRuntime != sandboxpkg.RuntimeNative {
		return fmt.Errorf("--unattended requires the native agent runtime")
	}
	if err := c.validateRuntime(); err != nil {
		return err
	}
	return c.nativeStart(ctx, target, taskID, query, runsDir)
}

func (c *Client) Pause(ctx context.Context, target, taskID, runsDir string) error {
	_, err := c.execHarness(ctx, target, 30, runsDir, "pause", taskIDFlag, taskID)
	return err
}

func (c *Client) Stop(ctx context.Context, target, taskID, runsDir string) error {
	_, err := c.execHarness(ctx, target, 30, runsDir, "stop", taskIDFlag, taskID)
	if err == nil {
		err = c.nativeWaitStopped(ctx, target, taskID, runsDir)
	}
	return err
}

func (c *Client) Inject(ctx context.Context, target, taskID, message, runsDir string) error {
	_, err := c.execHarness(ctx, target, 30, runsDir, "inject", taskIDFlag, taskID, "--message", message)
	return err
}

func (c *Client) Respond(ctx context.Context, target, taskID, requestID, message, runsDir string) error {
	_, err := c.execHarness(ctx, target, 30, runsDir, "respond", taskIDFlag, taskID, "--request-id", requestID, "--message", message)
	return err
}

func (c *Client) Destroy(ctx context.Context, target, taskID, runsDir string) error {
	_, err := c.execHarness(ctx, target, 30, runsDir, "destroy", taskIDFlag, taskID)
	return err
}

func (c *Client) List(ctx context.Context, target, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "list")
}

func (c *Client) Status(ctx context.Context, target, taskID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "status", taskIDFlag, taskID)
}

func (c *Client) Result(ctx context.Context, target, taskID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "result", taskIDFlag, taskID)
}

func (c *Client) Events(ctx context.Context, target, taskID string, limit int, runsDir string) (json.RawMessage, error) {
	return c.nativeEvents(ctx, target, taskID, limit, runsDir, nil)
}

// EventsAfter returns events strictly after the cursor in ascending sequence order.
// A positive limit selects the first matching events; zero returns all matches.
func (c *Client) EventsAfter(ctx context.Context, target, taskID string, after, limit int, runsDir string) (json.RawMessage, error) {
	if after < 0 {
		return nil, fmt.Errorf("event cursor must be a non-negative integer")
	}
	if limit < 0 {
		return nil, fmt.Errorf("event limit must be non-negative")
	}
	return c.nativeEvents(ctx, target, taskID, limit, runsDir, &after)
}

func (c *Client) Logs(ctx context.Context, target, taskID, runsDir, agentRuntime string, limit int) (string, error) {
	raw, err := c.nativeEvents(ctx, target, taskID, limit, runsDir, nil)
	return string(raw), err
}

func (c *Client) LiteRequest(ctx context.Context, target string, req LiteRequest) (json.RawMessage, error) {
	req.Method = strings.ToUpper(strings.TrimSpace(req.Method))
	req.Service = strings.TrimSpace(req.Service)
	req.Path = strings.TrimSpace(req.Path)
	if err := ValidateLiteRequest(req); err != nil {
		return nil, err
	}
	args := []string{"--service", req.Service, "--method", req.Method, "--path", req.Path}
	if strings.TrimSpace(req.JSON) != "" {
		args = append(args, "--json", req.JSON)
	}
	for _, param := range req.Params {
		args = append(args, "--param", param)
	}
	timeout := liteDefaultTimeout
	if req.Timeout > 0 {
		args = append(args, "--timeout", strconv.Itoa(req.Timeout))
		timeout = req.Timeout
	}
	return c.nativeLite(ctx, target, timeout+liteExecMargin, append([]string{"lite-request"}, args...)...)
}

func (c *Client) LiteView(ctx context.Context, target string) (json.RawMessage, error) {
	return c.nativeLite(ctx, target, liteDefaultTimeout+liteExecMargin, "lite-view")
}

func (c *Client) LiteSessionStart(ctx context.Context, target string, opts LiteSessionStartOptions) (json.RawMessage, error) {
	var args []string
	if sessionID := strings.TrimSpace(opts.SessionID); sessionID != "" {
		args = append(args, "--session-id", sessionID)
	}
	if opts.Force {
		args = append(args, "--force")
	}
	return c.nativeLite(ctx, target, 30, append([]string{"lite-start"}, args...)...)
}

func (c *Client) LiteSessionTerminate(ctx context.Context, target string, opts LiteSessionTerminateOptions) (json.RawMessage, error) {
	opts.Status = strings.TrimSpace(opts.Status)
	if err := ValidateLiteSessionTerminate(opts); err != nil {
		return nil, err
	}
	return c.nativeLite(ctx, target, 30, "lite-terminate", "--status", opts.Status)
}

func (c *Client) LiteSessionStatus(ctx context.Context, target string, opts LiteSessionStatusOptions) (json.RawMessage, error) {
	args := []string{"lite-status"}
	if sessionID := strings.TrimSpace(opts.SessionID); sessionID != "" {
		args = append(args, "--session-id", sessionID)
	}
	if opts.Limit > 0 {
		args = append(args, "--limit", strconv.Itoa(opts.Limit))
	}
	return c.nativeLite(ctx, target, 30, args...)
}

func (c *Client) ToolCatalog(ctx context.Context, target string, lite bool) (json.RawMessage, error) {
	if c.AgentRuntime == sandboxpkg.RuntimeCodex {
		result, err := c.nativeExec(ctx, target, 60, "", "tools")
		return json.RawMessage(result.Stdout), err
	}
	if c.AgentRuntime == sandboxpkg.RuntimeNative {
		if !lite {
			return nil, nativeUnsupported("tool catalog")
		}
		return c.nativeLite(ctx, target, 30, "lite-tools")
	}
	return nil, c.validateRuntime()
}

func (c *Client) FeedbackList(ctx context.Context, target, taskID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "feedback", "list", taskIDFlag, taskID)
}

func (c *Client) FeedbackShow(ctx context.Context, target, taskID, requestID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "feedback", "show", taskIDFlag, taskID, "--request-id", requestID)
}

func (c *Client) PlanList(ctx context.Context, target, taskID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "plan", "list", taskIDFlag, taskID)
}

func (c *Client) PlanShowLatest(ctx context.Context, target, taskID, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "plan", "show", taskIDFlag, taskID, "--latest")
}

func (c *Client) PlanShowVersion(ctx context.Context, target, taskID, version, runsDir string) (json.RawMessage, error) {
	return c.readHarnessJSON(ctx, target, runsDir, "plan", "show", taskIDFlag, taskID, "--version", version)
}

func (c *Client) ActiveTask(ctx context.Context, target, runsDir string) (*TaskSummary, error) {
	raw, err := c.List(ctx, target, runsDir)
	if err != nil {
		return nil, err
	}

	var payload listResponse
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil, fmt.Errorf("decode filtered task list: %w", err)
	}

	for _, task := range payload.Tasks {
		taskID, _ := task["task_id"].(string)
		state, _ := task["state"].(string)
		query, _ := task["original_query"].(string)
		reason, _ := task["reason"].(string)
		if isActiveTaskState(state, reason) {
			return &TaskSummary{
				TaskID:        taskID,
				State:         state,
				OriginalQuery: query,
			}, nil
		}
	}
	return nil, nil
}

func isActiveTaskState(state, reason string) bool {
	state = strings.ToLower(strings.TrimSpace(state))
	reason = strings.ToLower(strings.TrimSpace(reason))
	if state == "paused" && reason == "stopped" {
		return false
	}
	_, ok := activeStates[state]
	return ok
}

func (c *Client) rejectConflictingActiveTask(ctx context.Context, target, taskID, runsDir string) error {
	active, err := c.ActiveTask(ctx, target, runsDir)
	if err != nil {
		return err
	}
	if active == nil || active.TaskID == "" || active.TaskID == taskID {
		return nil
	}
	return fmt.Errorf("sandbox %s already has active task %s in state %s; stop, destroy, or resume that task before starting %s", target, active.TaskID, active.State, taskID)
}

func (c *Client) readHarnessJSON(ctx context.Context, target, runsDir string, harnessArgs ...string) (json.RawMessage, error) {
	result, err := c.execHarness(ctx, target, 30, runsDir, harnessArgs...)
	if err != nil {
		return nil, err
	}
	return json.RawMessage(strings.TrimSpace(result.Stdout)), nil
}

func (c *Client) execHarness(ctx context.Context, target string, timeoutSeconds int, runsDir string, harnessArgs ...string) (openshell.Result, error) {
	return c.nativeCommand(ctx, target, timeoutSeconds, runsDir, harnessArgs...)
}

func (c *Client) execShell(ctx context.Context, target string, timeoutSeconds int, command string) (openshell.Result, error) {
	return c.Runtime.Run(
		ctx,
		sandboxCommand, "exec",
		"-n", target,
		noTTYFlag,
		timeoutFlag, fmt.Sprintf("%d", timeoutSeconds),
		"--",
		"sh", "-lc", command,
	)
}

func ValidateLiteRequest(req LiteRequest) error {
	req.Method = strings.ToUpper(strings.TrimSpace(req.Method))
	req.Service = strings.TrimSpace(req.Service)
	req.Path = strings.TrimSpace(req.Path)
	switch req.Service {
	case "computer", "browser", "terminal":
	default:
		return fmt.Errorf("lite request --service must be one of computer, browser, or terminal")
	}
	switch req.Method {
	case "GET", "POST", "DELETE":
	case "":
		return fmt.Errorf("lite request --method is required")
	default:
		return fmt.Errorf("lite request --method must be GET, POST, or DELETE")
	}
	if req.Path == "" {
		return fmt.Errorf("lite request --path is required")
	}
	if !strings.HasPrefix(req.Path, "/") {
		return fmt.Errorf("lite request --path must start with /")
	}
	if req.Timeout < 0 || req.Timeout > 600 {
		return fmt.Errorf("lite request --timeout must be between 1 and 600 seconds")
	}
	if strings.TrimSpace(req.JSON) != "" && !json.Valid([]byte(req.JSON)) {
		return fmt.Errorf("lite request --json must be valid JSON")
	}
	for _, param := range req.Params {
		if !strings.Contains(param, "=") {
			return fmt.Errorf("lite request --param must use key=value")
		}
	}
	return nil
}

func ValidateLiteSessionTerminate(opts LiteSessionTerminateOptions) error {
	switch strings.TrimSpace(opts.Status) {
	case "succeeded", "failed", "interrupted":
	default:
		return fmt.Errorf("lite session terminate --status must be one of succeeded, failed, or interrupted")
	}
	return nil
}

func normalizeRunsDir(runsDir string) string {
	if strings.TrimSpace(runsDir) == "" {
		return DefaultRunsDir
	}
	return runsDir
}

func shellQuote(value string) string {
	return "'" + strings.ReplaceAll(value, "'", `'"'"'`) + "'"
}

// Both runtimes use noca-agent's SQLite schema and command envelope.
func (c *Client) validateRuntime() error {
	return sandboxpkg.ValidateRuntime(c.AgentRuntime)
}
