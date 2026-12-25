// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package harnesscli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/NVIDIA/NOCA/internal/openshell"
	"github.com/NVIDIA/NOCA/internal/sandboxcfg"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
)

var nativeTaskID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

type nativeError struct{ Code, Message string }

func (e *nativeError) Error() string { return "noca-agent: " + e.Code + ": " + e.Message }

func nativeUnsupported(command string) error {
	return fmt.Errorf("%s is not supported by noca-agent", command)
}

func nativeArgv(runsDir string) []string {
	return []string{"python3", "-m", "noca_agent", "--config", sandboxcfg.ConfigPath,
		"--mcp-registry", "/sandbox/.noca/mcp/servers.yaml", "--state-dir", normalizeRunsDir(runsDir)}
}

func (c *Client) nativeSupportsMCP(ctx context.Context, target string) (bool, error) {
	cache := c.nativeCapabilityCache()
	if supported, ok := cache.Load(target); ok {
		return supported.(bool), nil
	}
	// Help works without configuration, task state or model dependencies. Probe
	// the deployed module rather than guessing from an image tag or CLI version.
	result, err := c.Runtime.Run(ctx, "sandbox", "exec", "-n", target, noTTYFlag, timeoutFlag, "30", "--",
		"python3", "-m", "noca_agent", "--help")
	if err != nil {
		return false, fmt.Errorf("inspect deployed noca-agent capabilities: %w", err)
	}
	if result.ExitCode != 0 {
		return false, errors.New("could not inspect deployed noca-agent capabilities")
	}
	supported := slices.Contains(strings.Fields(result.Stdout), "--mcp-registry")
	if !supported {
		return false, errors.New("deployed noca-agent does not support --mcp-registry; recreate the sandbox with the current agent image")
	}
	cache.Store(target, true)
	return true, nil
}

func (c *Client) nativeAgentArgv(ctx context.Context, target, runsDir string) ([]string, error) {
	if err := c.validateRuntime(); err != nil {
		return nil, err
	}
	if c.AgentRuntime == sandboxpkg.RuntimeCodex {
		return []string{"python3", "/app/run_with_harness.py", "--config", sandboxcfg.ConfigPath, "--state-dir", normalizeRunsDir(runsDir)}, nil
	}
	_, err := c.nativeSupportsMCP(ctx, target)
	if err != nil {
		return nil, err
	}
	return nativeArgv(runsDir), nil
}

// CheckMCP checks one configured MCP server without creating a task or model request.
func (c *Client) CheckMCP(ctx context.Context, target, server string, timeout int) (json.RawMessage, error) {
	if c.AgentRuntime != sandboxpkg.RuntimeNative {
		return nil, fmt.Errorf("MCP connection checks require a native-agent sandbox")
	}
	_, err := c.nativeSupportsMCP(ctx, target)
	if err != nil {
		return nil, err
	}
	if c.MCPBroker != nil {
		if _, protected := c.MCPBroker.Servers[server]; protected {
			return c.protectedCheck(ctx, target, server, timeout)
		}
	}
	result, err := c.nativeExec(ctx, target, timeout, "", "mcp-check", "--server", server)
	if err != nil {
		return nil, err
	}
	return json.RawMessage(result.Stdout), nil
}

func (c *Client) nativeExec(ctx context.Context, target string, timeout int, runsDir string, args ...string) (openshell.Result, error) {
	agentArgv, err := c.nativeAgentArgv(ctx, target, runsDir)
	if err != nil {
		return openshell.Result{}, err
	}
	argv := []string{"sandbox", "exec", "-n", target, noTTYFlag, timeoutFlag, strconv.Itoa(timeout), "--",
		"sh", "-c", nativeEnvironmentPrefix + "exec \"$@\"", "noca-native"}
	argv = append(argv, agentArgv...)
	result, runErr := c.Runtime.Run(ctx, append(argv, args...)...)
	var envelope struct {
		OK    bool            `json:"ok"`
		Data  json.RawMessage `json:"data"`
		Error *nativeError    `json:"error"`
	}
	if err := json.Unmarshal([]byte(result.Stdout), &envelope); err != nil {
		if runErr != nil {
			return result, runErr
		}
		return result, fmt.Errorf("decode noca-agent response: %w", err)
	}
	if !envelope.OK {
		if envelope.Error != nil {
			return result, envelope.Error
		}
		return result, errors.New("noca-agent returned an unsuccessful response")
	}
	if runErr != nil {
		return result, runErr
	}
	result.Stdout = string(envelope.Data)
	return result, nil
}

func normalizeNativeTask(task map[string]any) {
	status, _ := task["status"].(string)
	state := status
	switch status {
	case "planning":
		state = "starting"
	case "pausing":
		state = "running"
	case "awaiting_input":
		state = "awaiting_feedback"
	case "succeeded":
		state = "completed"
	case "interrupted":
		task["reason"] = "execution interrupted; resume to reconcile unfinished work"
	}
	task["state"] = state
	task["original_query"] = task["query"]
}

func (c *Client) nativeCommand(ctx context.Context, target string, timeout int, runsDir string, args ...string) (openshell.Result, error) {
	if err := c.validateRuntime(); err != nil {
		return openshell.Result{}, err
	}
	command := args[0]
	if command == "stop" && c.MCPBroker != nil {
		if _, err := c.MCPBroker.Run(ctx, map[string]any{"op": "revoke", "target": target, "task": nativeFlagValue(args, taskIDFlag)}); err != nil {
			return openshell.Result{}, err
		}
	}
	if command == "destroy" || command == "plan" {
		return openshell.Result{}, nativeUnsupported(command)
	}
	result, err := c.nativeExec(ctx, target, timeout, runsDir, nativeCommandArgs(args)...)
	if err != nil {
		return result, err
	}
	var data map[string]any
	if err := decodeNativeJSON([]byte(result.Stdout), &data); err != nil || data == nil {
		return result, fmt.Errorf("invalid noca-agent %s data", command)
	}
	data, err = c.nativeCommandData(ctx, target, args, data)
	if err != nil {
		return result, err
	}
	encoded, err := json.Marshal(data)
	result.Stdout = string(encoded)
	return result, err
}

func (c *Client) nativeCommandData(ctx context.Context, target string, args []string, data map[string]any) (map[string]any, error) {
	switch args[0] {
	case "status", "result":
		if err := c.authoritativeMCP(ctx, target, nativeFlagValue(args, taskIDFlag), data); err != nil {
			return nil, err
		}
		normalizeNativeTask(data)
	case "list":
		tasks, ok := data["tasks"].([]any)
		if !ok {
			return nil, errors.New("invalid noca-agent task list")
		}
		for _, item := range tasks {
			task, ok := item.(map[string]any)
			if !ok {
				return nil, errors.New("invalid noca-agent task summary")
			}
			normalizeNativeTask(task)
		}
	case "feedback":
		return nativeFeedbackData(args, data)
	}
	return data, nil
}

func nativeCommandArgs(args []string) []string {
	argv := append([]string(nil), args...)
	switch args[0] {
	case "inject":
		argv[0] = "replan"
	case "respond":
		for i, arg := range argv {
			if arg == "--message" {
				argv[i] = "--answer"
			}
		}
	case "feedback":
		argv = append([]string{"status"}, args[2:]...)
		if args[1] == "show" {
			argv = argv[:len(argv)-2]
		}
	}
	return argv
}

func nativeFeedbackData(args []string, data map[string]any) (map[string]any, error) {
	requests := make([]any, 0)
	for _, item := range sliceValue(data["requests"]) {
		request, ok := item.(map[string]any)
		if !ok || request["kind"] != "input" {
			continue
		}
		request["request_id"] = request["id"]
		if args[1] == "show" && request["id"] == args[len(args)-1] {
			return request, nil
		}
		requests = append(requests, request)
	}
	if args[1] == "show" {
		return nil, errors.New("feedback request not found")
	}
	return map[string]any{"requests": requests}, nil
}

func sliceValue(value any) []any { values, _ := value.([]any); return values }

type nativeEvent struct {
	Seq  int            `json:"seq"`
	Kind string         `json:"kind"`
	Data map[string]any `json:"data"`
}

func (c *Client) nativeEventPage(ctx context.Context, target, taskID, runsDir string, after int) ([]nativeEvent, error) {
	result, err := c.nativeExec(ctx, target, 30, runsDir, "events", taskIDFlag, taskID, "--after", strconv.Itoa(after), "--limit", "1000")
	if err != nil {
		return nil, err
	}
	var page struct {
		Events []nativeEvent `json:"events"`
	}
	if err := json.Unmarshal([]byte(result.Stdout), &page); err != nil {
		return nil, err
	}
	for _, event := range page.Events {
		if event.Seq <= after {
			return nil, errors.New("noca-agent event cursor did not advance")
		}
		after = event.Seq
	}
	return page.Events, nil
}

func (c *Client) nativeEvents(ctx context.Context, target, taskID string, limit int, runsDir string, cursor *int) (json.RawMessage, error) {
	events := make([]map[string]any, 0)
	after := 0
	if cursor != nil {
		after = *cursor
	}
	for {
		page, err := c.nativeEventPage(ctx, target, taskID, runsDir, after)
		if err != nil {
			return nil, err
		}
		for _, event := range page {
			events = append(events, map[string]any{"seq": event.Seq, "kind": event.Kind, "type": event.Kind, "data": event.Data, "workflow_context": map[string]any{"task_id": taskID}})
			after = event.Seq
		}
		if cursor != nil && limit > 0 && len(events) >= limit {
			events = events[:limit]
			break
		}
		if cursor == nil && limit > 0 && len(events) > limit {
			events = events[len(events)-limit:]
		}
		if len(page) < 1000 {
			break
		}
	}
	return json.Marshal(map[string]any{"task_id": taskID, "events": events})
}

func nativeLogPath(taskID, runsDir string) string {
	return path.Join(normalizeRunsDir(runsDir), taskID, "agent.log")
}

func (c *Client) nativeStart(ctx context.Context, target, taskID, query, runsDir string) error {
	if !nativeTaskID.MatchString(taskID) {
		return errors.New("task ID must be 1-128 letters, digits, dots, underscores or hyphens, starting with a letter or digit")
	}
	if c.AgentRuntime == sandboxpkg.RuntimeNative {
		unlock, err := lockSandboxModels(ctx, target)
		if err != nil {
			return err
		}
		defer unlock()
	}
	if err := c.rejectConflictingActiveTask(ctx, target, taskID, runsDir); err != nil {
		return err
	}
	argv, after, err := c.nativeStartArgs(ctx, target, taskID, query, runsDir)
	if err != nil {
		return err
	}
	if c.ModelOverrides != nil {
		if query == "" {
			return errors.New("--model-config is only supported for new tasks")
		}
		if err := c.setModelOverrides(ctx, target, runsDir, c.ModelOverrides); err != nil {
			return err
		}
	} else if c.ModelProfiles != nil {
		if err := sandboxcfg.SyncModelProfiles(ctx, c.Runtime, target, c.ModelProfiles); err != nil {
			return err
		}
	}
	pid, err := c.nativeLaunch(ctx, target, taskID, runsDir, argv)
	if err != nil {
		return err
	}
	return c.nativeWaitStarted(ctx, target, taskID, runsDir, after, pid)
}

func (c *Client) nativeStartArgs(ctx context.Context, target, taskID, query, runsDir string) ([]string, int, error) {
	before, err := c.Status(ctx, target, taskID, runsDir)
	var agentErr *nativeError
	missing := errors.As(err, &agentErr) && agentErr.Code == "task_not_found"
	if err != nil && !missing {
		return nil, 0, err
	}
	if query != "" && !missing {
		return nil, 0, fmt.Errorf("task %s already exists; omit --query to resume it", taskID)
	}
	if query == "" && missing {
		return nil, 0, fmt.Errorf("task %s does not exist; pass --query to create it", taskID)
	}
	argv, err := c.nativeAgentArgv(ctx, target, runsDir)
	if err != nil {
		return nil, 0, err
	}
	if query != "" {
		argv = append(argv, "run", taskIDFlag, taskID, "--query", query, "--mode", "sequential")
		if c.AgentRuntime == sandboxpkg.RuntimeNative {
			if c.ApproveTools {
				argv = append(argv, "--approve-tools")
			}
			if c.Unattended {
				argv = append(argv, "--unattended")
			}
		}
		return argv, 0, nil
	}
	after, err := c.nativeResumeCursor(ctx, target, taskID, runsDir, before)
	if err != nil {
		return nil, 0, err
	}
	resumeArgs := append(argv, "resume", taskIDFlag, taskID)
	if c.AgentRuntime == sandboxpkg.RuntimeNative {
		if c.ApproveTools {
			resumeArgs = append(resumeArgs, "--approve-tools")
		}
		if c.Unattended {
			resumeArgs = append(resumeArgs, "--unattended")
		}
	}
	return resumeArgs, after, nil
}

func (c *Client) nativeResumeCursor(ctx context.Context, target, taskID, runsDir string, before json.RawMessage) (int, error) {
	var task statusResponse
	if err := json.Unmarshal(before, &task); err != nil {
		return 0, err
	}
	if task.State == "completed" || task.State == "failed" || task.State == "stopped" {
		return 0, errors.New("terminal task cannot be resumed")
	}
	after := 0
	for {
		page, err := c.nativeEventPage(ctx, target, taskID, runsDir, after)
		if err != nil {
			return 0, err
		}
		if len(page) > 0 {
			after = page[len(page)-1].Seq
		}
		if len(page) < 1000 {
			return after, nil
		}
	}
}

func (c *Client) nativeLaunch(ctx context.Context, target, taskID, runsDir string, argv []string) (int, error) {
	if pid, handled, err := c.launchWithBroker(ctx, target, taskID, runsDir, argv); handled {
		return pid, err
	}
	logPath := shellQuote(nativeLogPath(taskID, runsDir))
	command := fmt.Sprintf("%smkdir -p %s; nohup %s >%s 2>&1 </dev/null & printf '%%s\\n' \"$!\"", nativeEnvironmentPrefix, shellQuote(path.Dir(nativeLogPath(taskID, runsDir))), quoteNativeArgv(argv), logPath)
	result, err := c.execShell(ctx, target, 5, command)
	if err != nil {
		return 0, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(result.Stdout))
	if err != nil || pid <= 0 {
		return 0, errors.New("agent launcher did not return a process ID")
	}
	return pid, nil
}

const nativeEnvironmentPrefix = "set -eu; if [ -f /app/runtime.env ]; then set -a; . /app/runtime.env; set +a; fi; "

func quoteNativeArgv(argv []string) string {
	quoted := make([]string, len(argv))
	for i, arg := range argv {
		quoted[i] = shellQuote(arg)
	}
	return strings.Join(quoted, " ")
}

func (c *Client) nativeWaitStarted(ctx context.Context, target, taskID, runsDir string, after, pid int) error {
	startupCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	logPath := shellQuote(nativeLogPath(taskID, runsDir))
	for {
		next, acknowledged, err := c.nativeStartupEvents(startupCtx, target, taskID, runsDir, after, pid)
		if err != nil {
			return err
		}
		if acknowledged {
			return nil
		}
		after = next
		probe, err := c.execShell(startupCtx, target, 5, fmt.Sprintf("if kill -0 %d 2>/dev/null; then printf running; else cat %s; fi", pid, logPath))
		if err != nil {
			return err
		}
		if probe.Stdout != "running" {
			return fmt.Errorf("agent failed to start: %s", strings.TrimSpace(probe.Stdout))
		}
		select {
		case <-startupCtx.Done():
			return fmt.Errorf("agent startup was not acknowledged: %w", startupCtx.Err())
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func (c *Client) nativeStartupEvents(ctx context.Context, target, taskID, runsDir string, after, pid int) (int, bool, error) {
	page, err := c.nativeEventPage(ctx, target, taskID, runsDir, after)
	if err != nil {
		var agentErr *nativeError
		if errors.As(err, &agentErr) && agentErr.Code == "task_not_found" {
			return after, false, nil
		}
		return after, false, err
	}
	for _, event := range page {
		after = event.Seq
		if event.Kind == "runner_acquired" && event.Data["pid"] == float64(pid) {
			return after, true, nil
		}
	}
	return after, false, nil
}

func (c *Client) nativeWaitStopped(ctx context.Context, target, taskID, runsDir string) error {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	for {
		raw, err := c.Status(ctx, target, taskID, runsDir)
		if err != nil {
			return err
		}
		var task statusResponse
		if err := json.Unmarshal(raw, &task); err != nil {
			return err
		}
		if task.State == "stopped" {
			return nil
		}
		if task.State == "failed" || task.State == "completed" || task.State == "interrupted" {
			return fmt.Errorf("stop was not confirmed: task is %s", task.State)
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("task did not stop: %w", ctx.Err())
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func (c *Client) RespondDecision(ctx context.Context, target, taskID, requestID, decision, runsDir string) error {
	if err := c.validateRuntime(); err != nil {
		return errors.New("--decision requires a native or Codex task-store sandbox")
	}
	if c.MCPBroker != nil {
		if err := c.approveMCP(ctx, target, taskID, requestID, decision, runsDir); err != nil {
			return err
		}
	}
	_, err := c.nativeExec(ctx, target, 30, runsDir, "respond", taskIDFlag, taskID, "--request-id", requestID, "--decision", decision)
	return err
}

func nativeFlagValue(args []string, flag string) string {
	for index, argument := range args {
		if argument == flag && index+1 < len(args) {
			return args[index+1]
		}
	}
	return ""
}
