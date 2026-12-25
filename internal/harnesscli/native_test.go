// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package harnesscli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/openshell"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
)

type nativeTestRunner func([]string) (openshell.Result, error)

func (run nativeTestRunner) Run(_ context.Context, args ...string) (openshell.Result, error) {
	if nativeHelpProbe(args) {
		return openshell.Result{Stdout: nativeAgentHelp(true)}, nil
	}
	return run(args)
}
func nativeResponse(data string) openshell.Result {
	return openshell.Result{Stdout: `{"ok":true,"data":` + data + `}`}
}
func nativeTestCommand(args []string) (string, []string) {
	for i, arg := range args {
		if arg == "--state-dir" {
			return args[i+2], args[i+3:]
		}
	}
	return "shell", args[len(args)-1:]
}

func TestNativeStartApproveToolsIsOptIn(t *testing.T) {
	for _, runtime := range []string{sandboxpkg.RuntimeNative, sandboxpkg.RuntimeCodex} {
		for _, approve := range []bool{false, true} {
			t.Run(fmt.Sprint(approve), func(t *testing.T) {
				testStartApprovalArgs(t, runtime, approve)
			})
		}
	}

}

func testStartApprovalArgs(t *testing.T, runtime string, approve bool) {
	t.Helper()
	client := &Client{AgentRuntime: runtime, ApproveTools: approve,
		Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
			command, _ := nativeTestCommand(args)
			if command != "status" {
				t.Fatalf("unexpected command %v", args)
			}
			return openshell.Result{Stdout: `{"ok":false,"error":{"code":"task_not_found"}}`}, errors.New("missing")
		})}
	args, _, err := client.nativeStartArgs(t.Context(), "sbx", "t1", "write a file", "")
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, arg := range args {
		found = found || arg == "--approve-tools"
	}
	if found != (approve && runtime == sandboxpkg.RuntimeNative) {
		t.Fatalf("approve=%v, args=%v", approve, args)
	}
}

func TestApproveToolsRejectsNonNativeRuntimesAndAllowsResume(t *testing.T) {
	for _, tc := range []struct{ runtime, query, message string }{
		{sandboxpkg.RuntimeCodex, "", "cannot be used with a Codex sandbox"},
		{sandboxpkg.RuntimeCodex, "write a file", "cannot be used with a Codex sandbox"},
		{"unsupported", "write a file", "native agent runtime"},
	} {
		client := &Client{AgentRuntime: tc.runtime, ApproveTools: true,
			Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
				t.Fatalf("unexpected execution: %v", args)
				return openshell.Result{}, nil
			})}
		if err := client.Start(t.Context(), "sbx", "t1", tc.query, ""); err == nil || !strings.Contains(err.Error(), tc.message) {
			t.Fatalf("expected %q, got %v", tc.message, err)
		}
	}

	// Verify --approve-tools and --unattended are forwarded on native resume.
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, ApproveTools: true, Unattended: true,
		Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
			command, _ := nativeTestCommand(args)
			switch command {
			case "status":
				return nativeResponse(`{"status":"awaiting_input","query":"original query"}`), nil
			case "events":
				return nativeResponse(`{"events":[{"seq":5,"kind":"progress","data":{}}]}`), nil
			default:
				t.Fatalf("unexpected command %v", args)
				return openshell.Result{}, nil
			}
		})}
	args, after, err := client.nativeStartArgs(t.Context(), "sbx", "t1", "", "")
	if err != nil {
		t.Fatal(err)
	}
	if after != 5 {
		t.Fatalf("expected cursor 5, got %d", after)
	}
	hasApprove, hasUnattended := false, false
	for _, arg := range args {
		hasApprove = hasApprove || arg == "--approve-tools"
		hasUnattended = hasUnattended || arg == "--unattended"
	}
	if !hasApprove || !hasUnattended {
		t.Fatalf("expected both --approve-tools and --unattended on resume, got %v", args)
	}
}

func TestSharedStoreProtocolAndControlTranslation(t *testing.T) {
	for _, agentRuntime := range []string{sandboxpkg.RuntimeNative, sandboxpkg.RuntimeCodex} {
		t.Run(agentRuntime, func(t *testing.T) {
			testSharedStoreProtocol(t, agentRuntime)
		})
	}
}

func testSharedStoreProtocol(t *testing.T, agentRuntime string) {
	t.Helper()
	var calls []string
	client := &Client{AgentRuntime: agentRuntime, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		command, rest := nativeTestCommand(args)
		calls = append(calls, strings.Join(append([]string{command}, rest...), " "))
		if command == "status" {
			return nativeResponse(`{"status":"succeeded","query":"original query"}`), nil
		}
		return nativeResponse(`{}`), nil
	})}
	ctx := t.Context()
	if err := client.Inject(ctx, "sbx", "t1", "new context", ""); err != nil {
		t.Fatal(err)
	}
	if err := client.Respond(ctx, "sbx", "t1", "r1", "answer", ""); err != nil {
		t.Fatal(err)
	}
	if err := client.RespondDecision(ctx, "sbx", "t1", "r2", "approve", ""); err != nil {
		t.Fatal(err)
	}
	raw, err := client.Status(ctx, "sbx", "t1", "")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"state":"completed"`) || !strings.Contains(string(raw), `"original_query":"original query"`) {
		t.Fatal(string(raw))
	}
	want := []string{"replan --task-id t1 --message new context", "respond --task-id t1 --request-id r1 --answer answer", "respond --task-id t1 --request-id r2 --decision approve"}
	for i, expected := range want {
		if calls[i] != expected {
			t.Errorf("call=%q, want=%q", calls[i], expected)
		}
	}
}

func TestNativeListDoesNotHideStorageFailure(t *testing.T) {
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func([]string) (openshell.Result, error) {
		return openshell.Result{Stdout: `{"ok":false,"error":{"code":"storage_error","message":"storage_error"}}`, ExitCode: 4}, errors.New("exit 4")
	})}
	if _, err := client.List(t.Context(), "sbx", ""); err == nil || !strings.Contains(err.Error(), "storage_error") {
		t.Fatalf("error=%v", err)
	}
}

func TestNativeMCPCheckUsesSyncedRegistryAndDoesNotCreateTask(t *testing.T) {
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		command, rest := nativeTestCommand(args)
		if command != "mcp-check" || strings.Join(rest, " ") != "--server custom" {
			t.Fatalf("unexpected command %q with args %v", command, rest)
		}
		if !strings.Contains(strings.Join(args, " "), "--mcp-registry /sandbox/.noca/mcp/servers.yaml") {
			t.Fatal("check did not use sandbox registry")
		}
		return nativeResponse(`{"server":"custom","tool_count":4}`), nil
	})}
	raw, err := client.CheckMCP(t.Context(), "sandbox", "custom", 60)
	if err != nil || !strings.Contains(string(raw), `"tool_count":4`) {
		t.Fatalf("response=%s, error=%v", raw, err)
	}
	client.AgentRuntime = sandboxpkg.RuntimeCodex
	if _, err := client.CheckMCP(t.Context(), "sandbox", "custom", 60); err == nil {
		t.Fatal("unsupported runtime accepted native MCP check")
	}
}

func TestNativeStartRejectsExistingTaskBeforeLaunching(t *testing.T) {
	t.Setenv("NOCA_CREDENTIAL_ROOT", t.TempDir())
	for _, status := range []string{"succeeded", "failed", "stopped", "paused"} {
		t.Run(status, func(t *testing.T) {
			client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
				command, _ := nativeTestCommand(args)
				if command == "list" {
					return nativeResponse(`{"tasks":[]}`), nil
				}
				if command == "status" {
					return nativeResponse(fmt.Sprintf(`{"status":%q,"query":"old query"}`, status)), nil
				}
				t.Fatalf("unexpected launch: %v", args)
				return openshell.Result{}, nil
			})}
			if err := client.Start(t.Context(), "sbx", "t1", "replacement query", ""); err == nil || !strings.Contains(err.Error(), "already exists") {
				t.Fatalf("error=%v", err)
			}
		})
	}
}

func TestNativeStartRequiresAcknowledgmentFromLaunchedProcess(t *testing.T) {
	t.Setenv("NOCA_CREDENTIAL_ROOT", t.TempDir())
	for _, dead := range []bool{false, true} {
		t.Run(fmt.Sprintf("dead=%t", dead), func(t *testing.T) {
			testNativeStartAcknowledgment(t, dead)
		})
	}
}

type nativeStartupTestRunner struct {
	t          *testing.T
	dead       bool
	codex      bool
	eventReads int
}

func (r *nativeStartupTestRunner) Run(_ context.Context, args ...string) (openshell.Result, error) {
	if nativeHelpProbe(args) {
		return openshell.Result{Stdout: nativeAgentHelp(true)}, nil
	}
	command, rest := nativeTestCommand(args)
	switch command {
	case "list":
		return nativeResponse(`{"tasks":[]}`), nil
	case "status":
		return openshell.Result{Stdout: `{"ok":false,"error":{"code":"task_not_found"}}`}, errors.New("exit 4")
	case "shell":
		if strings.Contains(rest[0], "nohup") {
			if strings.Contains(rest[0], "'--mcp-registry'") == r.codex {
				r.t.Fatal("launcher arguments do not match deployed agent support")
			}
			if !strings.Contains(rest[0], "'run' '--task-id' 't1' '--query' 'query' '--mode' 'sequential'") {
				r.t.Fatal(rest[0])
			}
			return openshell.Result{Stdout: "42\n"}, nil
		}
		if r.dead {
			return openshell.Result{Stdout: `{"ok":false,"error":{"code":"invalid_configuration"}}`}, nil
		}
		return openshell.Result{Stdout: "running"}, nil
	case "events":
		r.eventReads++
		pid := 43
		if r.eventReads > 1 {
			pid = 42
		}
		return nativeResponse(fmt.Sprintf(`{"events":[{"seq":%d,"kind":"runner_acquired","data":{"pid":%d}}]}`, r.eventReads, pid)), nil
	}
	r.t.Fatalf("unexpected %v", args)
	return openshell.Result{}, nil
}

func testNativeStartAcknowledgment(t *testing.T, dead bool) {
	t.Helper()
	runner := &nativeStartupTestRunner{t: t, dead: dead}
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: runner}
	err := client.Start(t.Context(), "sbx", "t1", "query", "")
	if dead {
		if err == nil || !strings.Contains(err.Error(), "invalid_configuration") {
			t.Fatalf("error=%v", err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if runner.eventReads != 2 {
		t.Fatalf("accepted wrong process after %d event reads", runner.eventReads)
	}
}

func nativePaginationTestPage(args []string) (openshell.Result, error) {
	_, rest := nativeTestCommand(args)
	after := 0
	for i, arg := range rest {
		if arg == "--after" {
			if _, err := fmt.Sscan(rest[i+1], &after); err != nil {
				return openshell.Result{}, fmt.Errorf("parse --after value %q: %w", rest[i+1], err)
			}
		}
	}
	items := []string{}
	for n := after + 1; n <= 1002 && len(items) < 1000; n++ {
		items = append(items, fmt.Sprintf(`{"seq":%d,"kind":"progress","data":{}}`, n))
	}
	return nativeResponse(`{"events":[` + strings.Join(items, ",") + `]}`), nil
}

func TestNativeEventsRetainLatestLimitAcrossPages(t *testing.T) {
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(nativePaginationTestPage)}
	raw, err := client.Events(t.Context(), "sbx", "t1", 2, "")
	if err != nil {
		t.Fatal(err)
	}
	var data struct {
		Events []nativeEvent `json:"events"`
	}
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	if len(data.Events) != 2 || data.Events[0].Seq != 1001 || data.Events[1].Seq != 1002 {
		t.Fatal(string(raw))
	}
}

func TestNativeUnsupportedCommandsLeaveStateIntact(t *testing.T) {
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		t.Fatalf("unexpected exec %v", args)
		return openshell.Result{}, nil
	})}
	if err := client.Destroy(t.Context(), "sbx", "t1", ""); err == nil {
		t.Fatal("destroy succeeded")
	}
	if _, err := client.ToolCatalog(t.Context(), "sbx", false); err == nil {
		t.Fatal("tool catalog succeeded")
	}
}

func TestSharedStorePlanInspectionUnsupported(t *testing.T) {
	for _, runtime := range []string{sandboxpkg.RuntimeNative, sandboxpkg.RuntimeCodex} {
		t.Run(runtime, func(t *testing.T) {
			client := &Client{AgentRuntime: runtime, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
				t.Fatalf("plan inspection must not execute: %v", args)
				return openshell.Result{}, nil
			})}
			if _, err := client.PlanList(t.Context(), "sbx", "t1", ""); err == nil {
				t.Fatal("plan list succeeded")
			}
			if _, err := client.PlanShowLatest(t.Context(), "sbx", "t1", ""); err == nil {
				t.Fatal("latest plan succeeded")
			}
			if _, err := client.PlanShowVersion(t.Context(), "sbx", "t1", "1", ""); err == nil {
				t.Fatal("plan version succeeded")
			}
		})
	}
}

func TestNativeLiteCommandsUseAgentLiteCommands(t *testing.T) {
	var calls [][]string
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		calls = append(calls, args)
		return nativeResponse(`{"session_id":"s1"}`), nil
	})}
	ctx := t.Context()
	steps := []struct {
		run     func() (json.RawMessage, error)
		want    string
		timeout string
	}{
		{func() (json.RawMessage, error) {
			return client.LiteSessionStart(ctx, "sbx", LiteSessionStartOptions{SessionID: " s1 ", Force: true})
		}, "lite-start --session-id s1 --force", "30"},
		{func() (json.RawMessage, error) {
			return client.LiteRequest(ctx, "sbx", LiteRequest{Service: "terminal", Method: "post", Path: "/command/execute",
				JSON: `{"command":"ls"}`, Params: []string{"wait=true"}, Timeout: 300})
		}, `lite-request --service terminal --method POST --path /command/execute --json {"command":"ls"} --param wait=true --timeout 300`, "330"},
		{func() (json.RawMessage, error) {
			return client.LiteRequest(ctx, "sbx", LiteRequest{Service: "terminal", Method: "GET", Path: "/status"})
		}, "lite-request --service terminal --method GET --path /status", "90"},
		{func() (json.RawMessage, error) { return client.LiteView(ctx, "sbx") }, "lite-view", "90"},
		{func() (json.RawMessage, error) {
			return client.LiteSessionStatus(ctx, "sbx", LiteSessionStatusOptions{Limit: 5})
		}, "lite-status --limit 5", "30"},
		{func() (json.RawMessage, error) {
			return client.LiteSessionStatus(ctx, "sbx", LiteSessionStatusOptions{SessionID: " s1 "})
		}, "lite-status --session-id s1", "30"},
		{func() (json.RawMessage, error) {
			return client.LiteSessionTerminate(ctx, "sbx", LiteSessionTerminateOptions{Status: "succeeded"})
		}, "lite-terminate --status succeeded", "30"},
		{func() (json.RawMessage, error) { return client.ToolCatalog(ctx, "sbx", true) }, "lite-tools", "30"},
	}
	for _, step := range steps {
		calls = nil
		raw, err := step.run()
		if err != nil || string(raw) != `{"session_id":"s1"}` {
			t.Fatalf("%s: raw=%s err=%v", step.want, raw, err)
		}
		command, rest := nativeTestCommand(calls[0])
		if got := strings.Join(append([]string{command}, rest...), " "); got != step.want {
			t.Fatalf("command = %q, want %q", got, step.want)
		}
		if strings.Join(calls[0][:8], " ") != "sandbox exec -n sbx --no-tty --timeout "+step.timeout+" --" {
			t.Fatalf("exec = %v, want timeout %s", calls[0][:8], step.timeout)
		}
	}
}

func TestNativeLiteReportsAgentErrorsAndOldImages(t *testing.T) {
	stdout := `{"ok":false,"error":{"code":"unknown_route","message":"unknown_route"}}`
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func([]string) (openshell.Result, error) {
		return openshell.Result{Stdout: stdout, ExitCode: 2}, errors.New("exit status 2")
	})}
	_, err := client.LiteRequest(t.Context(), "sbx", LiteRequest{Service: "terminal", Method: "GET", Path: "/nope"})
	if err == nil || !strings.Contains(err.Error(), "unknown_route") {
		t.Fatalf("error = %v, want the agent error code", err)
	}
	stdout = `{"ok":false,"error":{"code":"invalid_arguments","message":"argument --status: invalid choice: 'done'"}}`
	_, err = client.LiteSessionTerminate(t.Context(), "sbx", LiteSessionTerminateOptions{Status: "failed"})
	if err == nil || strings.Contains(err.Error(), "does not support Lite mode") {
		t.Fatalf("error = %v, want the agent's argument error", err)
	}
	stdout = `{"ok":false,"error":{"code":"invalid_arguments","message":"argument command: invalid choice: 'lite-start'"}}`
	_, err = client.LiteSessionStart(t.Context(), "sbx", LiteSessionStartOptions{})
	if err == nil || !strings.Contains(err.Error(), "does not support Lite mode") {
		t.Fatalf("error = %v, want an old-image explanation", err)
	}
}

func TestLegacyLiteSessionStatusIsUnsupported(t *testing.T) {
	client := &Client{Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		t.Fatalf("unexpected exec %v", args)
		return openshell.Result{}, nil
	})}
	if _, err := client.LiteSessionStatus(t.Context(), "sbx", LiteSessionStatusOptions{}); err == nil || !strings.Contains(err.Error(), "recreate") {
		t.Fatalf("error = %v", err)
	}
}

func TestNativeStopRequiresPersistedConfirmation(t *testing.T) {
	for _, state := range []string{"stopped", "interrupted"} {
		t.Run(state, func(t *testing.T) {
			client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeStopTestRunner(t, state)}
			err := client.Stop(t.Context(), "sbx", "t1", "")
			if state == "stopped" && err != nil {
				t.Fatal(err)
			}
			if state == "interrupted" && (err == nil || !strings.Contains(err.Error(), "not confirmed")) {
				t.Fatalf("unconfirmed stop accepted: %v", err)
			}
		})
	}
}

func nativeStopTestRunner(t *testing.T, state string) nativeTestRunner {
	stopRequested := false
	return func(args []string) (openshell.Result, error) {
		command, _ := nativeTestCommand(args)
		switch command {
		case "stop":
			stopRequested = true
			return nativeResponse(`{"status":"running"}`), nil
		case "status":
			if !stopRequested {
				t.Fatal("status read before requesting stop")
			}
			return nativeResponse(fmt.Sprintf(`{"status":%q}`, state)), nil
		}
		t.Fatalf("unexpected command %v", args)
		return openshell.Result{}, nil
	}
}

func TestNativeStartAndResumeSyncProfilesBeforeLaunch(t *testing.T) {
	t.Setenv("NOCA_CREDENTIAL_ROOT", t.TempDir())
	for _, query := range []string{"new task", ""} {
		for _, failSync := range []string{"", "read", "api"} {
			t.Run(fmt.Sprintf("query=%q/fail=%v", query, failSync), func(t *testing.T) {
				checkNativeProfileSync(t, query, failSync)
			})
		}
	}
}

func checkNativeProfileSync(t *testing.T, query, failSync string) {
	t.Helper()
	launchErr := errors.New("launch reached")
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, ModelProfiles: map[string]string{"route": "openai:gpt-6-luna"}}
	fixture := &profileSyncFixture{t: t, client: client, query: query, failSync: failSync, launchErr: launchErr}
	client.Runtime = nativeTestRunner(fixture.run)

	err := client.Start(t.Context(), "sbx", "t1", query, "")
	if failSync != "" {
		if err == nil || fixture.launched || fixture.synced {
			t.Fatal("sync failure did not block launch", err)
		}
	} else if !errors.Is(err, launchErr) || !fixture.synced {
		t.Fatal("did not synchronize and launch", err)
	}
}

type profileSyncFixture struct {
	t                *testing.T
	client           *Client
	query, failSync  string
	synced, launched bool
	launchErr        error
}

func (f *profileSyncFixture) run(args []string) (openshell.Result, error) {
	if len(args) >= 2 && args[len(args)-2] == "cat" {
		if f.failSync == "read" {
			return openshell.Result{}, errors.New("read denied")
		}
		config := "[models.default]\nmodel='route'\nbase_url='http://host.openshell.internal:8090/v1'\n"
		if f.failSync == "api" {
			f.client.ModelProfiles["route"] = "anthropic:claude-sonnet-5-5"
			config += "api='responses'\n"
		}
		return openshell.Result{Stdout: config}, nil
	}
	if strings.Contains(strings.Join(args, " "), "os.replace(name,p)") {
		f.synced = true
		return openshell.Result{}, nil
	}
	command, _ := nativeTestCommand(args)
	switch command {
	case "list":
		return nativeResponse(`{"tasks":[]}`), nil
	case "status":
		if f.query != "" {
			return openshell.Result{Stdout: `{"ok":false,"error":{"code":"task_not_found"}}`}, errors.New("missing")
		}
		return nativeResponse(`{"status":"paused"}`), nil
	case "events":
		return nativeResponse(`{"events":[]}`), nil
	case "shell":
		f.launched = true
		if !f.synced {
			f.t.Fatal("launched before synchronization")
		}
		return openshell.Result{}, f.launchErr
	}
	f.t.Fatalf("unexpected command %v", args)
	return openshell.Result{}, nil
}

func TestCodexLiteCommandsDoNotExecuteLegacyRuntime(t *testing.T) {
	client := &Client{AgentRuntime: sandboxpkg.RuntimeCodex, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		t.Fatalf("Codex must not execute Lite commands: %v", args)
		return openshell.Result{}, nil
	})}
	steps := map[string]func() (json.RawMessage, error){
		"request": func() (json.RawMessage, error) {
			return client.LiteRequest(t.Context(), "sbx", LiteRequest{Service: "terminal", Method: "GET", Path: "/status"})
		},
		"view": func() (json.RawMessage, error) { return client.LiteView(t.Context(), "sbx") },
		"start": func() (json.RawMessage, error) {
			return client.LiteSessionStart(t.Context(), "sbx", LiteSessionStartOptions{})
		},
		"terminate": func() (json.RawMessage, error) {
			return client.LiteSessionTerminate(t.Context(), "sbx", LiteSessionTerminateOptions{Status: "succeeded"})
		},
		"status": func() (json.RawMessage, error) {
			return client.LiteSessionStatus(t.Context(), "sbx", LiteSessionStatusOptions{})
		},
	}
	for name, run := range steps {
		t.Run(name, func(t *testing.T) {
			if _, err := run(); err == nil {
				t.Fatal("expected unsupported Lite command")
			}
		})
	}
}

type eventsAfterPaginationCase struct {
	name                             string
	after, limit, count, first, last int
	cursors                          string
}

func TestEventsAfterPagination(t *testing.T) {
	for _, runtime := range []string{sandboxpkg.RuntimeNative, sandboxpkg.RuntimeCodex} {
		for _, tt := range []eventsAfterPaginationCase{
			{"beginning", 0, 1, 1, 1, 1, "[0]"},
			{"first match", 1000, 1, 1, 1001, 1001, "[1000]"},
			{"next match", 1001, 1, 1, 1002, 1002, "[1001]"},
			{"empty", 1002, 1, 0, 0, 0, "[1002]"},
			{"past end", 2000, 0, 0, 0, 0, "[2000]"},
			{"all", 0, 0, 1002, 1, 1002, "[0 1000]"},
			{"all after", 1000, 0, 2, 1001, 1002, "[1000]"},
			{"page boundary", 0, 1000, 1000, 1, 1000, "[0]"},
			{"across pages", 0, 1001, 1001, 1, 1001, "[0 1000]"},
		} {
			t.Run(runtime+"/"+tt.name, func(t *testing.T) {
				testEventsAfterPaginationCase(t, runtime, tt)
			})
		}
	}
}

func testEventsAfterPaginationCase(t *testing.T, runtime string, tt eventsAfterPaginationCase) {
	t.Helper()
	var cursors []string
	client := &Client{AgentRuntime: runtime, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		_, rest := nativeTestCommand(args)
		cursors = append(cursors, nativeFlagValue(rest, "--after"))
		return nativePaginationTestPage(args)
	})}
	raw, err := client.EventsAfter(t.Context(), "sbx", "t1", tt.after, tt.limit, "")
	if err != nil {
		t.Fatal(err)
	}
	var data struct {
		Events []nativeEvent `json:"events"`
	}
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	if data.Events == nil || len(data.Events) != tt.count {
		t.Fatalf("events = %s", raw)
	}
	if tt.count > 0 && (data.Events[0].Seq != tt.first || data.Events[tt.count-1].Seq != tt.last) {
		t.Fatalf("events = %s", raw)
	}
	if fmt.Sprint(cursors) != tt.cursors {
		t.Fatalf("cursors = %v, want %s", cursors, tt.cursors)
	}
}

func TestEventsAfterSequenceGaps(t *testing.T) {
	var cursors []string
	client := &Client{AgentRuntime: sandboxpkg.RuntimeNative, Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		_, rest := nativeTestCommand(args)
		after := nativeFlagValue(rest, "--after")
		cursors = append(cursors, after)
		if after == "2000" {
			return nativeResponse(`{"events":[{"seq":2007,"kind":"progress","data":{}}]}`), nil
		}
		items := make([]string, 1000)
		for i := range items {
			items[i] = fmt.Sprintf(`{"seq":%d,"kind":"progress","data":{}}`, (i+1)*2)
		}
		return nativeResponse(`{"events":[` + strings.Join(items, ",") + `]}`), nil
	})}
	raw, err := client.EventsAfter(t.Context(), "sbx", "t1", 0, 1001, "")
	if err != nil {
		t.Fatal(err)
	}
	var data struct {
		Events []nativeEvent `json:"events"`
	}
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	if len(data.Events) != 1001 || data.Events[1000].Seq != 2007 || fmt.Sprint(cursors) != "[0 2000]" {
		t.Fatalf("events=%s cursors=%v", raw, cursors)
	}
}

func TestEventsAfterRejectsNegativeArguments(t *testing.T) {
	client := &Client{Runtime: nativeTestRunner(func(args []string) (openshell.Result, error) {
		t.Fatalf("unexpected exec: %v", args)
		return openshell.Result{}, nil
	})}
	for _, args := range [][2]int{{-1, 0}, {0, -1}} {
		if _, err := client.EventsAfter(t.Context(), "sbx", "t1", args[0], args[1], ""); err == nil {
			t.Fatal("negative argument accepted")
		}
	}
}
