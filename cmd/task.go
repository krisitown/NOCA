// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/NVIDIA/NOCA/internal/config"
	"github.com/NVIDIA/NOCA/internal/harnesscli"
	"github.com/NVIDIA/NOCA/internal/mcpbroker"
	"github.com/NVIDIA/NOCA/internal/router"
	"github.com/NVIDIA/NOCA/internal/sandbox"
	"github.com/NVIDIA/NOCA/internal/sandboxcfg"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
)

var taskCmd = &cobra.Command{
	Use:   "task",
	Short: "Manage persisted harness tasks and Lite service requests",
}

var taskRunsDir = harnesscli.DefaultRunsDir

const (
	afterFlagName        = "after"
	approveToolsFlagName = "approve-tools"
	unattendedFlagName   = "unattended"
	limitFlagName        = "limit"
	modelConfigFlagName  = "model-config"
	listTargetUse        = "list <target>"
	requestIDFlagName    = "request-id"
	sessionIDFlagName    = "session-id"
	taskIDFlagName       = "task-id"
)

var taskListCmd = &cobra.Command{
	Use:   listTargetUse,
	Short: "List persisted tasks for a target",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskList(cmd, args[0])
	},
}

var taskStartCmd = &cobra.Command{
	Use:   "start <target> --task-id <id> [--query \"...\"]",
	Short: "Start a new task with --query, or resume an existing task without it",
	Long:  "Start a persisted harness task. Use --query when creating a brand-new task, and omit --query when resuming an existing task with the same --task-id.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskStart(cmd, args[0])
	},
}

var taskPauseCmd = &cobra.Command{
	Use:   "pause <target>",
	Short: "Pause a running task cooperatively",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskPause(cmd, args[0])
	},
}

var taskStopCmd = &cobra.Command{
	Use:   "stop <target>",
	Short: "Stop a running task cooperatively",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskStop(cmd, args[0])
	},
}

var taskStatusCmd = &cobra.Command{
	Use:   "status <target>",
	Short: "Query persisted task state",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskStatus(cmd, args[0])
	},
}

var taskResultCmd = &cobra.Command{
	Use:   "result <target>",
	Short: "Read persisted task result",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskResult(cmd, args[0])
	},
}

var taskEventsCmd = &cobra.Command{
	Use:   "events <target> --task-id <id> [--after SEQ] [--limit N]",
	Short: "Read persisted task events for a required --task-id",
	Long:  "Read persisted task events. --task-id is required. If --limit is provided, it must be a positive integer. With --after, return events strictly after the non-negative sequence number in ascending order, limited to the first N matches. Without --after, --limit returns the latest N events. Omit --limit to return all matching events.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskEvents(cmd, args[0])
	},
}

var taskLogsCmd = &cobra.Command{
	Use:   "logs <target> --task-id <id> [--limit N]",
	Short: "Read persisted task log events",
	Long:  "Read persisted task log events. --task-id is required. If --limit is provided, it must be a positive integer.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskLogs(cmd, args[0])
	},
}

var taskInjectCmd = &cobra.Command{
	Use:   "inject <target> --task-id <id> --message \"...\"",
	Short: "Inject a required user correction message and trigger replanning",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskInject(cmd, args[0])
	},
}

var taskViewCmd = &cobra.Command{
	Use:   "view <target>",
	Short: "Capture a screenshot in the running Lite session",
	Long:  "Capture a desktop screenshot in the running Lite session. Use the returned state_id for visual input. For accessibility actions, use the state_id from the retained accessibility snapshot. This command does not use --task-id or persisted harness task state.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskView(cmd, args[0])
	},
}

var taskSendCmd = &cobra.Command{
	Use:   "send <target> --service <computer|browser|terminal> --method <GET|POST|DELETE> --path <service-path> [--json '<body>'] [--param key=value]... [--timeout <seconds>]",
	Short: "Send one direct service request in the running Lite session",
	Long:  "Send one direct service request in the running Lite session. Paths must be routes listed by `noca sandbox tools`. This command does not use --task-id or persisted harness task state.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskSend(cmd, args[0])
	},
}

var taskSessionCmd = &cobra.Command{
	Use:   "session",
	Short: "Manage Lite sessions for a target",
}

var taskSessionStartCmd = &cobra.Command{
	Use:   "start <target> [--session-id <id>] [--force]",
	Short: "Start a Lite session",
	Long:  "Start a Lite session for a target. If --session-id is omitted, Lite mode generates one. Use --force to replace an existing running Lite session.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskSessionStart(cmd, args[0])
	},
}

var taskSessionStatusCmd = &cobra.Command{
	Use:   "status <target> [--session-id <id>] [--limit <n>]",
	Short: "Show a Lite session and its recent requests",
	Long:  "Show the running Lite session, or the given or most recent one, with its recent requests.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskSessionStatus(cmd, args[0])
	},
}

var taskSessionTerminateCmd = &cobra.Command{
	Use:   "terminate <target> [--status succeeded|failed|interrupted]",
	Short: "Terminate the running Lite session",
	Long:  "Terminate the running Lite session and record its final status.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskSessionTerminate(cmd, args[0])
	},
}

var taskRespondCmd = &cobra.Command{
	Use:   "respond <target> --task-id <id> --request-id <id> [--message \"...\" | --decision approve|deny]",
	Short: "Answer a pending request with text or a tool approval decision",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskRespond(cmd, args[0])
	},
}

var taskDestroyCmd = &cobra.Command{
	Use:   "destroy <target>",
	Short: "Destroy a persisted task and its artifacts",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskDestroy(cmd, args[0])
	},
}

var taskFeedbackCmd = &cobra.Command{
	Use:   "feedback",
	Short: "Inspect persisted feedback requests",
}

var taskFeedbackListCmd = &cobra.Command{
	Use:   listTargetUse,
	Short: "List feedback requests for a task",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskFeedbackList(cmd, args[0])
	},
}

var taskFeedbackShowCmd = &cobra.Command{
	Use:   "show <target> --task-id <id> --request-id <id>",
	Short: "Show a specific feedback request using required task and request IDs",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskFeedbackShow(cmd, args[0])
	},
}

var taskPlanCmd = &cobra.Command{
	Use:   "plan",
	Short: "Inspect persisted task plans",
}

var taskPlanListCmd = &cobra.Command{
	Use:   listTargetUse,
	Short: "List plan versions for a task",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskPlanList(cmd, args[0])
	},
}

var taskPlanShowCmd = &cobra.Command{
	Use:   "show <target> --task-id <id> (--latest | --version <v>)",
	Short: "Show the latest plan or one specific version; exactly one selector is required",
	Long:  "Show a persisted plan. --task-id is required, and exactly one of --latest or --version must be provided.",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTaskPlanShow(cmd, args[0])
	},
}

func init() {
	addTaskIDFlag(taskStartCmd, true)
	taskStartCmd.Flags().String("query", "", "Task description for a brand-new task (required for new tasks, omit for resume)")
	taskStartCmd.Flags().String(modelConfigFlagName, "", "Save model compatibility overrides from a local TOML file for this and future tasks (requires --query)")
	_ = taskStartCmd.MarkFlagFilename(modelConfigFlagName, "toml")
	taskStartCmd.Flags().Bool(approveToolsFlagName, false, "Pre-approve tools for a native-agent task (also re-authorizes tools on resume); unavailable for Codex, which runs without approval prompts by default")
	taskStartCmd.Flags().Bool(unattendedFlagName, false, "Allow bounded unattended recovery without pausing for human recovery input (native runtime only)")

	for _, command := range []*cobra.Command{
		taskPauseCmd,
		taskStopCmd,
		taskStatusCmd,
		taskResultCmd,
		taskEventsCmd,
		taskLogsCmd,
		taskInjectCmd,
		taskRespondCmd,
		taskDestroyCmd,
		taskFeedbackListCmd,
		taskFeedbackShowCmd,
		taskPlanListCmd,
		taskPlanShowCmd,
	} {
		addTaskIDFlag(command, true)
	}

	taskEventsCmd.Flags().Int(afterFlagName, 0, "Return events strictly after this sequence number (non-negative; 0 starts at the beginning)")
	taskEventsCmd.Flags().Int(limitFlagName, 0, "Return the latest N events, or first N matches with --after (must be positive if provided)")
	taskLogsCmd.Flags().Int(limitFlagName, 0, "Return only the most recent N events (must be positive if provided)")
	taskInjectCmd.Flags().String("message", "", "Injected user correction (required)")
	taskSendCmd.Flags().String("action", "", "Deprecated Lite action string; use --service, --method, --path, and --json")
	_ = taskSendCmd.Flags().MarkDeprecated("action", "use --service, --method, --path, and --json")
	taskSendCmd.Flags().String("service", "", "Lite service group (computer|browser|terminal)")
	taskSendCmd.Flags().String("method", "", "HTTP method for the Lite service request (GET|POST|DELETE)")
	taskSendCmd.Flags().String("path", "", "Lite service endpoint path")
	taskSendCmd.Flags().String("json", "", "JSON request body for the Lite service request")
	taskSendCmd.Flags().StringArray("param", nil, "Query parameter for the Lite service request (key=value); may be repeated")
	taskSendCmd.Flags().Int("timeout", 0, "Seconds to wait for the service response (1..600; default 60)")
	taskSessionStartCmd.Flags().String(sessionIDFlagName, "", "Lite session identifier; generated by Lite mode when omitted")
	taskSessionStartCmd.Flags().Bool("force", false, "Replace an existing running Lite session before starting the new session")
	taskSessionStatusCmd.Flags().String(sessionIDFlagName, "", "Lite session identifier; defaults to the running or most recent session")
	taskSessionStatusCmd.Flags().Int(limitFlagName, 20, "Number of recent requests to show (1..1000)")
	taskSessionTerminateCmd.Flags().String("status", "succeeded", "Lite session final status (succeeded|failed|interrupted)")
	taskRespondCmd.Flags().String(requestIDFlagName, "", "Feedback request ID (required)")
	taskRespondCmd.Flags().String("message", "", "Human response message")
	taskRespondCmd.Flags().String("decision", "", "Agent tool approval decision: approve or deny")
	taskFeedbackShowCmd.Flags().String(requestIDFlagName, "", "Feedback request ID (required)")
	taskPlanShowCmd.Flags().Bool("latest", false, "Show the latest plan (exactly one of --latest or --version is required)")
	taskPlanShowCmd.Flags().String("version", "", "Specific plan version to show (exactly one of --latest or --version is required)")

	_ = taskInjectCmd.MarkFlagRequired("message")
	_ = taskRespondCmd.MarkFlagRequired(requestIDFlagName)
	taskRespondCmd.MarkFlagsOneRequired("message", "decision")
	taskRespondCmd.MarkFlagsMutuallyExclusive("message", "decision")
	_ = taskFeedbackShowCmd.MarkFlagRequired(requestIDFlagName)

	taskFeedbackCmd.AddCommand(taskFeedbackListCmd)
	taskFeedbackCmd.AddCommand(taskFeedbackShowCmd)
	taskPlanCmd.AddCommand(taskPlanListCmd)
	taskPlanCmd.AddCommand(taskPlanShowCmd)
	taskSessionCmd.AddCommand(taskSessionStartCmd)
	taskSessionCmd.AddCommand(taskSessionStatusCmd)
	taskSessionCmd.AddCommand(taskSessionTerminateCmd)

	taskCmd.AddCommand(taskListCmd)
	taskCmd.AddCommand(taskStartCmd)
	taskCmd.AddCommand(taskPauseCmd)
	taskCmd.AddCommand(taskStopCmd)
	taskCmd.AddCommand(taskStatusCmd)
	taskCmd.AddCommand(taskResultCmd)
	taskCmd.AddCommand(taskEventsCmd)
	taskCmd.AddCommand(taskLogsCmd)
	taskCmd.AddCommand(taskInjectCmd)
	taskCmd.AddCommand(taskViewCmd)
	taskCmd.AddCommand(taskSendCmd)
	taskCmd.AddCommand(taskSessionCmd)
	taskCmd.AddCommand(taskRespondCmd)
	taskCmd.AddCommand(taskDestroyCmd)
	taskCmd.AddCommand(taskFeedbackCmd)
	taskCmd.AddCommand(taskPlanCmd)

	rootCmd.AddCommand(taskCmd)
}

func runTaskList(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.List(cmd.Context(), target, taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func newTaskStartClient(cmd *cobra.Command, target string) (*harnesscli.Client, error) {
	if !cmd.Flags().Changed(modelConfigFlagName) {
		return newHarnessClient(target)
	}
	if strings.TrimSpace(mustGetString(cmd, "query")) == "" {
		return nil, errors.New("--model-config requires --query for a new task")
	}
	client, err := newModelConfigClient(target)
	if err != nil {
		return nil, err
	}
	client.ModelOverrides, err = sandboxcfg.ReadModelOverrides(mustGetString(cmd, modelConfigFlagName))
	if err != nil {
		return nil, err
	}
	return client, nil
}

func runTaskStart(cmd *cobra.Command, target string) error {
	client, err := newTaskStartClient(cmd, target)
	if err != nil {
		return err
	}
	if client.AgentRuntime == sandboxpkg.RuntimeCodex && cmd.Flags().Changed(approveToolsFlagName) {
		return fmt.Errorf("--approve-tools cannot be used with a Codex sandbox: Codex tools are approved by default (no approval prompts); omit the flag")
	}
	if client.AgentRuntime == sandboxpkg.RuntimeCodex && cmd.Flags().Changed(unattendedFlagName) {
		return fmt.Errorf("--unattended requires the native agent runtime")
	}
	if err := ensureLinkedTarget(target); err != nil {
		return err
	}
	taskID := mustGetString(cmd, taskIDFlagName)
	query := mustGetString(cmd, "query")
	client.ApproveTools, _ = cmd.Flags().GetBool(approveToolsFlagName)
	client.Unattended, _ = cmd.Flags().GetBool(unattendedFlagName)
	if client.AgentRuntime == sandboxpkg.RuntimeNative {
		profiles, err := taskModelProfiles()
		if err != nil {
			return err
		}
		client.ModelProfiles = profiles
	}
	if err := client.Start(cmd.Context(), target, taskID, query, taskRunsDir); err != nil {
		return err
	}
	if err := updateSandboxActiveTask(target, taskID, taskRunsDir); err != nil {
		return err
	}
	_, err = fmt.Fprintf(cmd.OutOrStdout(), "Started harness task %s in sandbox %s\n", taskID, target)
	return err
}

func runTaskPause(cmd *cobra.Command, target string) error {
	taskID := mustGetString(cmd, taskIDFlagName)
	runsDir := taskRunsDirForExistingTask(target)
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	if err := client.Pause(cmd.Context(), target, taskID, runsDir); err != nil {
		return err
	}
	raw, err := client.Status(cmd.Context(), target, taskID, runsDir)
	if err != nil {
		return err
	}
	return writeTaskState(cmd.OutOrStdout(), raw)
}

func runTaskStop(cmd *cobra.Command, target string) error {
	taskID := mustGetString(cmd, taskIDFlagName)
	runsDir := taskRunsDirForExistingTask(target)
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	if err := client.Stop(cmd.Context(), target, taskID, runsDir); err != nil {
		return err
	}
	if err := clearSandboxActiveTask(target, taskID); err != nil {
		return err
	}
	_, err = fmt.Fprintln(cmd.OutOrStdout(), "Stopped")
	return err
}

func runTaskStatus(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.Status(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskResult(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.Result(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskEvents(cmd *cobra.Command, target string) error {
	limit, _ := cmd.Flags().GetInt(limitFlagName)
	if limit < 0 || limit == 0 && cmd.Flags().Changed(limitFlagName) {
		return errors.New("task events --limit must be a positive integer")
	}
	after, _ := cmd.Flags().GetInt(afterFlagName)
	if after < 0 {
		return errors.New("task events --after must be a non-negative integer")
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	taskID := mustGetString(cmd, taskIDFlagName)
	runsDir := taskRunsDirForExistingTask(target)
	var raw json.RawMessage
	if cmd.Flags().Changed(afterFlagName) {
		raw, err = client.EventsAfter(cmd.Context(), target, taskID, after, limit, runsDir)
	} else {
		raw, err = client.Events(cmd.Context(), target, taskID, limit, runsDir)
	}
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskLogs(cmd *cobra.Command, target string) error {
	limit, _ := cmd.Flags().GetInt(limitFlagName)
	if limit < 0 || limit == 0 && cmd.Flags().Changed(limitFlagName) {
		return errors.New("task logs --limit must be a positive integer")
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	record, err := sandbox.NewStore(configPathSandboxes()).GetSandbox(target)
	if err != nil {
		return err
	}
	output, err := client.Logs(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target), record.AgentRuntime, limit)
	if err != nil {
		return err
	}
	if output == "" {
		return nil
	}
	_, err = fmt.Fprintln(cmd.OutOrStdout(), output)
	return err
}

func runTaskInject(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	if err := client.Inject(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), mustGetString(cmd, "message"), taskRunsDirForExistingTask(target)); err != nil {
		return err
	}
	_, err = fmt.Fprintln(cmd.OutOrStdout(), "Injected")
	return err
}

func runTaskView(cmd *cobra.Command, target string) error {
	if _, err := ensureLinkedLiteSandbox(target); err != nil {
		return err
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.LiteView(cmd.Context(), target)
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskSend(cmd *cobra.Command, target string) error {
	if _, err := ensureLiteSandbox(target); err != nil {
		return err
	}
	if strings.TrimSpace(mustGetString(cmd, "action")) != "" {
		return errors.New("task send --action is deprecated; use --service, --method, --path, and --json")
	}
	params, _ := cmd.Flags().GetStringArray("param")
	req := harnesscli.LiteRequest{
		Service: mustGetString(cmd, "service"),
		Method:  mustGetString(cmd, "method"),
		Path:    mustGetString(cmd, "path"),
		JSON:    mustGetString(cmd, "json"),
		Params:  params,
		Timeout: mustGetInt(cmd, "timeout"),
	}
	if err := harnesscli.ValidateLiteRequest(req); err != nil {
		return err
	}
	if err := ensureLinkedTarget(target); err != nil {
		return err
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.LiteRequest(cmd.Context(), target, req)
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskSessionStart(cmd *cobra.Command, target string) error {
	if _, err := ensureLinkedLiteSandbox(target); err != nil {
		return err
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	force, _ := cmd.Flags().GetBool("force")
	raw, err := client.LiteSessionStart(cmd.Context(), target, harnesscli.LiteSessionStartOptions{
		SessionID: mustGetString(cmd, sessionIDFlagName),
		Force:     force,
	})
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskSessionStatus(cmd *cobra.Command, target string) error {
	if _, err := ensureLiteSandbox(target); err != nil {
		return err
	}
	limit := mustGetInt(cmd, limitFlagName)
	if limit < 1 || limit > 1000 {
		return errors.New("task session status --limit must be between 1 and 1000")
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.LiteSessionStatus(cmd.Context(), target, harnesscli.LiteSessionStatusOptions{
		SessionID: mustGetString(cmd, sessionIDFlagName),
		Limit:     limit,
	})
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskSessionTerminate(cmd *cobra.Command, target string) error {
	if _, err := ensureLiteSandbox(target); err != nil {
		return err
	}
	opts := harnesscli.LiteSessionTerminateOptions{Status: mustGetString(cmd, "status")}
	if err := harnesscli.ValidateLiteSessionTerminate(opts); err != nil {
		return err
	}
	if err := ensureLinkedTarget(target); err != nil {
		return err
	}
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.LiteSessionTerminate(cmd.Context(), target, opts)
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskRespond(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	if err := respondToTask(cmd, client, target); err != nil {
		return err
	}
	_, err = fmt.Fprintln(cmd.OutOrStdout(), "Responded")
	return err
}

func runTaskDestroy(cmd *cobra.Command, target string) error {
	taskID := mustGetString(cmd, taskIDFlagName)
	runsDir := taskRunsDirForExistingTask(target)
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	if err := client.Destroy(cmd.Context(), target, taskID, runsDir); err != nil {
		return err
	}
	if err := clearSandboxActiveTask(target, taskID); err != nil {
		return err
	}
	_, err = fmt.Fprintf(cmd.OutOrStdout(), "Destroyed harness task %s in sandbox %s\n", taskID, target)
	return err
}

func runTaskFeedbackList(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.FeedbackList(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskFeedbackShow(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.FeedbackShow(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), mustGetString(cmd, requestIDFlagName), taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskPlanList(cmd *cobra.Command, target string) error {
	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}
	raw, err := client.PlanList(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target))
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func runTaskPlanShow(cmd *cobra.Command, target string) error {
	latest, _ := cmd.Flags().GetBool("latest")
	version := mustGetString(cmd, "version")
	if latest == (version != "") {
		return errors.New("task plan show requires exactly one of --latest or --version")
	}

	client, err := newHarnessClient(target)
	if err != nil {
		return err
	}

	var raw json.RawMessage
	if latest {
		raw, err = client.PlanShowLatest(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), taskRunsDirForExistingTask(target))
	} else {
		raw, err = client.PlanShowVersion(cmd.Context(), target, mustGetString(cmd, taskIDFlagName), version, taskRunsDirForExistingTask(target))
	}
	if err != nil {
		return err
	}
	return writeJSONPayload(cmd.OutOrStdout(), raw)
}

func newHarnessClient(target string) (*harnesscli.Client, error) {
	record, err := sandbox.NewStore(configPathSandboxes()).GetSandbox(target)
	if err != nil {
		return nil, err
	}
	return newHarnessClientForRecord(record)
}

func newHarnessClientForRecord(record sandbox.Record) (*harnesscli.Client, error) {
	runtime, err := resolveRuntimeForSandboxRecord(record, io.Discard)
	if err != nil {
		return nil, err
	}
	client := &harnesscli.Client{Runtime: runtime, AgentRuntime: record.AgentRuntime}
	if record.AgentRuntime == sandboxpkg.RuntimeNative {
		client.MCPBroker, err = mcpbroker.New(config.MCPServersRegistryPath(), record.LinkedVM != "")
		if err != nil {
			return nil, err
		}
		if client.MCPBroker != nil {
			client.MCPBroker.VerifyRuntime = func(ctx context.Context) error {
				manifest, _, err := loadGatewayLifecycleState()
				if err != nil {
					return err
				}
				return mcpbroker.VerifyRuntime(ctx, manifest.DockerHost, record.OpenShellObjectID, record.GatewayName, record.Workspace)
			}
		}
	}
	return client, nil
}

func respondToTask(cmd *cobra.Command, client *harnesscli.Client, target string) error {
	taskID, requestID := mustGetString(cmd, taskIDFlagName), mustGetString(cmd, requestIDFlagName)
	runsDir := taskRunsDirForExistingTask(target)
	if decision := mustGetString(cmd, "decision"); decision != "" {
		if decision != "approve" && decision != "deny" {
			return errors.New("--decision must be approve or deny")
		}
		return client.RespondDecision(cmd.Context(), target, taskID, requestID, decision, runsDir)
	}
	return client.Respond(cmd.Context(), target, taskID, requestID, mustGetString(cmd, "message"), runsDir)
}

func addTaskIDFlag(command *cobra.Command, required bool) {
	command.Flags().String(taskIDFlagName, "", "Stable harness task identifier (required)")
	if required {
		_ = command.MarkFlagRequired(taskIDFlagName)
	}
}

func ensureLinkedTarget(target string) error {
	linker, err := newSandboxLinker()
	if err != nil {
		return err
	}
	_, err = linker.EnsureLinkedForTask(target)
	return err
}

func ensureLinkedLiteSandbox(target string) (sandbox.Record, error) {
	record, err := ensureLiteSandbox(target)
	if err != nil {
		return sandbox.Record{}, err
	}
	if err := ensureLinkedTarget(target); err != nil {
		return sandbox.Record{}, err
	}
	return record, nil
}

func ensureLiteSandbox(target string) (sandbox.Record, error) {
	record, err := sandbox.NewStore(configPathSandboxes()).GetSandbox(target)
	if err != nil {
		return sandbox.Record{}, err
	}
	if !record.Lite {
		return sandbox.Record{}, fmt.Errorf("task Lite command requires a Lite sandbox; recreate %s with `noca sandbox create --lite`", target)
	}
	return record, nil
}

func updateSandboxActiveTask(target, taskID, runsDir string) error {
	store := sandbox.NewStore(configPathSandboxes())
	record, err := store.GetSandbox(target)
	if err != nil {
		return err
	}
	record.ActiveTaskID = taskID
	record.ActiveTaskRunsDir = runsDir
	record.LastTaskStartAt = nowUTC()
	return store.UpsertSandbox(record)
}

func taskRunsDirForExistingTask(target string) string {
	store := sandbox.NewStore(configPathSandboxes())
	record, err := store.GetSandbox(target)
	if err == nil && strings.TrimSpace(record.ActiveTaskRunsDir) != "" {
		return record.ActiveTaskRunsDir
	}
	return taskRunsDir
}

func clearSandboxActiveTask(target, taskID string) error {
	store := sandbox.NewStore(configPathSandboxes())
	record, err := store.GetSandbox(target)
	if err != nil {
		return err
	}
	if record.ActiveTaskID != taskID {
		return nil
	}
	record.ActiveTaskID = ""
	record.ActiveTaskRunsDir = ""
	return store.UpsertSandbox(record)
}

var nowUTC = func() time.Time {
	return time.Now().UTC()
}

var configPathSandboxes = func() string {
	return config.SandboxesPath()
}

func writeJSONPayload(stdout io.Writer, raw json.RawMessage) error {
	if len(raw) == 0 {
		_, err := fmt.Fprintln(stdout, "{}")
		return err
	}
	var parsed any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return fmt.Errorf("decode harness JSON payload: %w", err)
	}
	encoded, err := json.MarshalIndent(parsed, "", "  ")
	if err != nil {
		return fmt.Errorf("re-encode harness JSON payload: %w", err)
	}
	_, err = fmt.Fprintf(stdout, "%s\n", encoded)
	return err
}

func writeTaskState(stdout io.Writer, raw json.RawMessage) error {
	var payload struct {
		State string `json:"state"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return fmt.Errorf("decode harness state payload: %w", err)
	}
	state := strings.TrimSpace(payload.State)
	if state == "" {
		return errors.New("harness status payload is missing state")
	}
	_, err := fmt.Fprintln(stdout, capitalizeTaskState(state))
	return err
}

func capitalizeTaskState(state string) string {
	state = strings.TrimSpace(state)
	if state == "" {
		return ""
	}
	parts := strings.Split(state, "_")
	for i, part := range parts {
		if part == "" {
			continue
		}
		parts[i] = strings.ToUpper(part[:1]) + part[1:]
	}
	return strings.Join(parts, " ")
}

// Only the selected route identity crosses into the agent, never provider keys.
func taskModelProfiles() (map[string]string, error) {
	path := config.RouterConfigPath()
	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	cfg, err := router.LoadConfig(path)
	if err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("invalid router configuration: %w", err)
	}
	profiles := make(map[string]string, len(cfg.Routes))
	for alias, route := range cfg.Routes {
		provider, ok := cfg.Providers[route.Provider]
		if !ok {
			return nil, fmt.Errorf("route %q has no provider", alias)
		}
		profiles[alias] = provider.Type + ":" + route.Model
	}
	return profiles, nil
}
