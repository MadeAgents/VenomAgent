/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

import { readFileSync } from "node:fs";

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { TSchema } from "typebox";

import { floorplanImageEdits } from "../floorplan-context.ts";
import { planTaskCompaction, summarizeMessages, type TaskHistoryEntry, type TaskHistoryMessage } from "./task-history/plan.ts";

interface BridgeTool {
	name: string;
	description: string;
	parameters?: Record<string, unknown>;
	/** "sequential" tools never run beside another call; others may parallelize. */
	executionMode?: "sequential" | "parallel";
}

interface BridgeResult {
	status?: string;
	content?: string;
	image?: string;
	mimeType?: string;
	mapImage?: string;
	mapMimeType?: string;
	mapCaption?: string;
	memoryMedia?: (TextContent | ImageContent)[];
}

function bridgeBaseUrl(): string {
	const url = process.env.PI_BRIDGE_URL?.trim();
	if (!url) {
		throw new Error("PI_BRIDGE_URL is required");
	}
	return url.replace(/\/$/, "");
}

function taskId(): string {
	const file = process.env.PI_TASK_FILE?.trim();
	if (file) {
		try {
			const id = readFileSync(file, "utf-8").trim();
			if (id) return id;
		} catch {
			// Fall back to the id captured when this process was spawned.
		}
	}
	const id = process.env.PI_TASK_ID?.trim();
	if (!id) {
		throw new Error("PI_TASK_ID is required");
	}
	return id;
}

function taskSystemPrompt(): string {
	const path = process.env.PI_TASK_SYSTEM_FILE?.trim();
	if (!path) return "";
	return readFileSync(path, "utf-8");
}

export default async function toolBridge(pi: ExtensionAPI): Promise<void> {
	const baseUrl = bridgeBaseUrl();
	const response = await fetch(`${baseUrl}/tools`);
	if (!response.ok) {
		throw new Error(`GET /tools failed: ${response.status}`);
	}
	const tools = (await response.json()) as BridgeTool[];

	for (const tool of tools) {
		pi.registerTool({
			name: tool.name,
			label: tool.name,
			description: tool.description,
			parameters: (tool.parameters ?? { type: "object", additionalProperties: true }) as TSchema,
			executionMode: tool.executionMode ?? "sequential",
			async execute(toolCallId, params, signal) {
				const resultResponse = await fetch(`${baseUrl}/tool`, {
					method: "POST",
					headers: { "content-type": "application/json" },
					signal,
					body: JSON.stringify({
						task_id: taskId(),
						call_id: toolCallId,
						name: tool.name,
						arguments: params,
					}),
				});
				if (!resultResponse.ok) {
					return {
						content: [{ type: "text", text: `tool bridge failed: ${resultResponse.status}` }],
						isError: true,
						details: { call_id: toolCallId },
					};
				}
				const result = (await resultResponse.json()) as BridgeResult;
				const content: (TextContent | ImageContent)[] = [
					{ type: "text", text: result.content ?? "" },
				];
				if (result.image) {
					content.push({
						type: "image",
						data: result.image,
						mimeType: result.mimeType || "image/jpeg",
					});
				}
				if (result.mapCaption) {
					content.push({ type: "text", text: result.mapCaption });
				}
				if (result.mapImage) {
					content.push({
						type: "image",
						data: result.mapImage,
						mimeType: result.mapMimeType || "image/jpeg",
					});
				}
				if (result.memoryMedia) {
					content.push(...result.memoryMedia);
				}
				const failed = result.status !== undefined && result.status !== "completed" && result.status !== "ok";
				return {
					content,
					isError: failed,
					details: { call_id: toolCallId, status: result.status },
				};
			},
		});
	}

	pi.on("session_start", async () => {
		pi.setActiveTools(tools.map((tool) => tool.name));
		pi.setThinkingLevel("medium");
	});

	pi.on("before_agent_start", async () => {
		const systemPrompt = taskSystemPrompt().trim();
		if (!systemPrompt) return;
		return { systemPrompt };
	});

	pi.on("turn_end", async (_event, ctx) => {
		const entries = floorplanImageEdits(ctx.sessionManager.getBranch());
		if (!entries.length) return;
		return { entries };
	});

	let compacting = false;
	pi.on("agent_end", async (_event, ctx) => {
		if (compacting) return;
		const branch = ctx.sessionManager.getBranch() as TaskHistoryEntry[];
		if (!planTaskCompaction(branch)) return;
		compacting = true;
		ctx.compact({
			onComplete: () => {
				compacting = false;
			},
			onError: () => {
				compacting = false;
			},
		});
	});

	pi.on("session_before_compact", async (event) => {
		const plan = planTaskCompaction(event.branchEntries as TaskHistoryEntry[]);
		const tokensBefore = event.preparation?.tokensBefore ?? 0;
		if (plan) {
			return {
				compaction: {
					summary: plan.summary,
					firstKeptEntryId: plan.firstKeptEntryId,
					tokensBefore,
				},
			};
		}
		if (event.reason === "overflow" || event.reason === "threshold") {
			const messages = (event.preparation?.messagesToSummarize ?? []) as TaskHistoryMessage[];
			return {
				compaction: {
					summary: summarizeMessages(messages, event.preparation?.previousSummary),
					firstKeptEntryId: event.preparation.firstKeptEntryId,
					tokensBefore,
				},
			};
		}
		return { cancel: true };
	});
}
