/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

/** Task-brain history budgets, applied inside pi because pi only cuts by tokens. */

export const TASK_HISTORY_LIMITS = {
	maxTurns: 24,
	maxChars: 48_000 - 6_000 - 8_200,
	maxImages: 24,
	softImages: 20,
	summaryChars: 6_000,
} as const;

export interface TaskHistoryMessage {
	role?: string;
	content?: unknown;
}

export interface TaskHistoryEntry {
	id?: string;
	type?: string;
	summary?: string;
	targetId?: string;
	replacement?: { content: unknown } | null;
	message?: TaskHistoryMessage;
}

export interface TaskCompactionPlan {
	summary: string;
	firstKeptEntryId: string;
}

export function planTaskCompaction(entries: readonly TaskHistoryEntry[]): TaskCompactionPlan | undefined {
	let previous = "";
	let start = 0;
	for (let index = 0; index < entries.length; index += 1) {
		if (entries[index]?.type === "compaction") {
			previous = String(entries[index]?.summary ?? "");
			start = index + 1;
		}
	}
	const messages = entries.slice(start).filter((entry) => entry?.type === "message" && entry.message);
	let pinEnd = 0;
	while (pinEnd < messages.length && messages[pinEnd]?.message?.role !== "assistant") pinEnd += 1;
	if (pinEnd >= messages.length) return undefined;
	const pinned = messages.slice(0, pinEnd);
	const groups: TaskHistoryEntry[][] = [];
	for (const entry of messages.slice(pinEnd)) {
		if (!groups.length || entry.message?.role === "assistant") groups.push([]);
		groups[groups.length - 1]?.push(entry);
	}
	const removed: TaskHistoryEntry[][] = [];
	const edits = contextEdits(entries.slice(start));
	while (groups.length > 1 && exceeds(pinned, groups, edits)) {
		const group = groups.shift();
		if (group) removed.push(group);
	}
	const firstKept = groups[0]?.find((entry) => entry.id);
	if (!removed.length || !firstKept?.id) return undefined;
	return {
		summary: renderSummary(pinned, removed, previous, edits),
		firstKeptEntryId: firstKept.id,
	};
}

export function summarizeMessages(messages: readonly TaskHistoryMessage[], previous = ""): string {
	const pictures = messages.reduce((count, message) => count + imageCount(message), 0);
	let record = messages
		.map((message) => {
			const text = textOf(message);
			return text ? `${message.role ?? "unknown"}: ${clip(text, 1000)}` : "";
		})
		.filter(Boolean)
		.join("\n");
	if (pictures) record += `\n[这批记录含 ${pictures} 张历史图片，视觉细节未被推断或保留]`;
	const summary = [previous, clip(record, Math.min(2000, TASK_HISTORY_LIMITS.summaryChars))]
		.filter(Boolean)
		.join("\n\n");
	return clip(renderSummary([], [], summary), TASK_HISTORY_LIMITS.summaryChars);
}

function contextEdits(entries: readonly TaskHistoryEntry[]): Map<string, { content: unknown } | null> {
	const edits = new Map<string, { content: unknown } | null>();
	for (const entry of entries) {
		if (entry?.type === "context_edit" && entry.targetId) edits.set(entry.targetId, entry.replacement ?? null);
	}
	return edits;
}

function exceeds(
	pinned: readonly TaskHistoryEntry[],
	groups: readonly TaskHistoryEntry[][],
	edits: ReadonlyMap<string, { content: unknown } | null>,
): boolean {
	const kept = [...pinned, ...groups.flat()];
	const images = kept.reduce((count, entry) => count + imageCount(visibleMessage(entry, edits)), 0);
	const chars = kept.reduce((count, entry) => count + textOf(entry.message).length, 0);
	const imageLimit = images >= TASK_HISTORY_LIMITS.softImages
		? TASK_HISTORY_LIMITS.softImages - 1
		: TASK_HISTORY_LIMITS.maxImages;
	return groups.length > TASK_HISTORY_LIMITS.maxTurns
		|| chars > TASK_HISTORY_LIMITS.maxChars
		|| images > imageLimit;
}

function renderSummary(
	pinned: readonly TaskHistoryEntry[],
	removed: readonly TaskHistoryEntry[][],
	previous: string,
	edits: ReadonlyMap<string, { content: unknown } | null>,
): string {
	let summary = previous;
	for (const group of removed) {
		const entry = recordGroup(group, edits);
		summary = [summary, entry].filter(Boolean).join("\n\n");
		if (summary.length > TASK_HISTORY_LIMITS.summaryChars) {
			const marker = "[更早摘要已省略]\n";
			summary = marker + summary.slice(-(TASK_HISTORY_LIMITS.summaryChars - marker.length));
		}
	}
	const pin = pinned
		.map((entry) => textOf(entry.message))
		.filter(Boolean)
		.join("\n");
	const parts = [
		pin ? `初始任务指令（压缩后仍有效）：\n${clip(pin, 1500)}` : "",
		summary ? `## 较早执行记录摘要（摘要不可用，原始文本节选回退）\n${summary}` : "",
	].filter(Boolean);
	return clip(parts.join("\n\n"), TASK_HISTORY_LIMITS.summaryChars);
}

function recordGroup(
	group: readonly TaskHistoryEntry[],
	edits: ReadonlyMap<string, { content: unknown } | null>,
): string {
	let record = group
		.map((entry) => {
			const text = textOf(entry.message);
			return text ? `${entry.message?.role ?? "unknown"}: ${clip(text, 1000)}` : "";
		})
		.filter(Boolean)
		.join("\n");
	const pictures = group.reduce((count, entry) => count + imageCount(visibleMessage(entry, edits)), 0);
	if (pictures) record += `\n[该轮 ${pictures} 张历史图片已移除，视觉细节未被推断或保留]`;
	return clip(record, Math.min(2000, TASK_HISTORY_LIMITS.summaryChars));
}

function textOf(message: TaskHistoryMessage | undefined): string {
	const content = message?.content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((item) => item && typeof item === "object" && item.type === "text")
		.map((item) => String(item.text ?? ""))
		.join("\n");
}

function visibleMessage(
	entry: TaskHistoryEntry,
	edits: ReadonlyMap<string, { content: unknown } | null>,
): TaskHistoryMessage | undefined {
	if (!entry.id || !edits.has(entry.id)) return entry.message;
	const replacement = edits.get(entry.id);
	if (replacement == null) return undefined;
	return { role: entry.message?.role, content: replacement.content };
}

function imageCount(message: TaskHistoryMessage | undefined): number {
	const content = message?.content;
	if (!Array.isArray(content)) return 0;
	return content.filter((item) => item && typeof item === "object" && (item.type === "image" || item.type === "image_url")).length;
}

function clip(text: string, limit: number): string {
	if (text.length <= limit) return text;
	const marker = "\n[内容已节选，省略中间部分]\n";
	const room = Math.max(0, limit - marker.length);
	const head = Math.floor((room * 2) / 3);
	const tail = room - head;
	return text.slice(0, head) + marker + (tail > 0 ? text.slice(-tail) : "");
}
