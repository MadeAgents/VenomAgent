/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

/** Drop every floor-plan image except the newest one. The coordinate text stays. */

export interface FloorplanEntry {
	id?: string;
	type?: string;
	targetId?: string;
	replacement?: { content: unknown } | null;
	message?: { role?: string; content?: unknown };
}

export interface FloorplanEdit {
	type: "context_edit";
	targetId: string;
	replacement: { content: ContentPart[] } | null;
}

interface ContentPart {
	type?: string;
	text?: string;
	[key: string]: unknown;
}

export function floorplanImageEdits(entries: readonly FloorplanEntry[]): FloorplanEdit[] {
	const edits = new Map<string, { content: unknown } | null>();
	for (const entry of entries) {
		if (entry?.type === "context_edit" && entry.targetId) edits.set(entry.targetId, entry.replacement ?? null);
	}
	const hits: { id: string; parts: ContentPart[] }[] = [];
	for (const entry of entries) {
		if (entry?.type !== "message" || !entry.id) continue;
		const role = entry.message?.role;
		if (role !== "user" && role !== "toolResult") continue;
		const current = edits.has(entry.id) ? edits.get(entry.id) : { content: entry.message?.content };
		if (current == null) continue;
		const parts = asParts(current.content);
		if (!parts?.some((part, index) => isFloorplanImage(parts, index))) continue;
		hits.push({ id: entry.id, parts });
	}
	if (hits.length < 2) return [];
	const keep = hits[hits.length - 1]?.id;
	const drafts: FloorplanEdit[] = [];
	for (const hit of hits) {
		if (hit.id === keep) continue;
		const kept = hit.parts.filter((part, index) => !isFloorplanImage(hit.parts, index));
		drafts.push({
			type: "context_edit",
			targetId: hit.id,
			replacement: kept.length ? { content: kept } : null,
		});
	}
	return drafts;
}

function asParts(content: unknown): ContentPart[] | undefined {
	if (!Array.isArray(content)) return undefined;
	return content.filter((item): item is ContentPart => Boolean(item) && typeof item === "object");
}

function isFloorplanImage(parts: readonly ContentPart[], index: number): boolean {
	const part = parts[index];
	if (!part || (part.type !== "image" && part.type !== "image_url")) return false;
	// The floor plan is always the last image of a message; an image before it
	// (e.g. an opening camera frame sharing the same prompt text) must stay.
	for (let cursor = index + 1; cursor < parts.length; cursor += 1) {
		const next = parts[cursor];
		if (next && (next.type === "image" || next.type === "image_url")) return false;
	}
	for (let cursor = index - 1; cursor >= 0; cursor -= 1) {
		const previous = parts[cursor];
		if (!previous || previous.type === "image" || previous.type === "image_url") continue;
		if (previous.type !== "text") return false;
		return String(previous.text ?? "").includes("平面图");
	}
	return false;
}
