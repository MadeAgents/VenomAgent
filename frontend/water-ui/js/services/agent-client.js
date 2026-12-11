/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

async function requestJson(url, init = {}) {
  const response = await fetch(resolveApiUrl(url), init);
  if (!response.ok) throw new Error(`${url} HTTP ${response.status}`);
  return response.json();
}

function resolveApiUrl(url) {
  if (!url.startsWith('/')) return url;
  return location.pathname.startsWith('/agent-debug/')
    ? `/agent-debug${url}`
    : url;
}

export function fetchAgentStatus() {
  return requestJson('/status');
}

export function postAgentCommand(url, body = null) {
  const init = { method: 'POST' };
  if (body !== null) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(body);
  }
  return requestJson(url, init);
}

export function updateAgentConfig(patch) {
  return postAgentCommand('/config', patch);
}
