/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

const refreshBtn = document.querySelector("#refreshBtn");
const summaryCards = document.querySelector("#summaryCards");
const adminNotice = document.querySelector("#adminNotice");
const searchInput = document.querySelector("#searchInput");
const identityList = document.querySelector("#identityList");
const identityCount = document.querySelector("#identityCount");

let identities = [];

function proxyRelativeUrl(url) {
  return String(url || "").replace(/^\/+/, "");
}

function setAdminNotice(message = "", type = "") {
  adminNotice.textContent = message;
  adminNotice.className = type ? `notice ${type}` : "notice";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatDate(seconds) {
  const value = Number(seconds || 0);
  if (!value) {
    return "-";
  }
  return new Date(value * 1000).toLocaleString();
}

async function requestJson(url, options = {}) {
  const response = await fetch(proxyRelativeUrl(url), {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "请求失败");
  }
  return data;
}

async function loadIdentities() {
  refreshBtn.disabled = true;
  try {
    const data = await requestJson("/api/v1/identities");
    identities = Array.isArray(data.identities) ? data.identities : [];
    setAdminNotice("");
    render();
  } catch (error) {
    setAdminNotice(error.message, "error");
  } finally {
    refreshBtn.disabled = false;
  }
}

function renderSummary(filtered) {
  const total = identities.length;
  const temporary = identities.filter((item) => item.is_temporary).length;
  const samples = identities.reduce((sum, item) => sum + Number(item.sample_count || 0), 0);
  const seen = identities.reduce((sum, item) => sum + Number(item.seen_count || 0), 0);
  summaryCards.replaceChildren();
  for (const metric of [
    ["全部身份", total],
    ["当前筛选", filtered.length],
    ["样本数", samples],
    ["临时身份", temporary],
    ["累计命中", seen],
  ]) {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<span>${escapeHtml(metric[0])}</span><strong>${escapeHtml(metric[1])}</strong>`;
    summaryCards.appendChild(card);
  }
}

function render() {
  const query = searchInput.value.trim().toLowerCase();
  const filtered = identities.filter((item) => {
    const haystack = `${item.person_id || ""} ${item.display_name || ""}`.toLowerCase();
    return !query || haystack.includes(query);
  });
  identityCount.textContent = String(filtered.length);
  renderSummary(filtered);
  identityList.replaceChildren();
  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "card";
    empty.innerHTML = "<strong>没有匹配的身份</strong><div class=\"meta\">自动注册或手动注册后会出现在这里。</div>";
    identityList.appendChild(empty);
    return;
  }
  for (const identity of filtered) {
    identityList.appendChild(identityRow(identity));
  }
}

function identityRow(identity) {
  const row = document.createElement("article");
  row.className = "identity-row";
  row.dataset.personId = identity.person_id;
  const samples = Array.isArray(identity.samples) ? identity.samples : [];
  const imageSamples = samples.filter((sample) => sample.image_url);
  row.innerHTML = `
    <div>
      <strong>${escapeHtml(identity.display_name)}</strong>
      <div class="meta">
        ${escapeHtml(identity.person_id)} · ${identity.is_temporary ? "temporary" : "registered"}<br />
        samples: ${escapeHtml(identity.sample_count)} · images: ${escapeHtml(imageSamples.length)} · seen: ${escapeHtml(identity.seen_count)}<br />
        created: ${escapeHtml(formatDate(identity.created_at))}<br />
        updated: ${escapeHtml(formatDate(identity.updated_at))}
      </div>
      ${sampleStrip(samples)}
    </div>
    <form class="identity-actions">
      <input name="display_name" value="${escapeHtml(identity.display_name)}" maxlength="80" />
      <button type="submit">重命名</button>
      <button type="button" class="secondary danger" data-delete>删除</button>
    </form>
  `;
  const form = row.querySelector("form");
  {
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const input = row.querySelector("input[name='display_name']");
      const displayName = input.value.trim();
      if (!displayName) {
        setAdminNotice("名称不能为空", "error");
        return;
      }
      try {
        await requestJson(`/api/v1/identities/${encodeURIComponent(identity.person_id)}`, {
          method: "PATCH",
          body: JSON.stringify({ display_name: displayName }),
        });
        setAdminNotice(`已重命名 ${identity.person_id}`, "info");
        await loadIdentities();
      } catch (error) {
        setAdminNotice(error.message, "error");
      }
    });
  }
  row.querySelector("[data-delete]").addEventListener("click", async () => {
    const confirmed = window.confirm(`确定删除 ${identity.person_id} / ${identity.display_name}？\n该操作会删除身份记录和对应 embedding 样本。`);
    if (!confirmed) {
      return;
    }
    try {
      await requestJson(`/api/v1/identities/${encodeURIComponent(identity.person_id)}`, {
        method: "DELETE",
      });
      setAdminNotice(`已删除 ${identity.person_id}`, "info");
      await loadIdentities();
    } catch (error) {
      setAdminNotice(error.message, "error");
    }
  });
  return row;
}

function sampleStrip(samples) {
  if (!samples.length) {
    return "<div class=\"sample-strip\"><span class=\"sample-empty\">暂无样本</span></div>";
  }
  const items = samples.slice(0, 6).map((sample) => {
    if (!sample.image_url) {
      return `<span class="sample-empty">${escapeHtml(sample.sample_id || "sample")}</span>`;
    }
    const imageUrl = proxyRelativeUrl(sample.image_url);
    return `
      <a class="sample-thumb" href="${escapeHtml(imageUrl)}" target="_blank" title="${escapeHtml(sample.sample_id || "")}">
        <img src="${escapeHtml(imageUrl)}" alt="${escapeHtml(sample.sample_id || "face sample")}" loading="lazy" />
      </a>
    `;
  });
  if (samples.length > 6) {
    items.push(`<span class="sample-more">+${samples.length - 6}</span>`);
  }
  return `<div class="sample-strip">${items.join("")}</div>`;
}

refreshBtn.addEventListener("click", loadIdentities);
searchInput.addEventListener("input", render);
loadIdentities();
