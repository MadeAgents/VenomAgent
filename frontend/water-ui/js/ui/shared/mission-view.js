/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { D } from '../dom-registry.js';

export function renderMissionView(missionState) {
  if (!D.missionPanel || !D.missionList || !D.missionCount) return;
  const visible = missionState.missions.filter(
    mission => mission && !['completed', 'failed', 'cancelled', 'closed'].includes(mission.status),
  );
  document.body.classList.toggle('has-missions', visible.length > 0);
  D.missionPanel.hidden = visible.length === 0;
  D.missionCount.textContent = `${visible.length} 项`;
  D.missionList.replaceChildren();
  if (!visible.length) return;

  visible.sort((a, b) =>
    (a.status === 'active' ? 0 : 1) - (b.status === 'active' ? 0 : 1)
    || String(a.id || '').localeCompare(String(b.id || ''))
  );

  const buildMission = mission => {
    const item = document.createElement('div');
    item.className = `mission-item ${mission.status || 'active'}`;

    const heading = document.createElement('div');
    heading.className = 'mission-item-heading';
    const status = document.createElement('span');
    status.className = 'mission-status';
    status.textContent = ({ paused: '暂停', blocked: '受阻' })[mission.status] || '进行中';
    const title = document.createElement('span');
    title.className = 'mission-text';
    title.textContent = String(mission.text || '');
    heading.append(status, title);
    item.appendChild(heading);

    if (mission.note) {
      const note = document.createElement('div');
      note.className = 'mission-detail';
      note.textContent = String(mission.note);
      item.appendChild(note);
    }
    return item;
  };

  const fragment = document.createDocumentFragment();
  for (const mission of visible) fragment.appendChild(buildMission(mission));
  D.missionList.appendChild(fragment);
}
