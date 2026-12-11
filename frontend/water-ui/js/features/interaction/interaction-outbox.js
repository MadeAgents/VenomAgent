/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { sendMediaPackageImmediately } from '../media/media-uplink.js';
import { captureFrame } from '../media/camera-controller.js';
import { drainAudio } from '../../services/audio-capture-service.js';

function describeInteraction(gesture) {
  const descriptions = {
    click: '戳了一下',
    doubleClick: '快速戳了两下',
    swipe: '快速划过',
    longPress: '一直按住',
    hover: '在附近晃来晃去',
    drag: '被拉走了',
    release: '弹回来了',
    burst: '把你弄碎了',
    sway: '感受到晃动',
  };
  return descriptions[gesture] || '碰了一下';
}

function interactionText(gesture, description) {
  switch (gesture) {
    case 'click': return description ? `用户${description}` : '用户戳了你一下';
    case 'doubleClick': return description ? `用户${description}` : '用户快速戳了你两下';
    case 'swipe': return '用户快速从你身边划过';
    case 'longPress': return '用户一直按着你';
    case 'hover': return '用户在你附近停留，像是在试探你';
    case 'drag': return description ? `用户把你${description}` : '用户拉着你移动';
    case 'release': return '用户松开了你';
    case 'burst': return description ? `用户${description}` : '用户把你弄碎了';
    case 'sway': return description ? `用户${description}` : '用户晃动了你';
    default: return description ? `用户${description}` : '';
  }
}

export function pushInteraction(gesture, x, y, intensity = 'gentle', customDescription = null) {
  const description = customDescription || describeInteraction(gesture);
  const interaction = {
    ts: Date.now(),
    gesture,
    x: +((x - S.CX) / 100).toFixed(2),
    y: +((y - S.CY) / 100).toFixed(2),
    intensity: intensity === 'high' ? 'high' : 'gentle',
    description,
    text: interactionText(gesture, description),
  };
  S.interactionQueue.push(interaction);
  return interaction;
}

export function flushInteractionsImmediately() {
  sendMediaPackageImmediately(drainAudio, captureFrame);
}
