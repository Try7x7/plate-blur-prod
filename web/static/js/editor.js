(() => {
  'use strict';

  const { api, withTokenUrl, showToast } = window.VB;

  const COLORS = { plate: '#22c55e', face: '#3b82f6', sign: '#eab308', vehicle: '#06b6d4' };
  const params = new URLSearchParams(window.location.search);
  const videoId = params.get('id') || '';

  const stage = document.getElementById('stage');
  const viewport = document.getElementById('viewport');
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const frameLabel = document.getElementById('frameLabel');
  const timeLabel = document.getElementById('timeLabel');
  const scrubber = document.getElementById('scrubber');
  const statusMsg = document.getElementById('statusMsg');
  const zoomLabel = document.getElementById('zoomLabel');
  const panBtn = document.getElementById('panBtn');
  const zoomHud = document.getElementById('zoomHud');
  const lanesEl = document.getElementById('lanes');
  const showVehiclesEl = document.getElementById('showVehicles');
  const showRawEl = document.getElementById('showRaw');
  const modeBtn = document.getElementById('modeBtn');

  const MIN_ZOOM = 0.5;
  const MAX_ZOOM = 12;

  let tracksData = null;
  let rawDetections = {};
  let currentFrame = 0;
  let exactMode = false;
  let exactImg = null;
  let selectedTrackId = null;
  let dragState = null;
  let drawMode = 'add_kf'; // 'add_kf' | 'new_track'
  let scrubTimer = null;

  let viewZoom = 1;
  let viewPanX = 0;
  let viewPanY = 0;
  let panMode = false;
  let panState = null;
  let baseViewW = 640;
  let baseViewH = 480;

  function totalFrames() {
    return Math.max(1, tracksData?.total_frames || 1);
  }

  async function init() {
    document.getElementById('backLink').href = withTokenUrl('/');
    if (!videoId) {
      statusMsg.textContent = '缺少视频 ID';
      return;
    }
    document.getElementById('titleLabel').textContent = videoId;
    const eid = encodeURIComponent(videoId);
    try {
      tracksData = await api(`/api/videos/${eid}/tracks`);
    } catch (err) {
      statusMsg.textContent = `加载轨迹失败: ${err.message}`;
      showToast(`加载轨迹失败: ${err.message}`, 'error');
      return;
    }
    try {
      const rawJson = await api(`/api/videos/${eid}/raw-detections`);
      rawDetections = rawJson.frames || {};
    } catch (_e) {
      rawDetections = {};
    }
    if (!tracksData.vehicle_tracks) tracksData.vehicle_tracks = [];
    scrubber.max = Math.max(0, totalFrames() - 1);
    if (tracksData.tracks.length > 0) selectedTrackId = tracksData.tracks[0].id;

    video.src = withTokenUrl(`/api/videos/${eid}/stream`);
    await new Promise((res) => video.addEventListener('loadedmetadata', res, { once: true }));
    resizeCanvas();
    renderTimeline();
    stepFrame(0, true);

    if ('requestVideoFrameCallback' in video) {
      const onVfc = (_now, meta) => {
        if (!exactMode && !video.paused) {
          currentFrame = Math.min(totalFrames() - 1, Math.round(meta.mediaTime * (tracksData.fps || 30)));
          scrubber.value = currentFrame;
          drawOverlay();
          updatePlayheads();
        }
        video.requestVideoFrameCallback(onVfc);
      };
      video.requestVideoFrameCallback(onVfc);
    }
  }

  function clampPan() {
    const sr = stage.getBoundingClientRect();
    const maxX = Math.max(0, (baseViewW * viewZoom + sr.width) / 2 - 60);
    const maxY = Math.max(0, (baseViewH * viewZoom + sr.height) / 2 - 60);
    viewPanX = Math.max(-maxX, Math.min(maxX, viewPanX));
    viewPanY = Math.max(-maxY, Math.min(maxY, viewPanY));
  }

  function applyViewTransform() {
    clampPan();
    viewport.style.transform = `translate(${viewPanX}px, ${viewPanY}px) scale(${viewZoom})`;
    zoomLabel.textContent = `${Math.round(viewZoom * 100)}%`;
  }

  function setZoom(newZoom, clientX = null, clientY = null) {
    const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, newZoom));
    if (Math.abs(clamped - viewZoom) < 1e-4) return;
    const ratio = clamped / viewZoom;
    if (clientX !== null && clientY !== null) {
      const sr = stage.getBoundingClientRect();
      const px = clientX - (sr.left + sr.width / 2);
      const py = clientY - (sr.top + sr.height / 2);
      viewPanX = px - (px - viewPanX) * ratio;
      viewPanY = py - (py - viewPanY) * ratio;
    } else {
      viewPanX *= ratio;
      viewPanY *= ratio;
    }
    viewZoom = clamped;
    applyViewTransform();
    drawOverlay();
  }

  function zoomBy(factor) {
    setZoom(viewZoom * factor);
  }

  function resetView() {
    viewZoom = 1;
    viewPanX = 0;
    viewPanY = 0;
    applyViewTransform();
    drawOverlay();
  }

  function togglePanMode(force) {
    panMode = typeof force === 'boolean' ? force : !panMode;
    panBtn.classList.toggle('active', panMode);
    stage.classList.toggle('pan-mode', panMode);
  }

  function resizeCanvas() {
    const w = tracksData?.width || video.videoWidth || 640;
    const h = tracksData?.height || video.videoHeight || 480;
    canvas.width = w;
    canvas.height = h;
    const sr = stage.getBoundingClientRect();
    const scale = Math.min(sr.width / w, sr.height / h);
    baseViewW = Math.max(1, Math.floor(w * scale));
    baseViewH = Math.max(1, Math.floor(h * scale));
    viewport.style.width = `${baseViewW}px`;
    viewport.style.height = `${baseViewH}px`;
    applyViewTransform();
    drawOverlay();
  }

  function toggleDrawMode() {
    drawMode = drawMode === 'add_kf' ? 'new_track' : 'add_kf';
    modeBtn.textContent =
      drawMode === 'add_kf' ? '拉框模式：往选中轨迹加关键帧' : '拉框模式：新建手动轨迹';
    modeBtn.classList.toggle('active', drawMode === 'add_kf');
  }

  function newManualTrack() {
    if (!tracksData) return;
    const maxId = tracksData.tracks.reduce((m, t) => Math.max(m, t.id), 0);
    const tr = {
      id: maxId + 1,
      category: 'plate',
      source: 'manual',
      enabled: true,
      blur_style: 'gaussian',
      pad_x: 0.2,
      pad_y: 0.28,
      keyframes: [],
    };
    tracksData.tracks.push(tr);
    selectedTrackId = tr.id;
    drawMode = 'add_kf';
    modeBtn.textContent = '拉框模式：往选中轨迹加关键帧';
    modeBtn.classList.add('active');
    renderTimeline();
    statusMsg.textContent = `已新建手动轨迹 #${tr.id}，请在画面拉框添加关键帧`;
  }

  function interpolateBox(kfs, f, maxGap = 100000) {
    if (!kfs || !kfs.length) return null;
    if (f < kfs[0].frame || f > kfs[kfs.length - 1].frame) return null;
    for (let i = 0; i < kfs.length; i += 1) {
      if (kfs[i].frame === f) return [...kfs[i].box];
      if (kfs[i].frame > f) {
        const p = kfs[i - 1];
        const n = kfs[i];
        if (n.frame - p.frame > maxGap) return null;
        const a = (f - p.frame) / (n.frame - p.frame);
        return [0, 1, 2, 3].map((j) => (1 - a) * p.box[j] + a * n.box[j]);
      }
    }
    return null;
  }

  function drawOverlay() {
    const fps = tracksData?.fps || 30;
    frameLabel.textContent = `Frame ${currentFrame} / ${totalFrames() - 1}`;
    timeLabel.textContent = `${(currentFrame / fps).toFixed(2)}s`;
    scrubber.value = currentFrame;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (exactMode && exactImg) {
      ctx.drawImage(exactImg, 0, 0, canvas.width, canvas.height);
    }

    const invZ = 1 / Math.max(0.5, viewZoom);

    if (showVehiclesEl.checked) {
      for (const vt of tracksData?.vehicle_tracks || []) {
        const box = interpolateBox(vt.keyframes, currentFrame, 16);
        if (!box) continue;
        const [x1, y1, x2, y2] = [
          box[0] * canvas.width,
          box[1] * canvas.height,
          box[2] * canvas.width,
          box[3] * canvas.height,
        ];
        ctx.save();
        ctx.strokeStyle = COLORS.vehicle;
        ctx.lineWidth = 2 * invZ;
        ctx.setLineDash([8 * invZ, 6 * invZ]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = COLORS.vehicle;
        const vFont = Math.max(6, Math.round(13 * invZ));
        ctx.font = `${vFont}px sans-serif`;
        ctx.fillText(`#V${vt.id} vehicle`, x1 + 4 * invZ, Math.max(vFont + 2, y1 + vFont + 3));
        ctx.restore();
      }
    }

    if (showRawEl.checked) {
      for (const rd of rawDetections[String(currentFrame)] || []) {
        const [x1, y1, x2, y2] = [
          rd.box[0] * canvas.width,
          rd.box[1] * canvas.height,
          rd.box[2] * canvas.width,
          rd.box[3] * canvas.height,
        ];
        ctx.save();
        ctx.strokeStyle = '#f472b6';
        ctx.lineWidth = 1.5 * invZ;
        ctx.setLineDash([3 * invZ, 3 * invZ]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = '#f472b6';
        const rFont = Math.max(6, Math.round(11 * invZ));
        ctx.font = `${rFont}px monospace`;
        ctx.fillText(`${rd.source}:${rd.conf.toFixed(2)}`, x1 + 2 * invZ, y2 + rFont + 1);
        ctx.restore();
      }
    }

    for (const tr of tracksData?.tracks || []) {
      const maxGap = tr.source === 'manual' ? 100000 : 16;
      const box = interpolateBox(tr.keyframes, currentFrame, maxGap);
      if (!box) continue;
      const [x1, y1, x2, y2] = [
        box[0] * canvas.width,
        box[1] * canvas.height,
        box[2] * canvas.width,
        box[3] * canvas.height,
      ];
      const color = tr.enabled ? COLORS[tr.category] || '#22c55e' : '#64748b';
      const hasExactKf = tr.keyframes.some((k) => k.frame === currentFrame);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = (tr.id === selectedTrackId ? 4 : 2) * invZ;
      if (tr.source !== 'auto') ctx.setLineDash([6 * invZ, 4 * invZ]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = color;
      const tFont = Math.max(6, Math.round(14 * invZ));
      ctx.font = `${tFont}px sans-serif`;
      ctx.fillText(
        `#${tr.id} ${tr.category}${hasExactKf ? ' ◆' : ''}${tr.enabled ? '' : ' [禁用]'}`,
        x1 + 2 * invZ,
        Math.max(tFont + 2, y1 - 4 * invZ)
      );
      if (tr.id === selectedTrackId) {
        const hs = 10 * invZ;
        for (const [cx, cy] of [
          [x1, y1],
          [x2, y1],
          [x2, y2],
          [x1, y2],
        ]) {
          ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
        }
      }
      ctx.restore();
    }
  }

  function updatePlayheads() {
    const pct = (currentFrame / Math.max(1, totalFrames() - 1)) * 100;
    document.querySelectorAll('.lane-playhead').forEach((el) => {
      el.style.left = `${pct}%`;
    });
  }

  function renderTimeline() {
    const maxF = Math.max(1, totalFrames() - 1);
    const pctNow = (currentFrame / maxF) * 100;
    const items = tracksData?.tracks || [];
    if (!items.length) {
      lanesEl.innerHTML =
        '<div class="lanes-empty">暂无打码轨迹，点击「+ 新建手动轨迹」或在画面拉框添加</div>';
      return;
    }
    lanesEl.innerHTML = items
      .map((tr) => {
        const color = tr.enabled ? COLORS[tr.category] || '#22c55e' : '#64748b';
        const selCls = tr.id === selectedTrackId ? 'selected' : '';
        const kfs = tr.keyframes || [];
        let spanHtml = '';
        if (kfs.length >= 1) {
          const left = (kfs[0].frame / maxF) * 100;
          const right = (kfs[kfs.length - 1].frame / maxF) * 100;
          spanHtml = `<div class="lane-span" style="left:${left}%;width:${Math.max(0.6, right - left)}%;background:${color};"></div>`;
        }
        const kfsHtml = kfs
          .map((k) => {
            const pos = (k.frame / maxF) * 100;
            return `<div class="lane-kf" title="Frame ${k.frame}" style="left:${pos}%;background:${color};" data-track-id="${tr.id}" data-kf-frame="${k.frame}"></div>`;
          })
          .join('');
        return `
          <div class="lane ${selCls}" data-lane-id="${tr.id}">
            <div class="lane-label">
              <span style="color:${color};">●</span>
              <span>#${tr.id} ${tr.category} (${tr.source === 'auto' ? '自动' : '手动'}, ${kfs.length}点)</span>
            </div>
            <div class="lane-track" data-lane-track-id="${tr.id}">
              ${spanHtml}
              ${kfsHtml}
              <div class="lane-playhead" style="left:${pctNow}%;"></div>
            </div>
          </div>`;
      })
      .join('');
  }

  function jumpKeyframe(dir) {
    const sel = tracksData?.tracks?.find((t) => t.id === selectedTrackId);
    if (!sel || !sel.keyframes.length) return;
    const frames = sel.keyframes.map((k) => k.frame);
    const next =
      dir > 0
        ? frames.find((f) => f > currentFrame)
        : [...frames].reverse().find((f) => f < currentFrame);
    if (next !== undefined) stepFrame(next, true);
  }

  function clearNearbyAuto() {
    const sel = tracksData?.tracks?.find((t) => t.id === selectedTrackId);
    if (!sel) return;
    const before = sel.keyframes.length;
    sel.keyframes = sel.keyframes.filter(
      (k) => k.frame === currentFrame || Math.abs(k.frame - currentFrame) > 10
    );
    renderTimeline();
    drawOverlay();
    statusMsg.textContent = `已清理轨迹 #${sel.id} 附近 ${before - sel.keyframes.length} 个关键帧`;
  }

  async function stepFrame(delta, absolute = false) {
    video.pause();
    exactMode = true;
    video.style.visibility = 'hidden';
    const maxF = Math.max(0, totalFrames() - 1);
    currentFrame = Math.max(0, Math.min(maxF, absolute ? delta : currentFrame + delta));
    updatePlayheads();
    statusMsg.textContent = `加载精确帧 #${currentFrame}...`;
    const img = new Image();
    img.onload = () => {
      exactImg = img;
      drawOverlay();
      statusMsg.textContent = `精确帧 #${currentFrame}`;
    };
    img.src = withTokenUrl(
      `/api/videos/${encodeURIComponent(videoId)}/frame?idx=${currentFrame}&t=${Date.now()}`
    );
  }

  function togglePlay() {
    if (video.paused) {
      exactMode = false;
      video.style.visibility = 'visible';
      video.currentTime = currentFrame / (tracksData?.fps || 30);
      video.play();
    } else {
      stepFrame(Math.round(video.currentTime * (tracksData?.fps || 30)), true);
    }
  }

  function upsertKeyframe(tr, frame, box) {
    const idx = tr.keyframes.findIndex((k) => k.frame === frame);
    if (idx >= 0) tr.keyframes[idx].box = box;
    else {
      tr.keyframes.push({ frame, box });
      tr.keyframes.sort((a, b) => a.frame - b.frame);
    }
  }

  function canvasCoords(e, clamp = false) {
    const r = canvas.getBoundingClientRect();
    let x = (e.clientX - r.left) * (canvas.width / r.width);
    let y = (e.clientY - r.top) * (canvas.height / r.height);
    if (clamp) {
      x = Math.max(0, Math.min(canvas.width, x));
      y = Math.max(0, Math.min(canvas.height, y));
    }
    return [x, y];
  }

  function toggleSelectedEnabled() {
    const tr = tracksData?.tracks?.find((t) => t.id === selectedTrackId);
    if (!tr) return;
    tr.enabled = !tr.enabled;
    renderTimeline();
    drawOverlay();
  }

  async function saveAndRender() {
    if (!tracksData) return;
    const eid = encodeURIComponent(videoId);
    statusMsg.textContent = '保存 tracks.json...';
    try {
      await api(`/api/videos/${eid}/tracks`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(tracksData),
      });
      await api(`/api/videos/${eid}/render`, { method: 'POST' });
      statusMsg.textContent = '已保存并加入渲染队列！';
      showToast('已保存轨迹并加入渲染队列', 'ok');
    } catch (err) {
      statusMsg.textContent = `保存失败: ${err.message}`;
      showToast(`保存失败: ${err.message}`, 'error');
    }
  }

  // Header & control bindings
  document.querySelectorAll('[data-step]').forEach((btn) => {
    btn.addEventListener('click', () => stepFrame(parseInt(btn.getAttribute('data-step'), 10)));
  });
  document.querySelectorAll('[data-jump-kf]').forEach((btn) => {
    btn.addEventListener('click', () => jumpKeyframe(parseInt(btn.getAttribute('data-jump-kf'), 10)));
  });
  document.getElementById('btnTogglePlay').addEventListener('click', togglePlay);
  showVehiclesEl.addEventListener('change', drawOverlay);
  showRawEl.addEventListener('change', drawOverlay);
  modeBtn.addEventListener('click', toggleDrawMode);
  document.getElementById('btnClearNearby').addEventListener('click', clearNearbyAuto);
  document.getElementById('btnToggleEnabled').addEventListener('click', toggleSelectedEnabled);
  document.getElementById('btnSaveAndRender').addEventListener('click', saveAndRender);
  document.getElementById('btnNewTrack').addEventListener('click', newManualTrack);

  // Zoom HUD
  zoomHud.addEventListener('mousedown', (e) => e.stopPropagation());
  zoomHud.addEventListener('wheel', (e) => e.stopPropagation());
  panBtn.addEventListener('click', () => togglePanMode());
  document.getElementById('btnZoomOut').addEventListener('click', () => zoomBy(1 / 1.25));
  document.getElementById('btnZoomIn').addEventListener('click', () => zoomBy(1.25));
  zoomLabel.addEventListener('click', resetView);
  document.getElementById('btnResetView').addEventListener('click', resetView);

  // Scrubber & timeline delegation
  scrubber.addEventListener('input', (e) => {
    const f = parseInt(e.target.value, 10) || 0;
    currentFrame = f;
    video.pause();
    exactMode = false;
    video.style.visibility = 'visible';
    video.currentTime = f / (tracksData?.fps || 30);
    drawOverlay();
    updatePlayheads();
    clearTimeout(scrubTimer);
    scrubTimer = setTimeout(() => stepFrame(f, true), 180);
  });

  scrubber.addEventListener('change', (e) => {
    clearTimeout(scrubTimer);
    stepFrame(parseInt(e.target.value, 10) || 0, true);
  });

  lanesEl.addEventListener('click', (e) => {
    const kfEl = e.target.closest('[data-kf-frame]');
    if (kfEl) {
      e.stopPropagation();
      selectedTrackId = parseInt(kfEl.getAttribute('data-track-id'), 10);
      stepFrame(parseInt(kfEl.getAttribute('data-kf-frame'), 10), true);
      renderTimeline();
      return;
    }
    const trackEl = e.target.closest('[data-lane-track-id]');
    if (trackEl) {
      selectedTrackId = parseInt(trackEl.getAttribute('data-lane-track-id'), 10);
      const rect = trackEl.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const targetFrame = Math.round(ratio * Math.max(1, totalFrames() - 1));
      stepFrame(targetFrame, true);
      renderTimeline();
      return;
    }
    const laneEl = e.target.closest('[data-lane-id]');
    if (laneEl) {
      selectedTrackId = parseInt(laneEl.getAttribute('data-lane-id'), 10);
      renderTimeline();
      drawOverlay();
    }
  });

  // Stage & canvas mouse interactions
  window.addEventListener('resize', resizeCanvas);

  stage.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const delta = Math.max(-200, Math.min(200, e.deltaY));
      const factor = Math.exp(-delta * 0.0018);
      setZoom(viewZoom * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  stage.addEventListener('contextmenu', (e) => e.preventDefault());

  stage.addEventListener('mousedown', (e) => {
    if (e.button === 1 || e.button === 2 || (e.button === 0 && (panMode || e.altKey))) {
      e.preventDefault();
      panState = {
        startX: e.clientX,
        startY: e.clientY,
        origPanX: viewPanX,
        origPanY: viewPanY,
      };
      stage.classList.add('panning');
    }
  });

  canvas.addEventListener('mousedown', (e) => {
    if (e.button !== 0 || panMode || e.altKey || !tracksData) return;
    const [mx, my] = canvasCoords(e, true);
    const r = canvas.getBoundingClientRect();
    const hitRadius = 12 * (canvas.width / r.width);
    const sel = tracksData.tracks.find((t) => t.id === selectedTrackId);
    if (sel) {
      const b = interpolateBox(sel.keyframes, currentFrame, sel.source === 'manual' ? 100000 : 16);
      if (b) {
        const px = [
          b[0] * canvas.width,
          b[1] * canvas.height,
          b[2] * canvas.width,
          b[3] * canvas.height,
        ];
        const corners = [
          [px[0], px[1], 0],
          [px[2], px[1], 1],
          [px[2], px[3], 2],
          [px[0], px[3], 3],
        ];
        for (const [cx, cy, ci] of corners) {
          if (Math.hypot(mx - cx, my - cy) <= hitRadius) {
            dragState = { mode: 'corner', track: sel, corner: ci, box: px };
            return;
          }
        }
      }
    }
    for (const tr of [...tracksData.tracks].reverse()) {
      const b = interpolateBox(tr.keyframes, currentFrame, tr.source === 'manual' ? 100000 : 16);
      if (!b) continue;
      const [x1, y1, x2, y2] = [
        b[0] * canvas.width,
        b[1] * canvas.height,
        b[2] * canvas.width,
        b[3] * canvas.height,
      ];
      if (mx >= x1 && mx <= x2 && my >= y1 && my <= y2) {
        selectedTrackId = tr.id;
        renderTimeline();
        drawOverlay();
        return;
      }
    }
    dragState = { mode: 'new', sx: mx, sy: my, ex: mx, ey: my };
  });

  window.addEventListener('mousemove', (e) => {
    if (panState) {
      viewPanX = panState.origPanX + (e.clientX - panState.startX);
      viewPanY = panState.origPanY + (e.clientY - panState.startY);
      applyViewTransform();
      return;
    }
    if (!dragState) return;
    const [mx, my] = canvasCoords(e, true);
    if (dragState.mode === 'corner') {
      const b = dragState.box;
      if (dragState.corner === 0) {
        b[0] = mx;
        b[1] = my;
      }
      if (dragState.corner === 1) {
        b[2] = mx;
        b[1] = my;
      }
      if (dragState.corner === 2) {
        b[2] = mx;
        b[3] = my;
      }
      if (dragState.corner === 3) {
        b[0] = mx;
        b[3] = my;
      }
      const norm = [
        Math.min(b[0], b[2]) / canvas.width,
        Math.min(b[1], b[3]) / canvas.height,
        Math.max(b[0], b[2]) / canvas.width,
        Math.max(b[1], b[3]) / canvas.height,
      ];
      upsertKeyframe(dragState.track, currentFrame, norm);
      drawOverlay();
    } else if (dragState.mode === 'new') {
      dragState.ex = mx;
      dragState.ey = my;
      drawOverlay();
      ctx.save();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2 / Math.max(0.5, viewZoom);
      ctx.strokeRect(dragState.sx, dragState.sy, mx - dragState.sx, my - dragState.sy);
      ctx.restore();
    }
  });

  window.addEventListener('mouseup', () => {
    if (panState) {
      panState = null;
      stage.classList.remove('panning');
      return;
    }
    if (!dragState) return;
    if (dragState.mode === 'new') {
      const r = canvas.getBoundingClientRect();
      const w = Math.abs(dragState.ex - dragState.sx);
      const h = Math.abs(dragState.ey - dragState.sy);
      const screenW = w * (r.width / canvas.width);
      const screenH = h * (r.height / canvas.height);
      if (screenW > 6 && screenH > 6 && w > 2 && h > 2) {
        const norm = [
          Math.min(dragState.sx, dragState.ex) / canvas.width,
          Math.min(dragState.sy, dragState.ey) / canvas.height,
          Math.max(dragState.sx, dragState.ex) / canvas.width,
          Math.max(dragState.sy, dragState.ey) / canvas.height,
        ];
        const sel = tracksData.tracks.find((t) => t.id === selectedTrackId);
        if (drawMode === 'add_kf' && sel) {
          upsertKeyframe(sel, currentFrame, norm);
          if (sel.source === 'auto') sel.source = 'manual';
          statusMsg.textContent = `已往轨迹 #${sel.id} 添加第 ${currentFrame} 帧关键帧`;
        } else {
          const maxId = tracksData.tracks.reduce((m, t) => Math.max(m, t.id), 0);
          const newTr = {
            id: maxId + 1,
            category: 'plate',
            source: 'manual',
            enabled: true,
            blur_style: 'gaussian',
            pad_x: 0.2,
            pad_y: 0.28,
            keyframes: [{ frame: currentFrame, box: norm }],
          };
          tracksData.tracks.push(newTr);
          selectedTrackId = newTr.id;
          statusMsg.textContent = `已新建手动轨迹 #${newTr.id}`;
        }
        renderTimeline();
      }
      drawOverlay();
    } else if (dragState.mode === 'corner') {
      renderTimeline();
    }
    dragState = null;
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepFrame(e.shiftKey ? -10 : -1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepFrame(e.shiftKey ? 10 : 1);
    } else if (e.key === 'Delete') {
      e.preventDefault();
      toggleSelectedEnabled();
    } else if (e.key === ' ') {
      e.preventDefault();
      togglePlay();
    } else if (e.key === '=' || e.key === '+') {
      e.preventDefault();
      zoomBy(1.25);
    } else if (e.key === '-' || e.key === '_') {
      e.preventDefault();
      zoomBy(1 / 1.25);
    } else if (e.key === '0') {
      e.preventDefault();
      resetView();
    } else if (e.key === 'h' || e.key === 'H') {
      e.preventDefault();
      togglePanMode();
    } else if (e.key === 'Escape' && panMode) {
      e.preventDefault();
      togglePanMode(false);
    }
  });

  init();
})();
