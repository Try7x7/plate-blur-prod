(() => {
  'use strict';

  const { api, withTokenUrl, escapeHtml, fmtTime, fmtSize, showToast, confirmDialog } = window.VB;

  const state = {
    videos: [],
    jobs: [],
    filter: 'all',
    search: '',
    sort: 'name_asc',
    selectedIds: new Set(),
    lastCheckedId: null,
    jobsCollapsed: false,
    loading: false,
  };

  const dom = {
    totalCountBadge: document.getElementById('totalCountBadge'),
    btnStartAll: document.getElementById('btnStartAll'),
    btnStartAllMenu: document.getElementById('btnStartAllMenu'),
    startAllDropdown: document.getElementById('startAllDropdown'),
    btnStopAll: document.getElementById('btnStopAll'),
    btnRefresh: document.getElementById('btnRefresh'),
    btnUpload: document.getElementById('btnUpload'),
    fileInput: document.getElementById('fileInput'),
    uploadBar: document.getElementById('uploadBar'),
    uploadStatusText: document.getElementById('uploadStatusText'),
    dropOverlay: document.getElementById('dropOverlay'),
    searchInput: document.getElementById('searchInput'),
    btnClearSearch: document.getElementById('btnClearSearch'),
    sortSelect: document.getElementById('sortSelect'),
    filterPills: document.getElementById('filterPills'),
    jobsToggle: document.getElementById('jobsToggle'),
    jobsArrow: document.getElementById('jobsArrow'),
    jobsSummary: document.getElementById('jobsSummary'),
    jobsList: document.getElementById('jobsList'),
    btnClearFinishedJobs: document.getElementById('btnClearFinishedJobs'),
    batchBar: document.getElementById('batchBar'),
    selectAllCheckbox: document.getElementById('selectAllCheckbox'),
    selectionInfo: document.getElementById('selectionInfo'),
    btnClearSelection: document.getElementById('btnClearSelection'),
    btnBatchStart: document.getElementById('btnBatchStart'),
    btnBatchDetect: document.getElementById('btnBatchDetect'),
    btnBatchRender: document.getElementById('btnBatchRender'),
    btnBatchReset: document.getElementById('btnBatchReset'),
    btnBatchDelete: document.getElementById('btnBatchDelete'),
    videoList: document.getElementById('videoList'),
  };

  function matchesFilter(v, filterKey) {
    switch (filterKey) {
      case 'untracked':
        return !v.has_tracks;
      case 'review':
        return Boolean(v.needs_review);
      case 'unrendered':
        return Boolean(v.has_tracks && (!v.has_output || v.output_stale));
      case 'active':
        return Boolean(v.active_job);
      case 'blurred':
        return Boolean(v.blurred && !v.output_stale);
      case 'failed':
        return v.latest_job?.status === 'failed' && !v.active_job;
      default:
        return true;
    }
  }

  function getFilteredVideos() {
    const q = state.search.trim().toLowerCase();
    const list = state.videos.filter((v) => {
      if (!matchesFilter(v, state.filter)) return false;
      if (!q) return true;
      return v.filename.toLowerCase().includes(q) || v.id.toLowerCase().includes(q);
    });

    list.sort((a, b) => {
      if (state.sort === 'name_desc') return b.filename.localeCompare(a.filename);
      if (state.sort === 'recent') {
        const ta = Math.max(a.output_mtime || 0, a.tracks_mtime || 0, a.input_mtime || 0);
        const tb = Math.max(b.output_mtime || 0, b.tracks_mtime || 0, b.input_mtime || 0);
        return tb - ta;
      }
      if (state.sort === 'duration_desc') {
        return (b.duration || b.total_frames || 0) - (a.duration || a.total_frames || 0);
      }
      return a.filename.localeCompare(b.filename);
    });
    return list;
  }

  function updateFilterCounts() {
    const counts = {
      all: state.videos.length,
      untracked: 0,
      review: 0,
      unrendered: 0,
      active: 0,
      blurred: 0,
      failed: 0,
    };
    for (const v of state.videos) {
      for (const key of Object.keys(counts)) {
        if (key !== 'all' && matchesFilter(v, key)) counts[key] += 1;
      }
    }
    dom.totalCountBadge.textContent = `${state.videos.length} 个视频`;
    dom.filterPills.querySelectorAll('[data-count]').forEach((el) => {
      const key = el.getAttribute('data-count');
      el.textContent = String(counts[key] ?? 0);
    });
  }

  function jobKindLabel(kind) {
    if (kind === 'pipeline') return '全流程';
    if (kind === 'detect') return '追踪检测';
    if (kind === 'render') return '视频渲染';
    return kind || '任务';
  }

  function renderJobs() {
    const running = state.jobs.filter((j) => j.status === 'running').length;
    const pending = state.jobs.filter((j) => j.status === 'pending').length;
    const summaryParts = ['任务日志'];
    if (running) summaryParts.push(`运行中 ${running}`);
    if (pending) summaryParts.push(`排队中 ${pending}`);
    summaryParts.push(`共 ${state.jobs.length} 条`);
    dom.jobsSummary.textContent = summaryParts.join(' · ');
    dom.jobsArrow.textContent = state.jobsCollapsed ? '▸' : '▾';
    dom.jobsList.hidden = state.jobsCollapsed;

    const recent = state.jobs.slice(0, 12);
    if (!recent.length) {
      dom.jobsList.innerHTML = '<div>暂无任务记录</div>';
      return;
    }

    dom.jobsList.innerHTML = recent
      .map((j) => {
        const t = fmtTime(j.finished_at || j.started_at || j.created_at);
        const stage = j.stage ? ` ${j.stage}` : '';
        const prog = j.total ? ` (${j.progress}/${j.total})` : '';
        const isActive = j.status === 'running' || j.status === 'pending';
        const actionBtn = isActive
          ? `<button type="button" class="sm ghost" data-job-action="cancel" data-job-id="${escapeHtml(j.id)}">取消</button>`
          : `<button type="button" class="sm ghost" data-job-action="delete" data-job-id="${escapeHtml(j.id)}" title="删除记录">×</button>`;
        return `
          <div class="job-row">
            <span style="color:#64748b;">[${t}]</span>
            <span class="st-${escapeHtml(j.status)}">[${escapeHtml(j.status)}]</span>
            <span>${escapeHtml(jobKindLabel(j.kind))}${escapeHtml(stage)} · <strong>${escapeHtml(j.video_id)}</strong>${escapeHtml(prog)}</span>
            <span class="job-msg">${escapeHtml(j.message || '')}</span>
            ${actionBtn}
          </div>`;
      })
      .join('');
  }

  function updateBatchBar(filteredVideos) {
    const visibleIds = filteredVideos.map((v) => v.id);
    const selectedVisibleCount = visibleIds.filter((id) => state.selectedIds.has(id)).length;
    const totalSelected = state.selectedIds.size;

    dom.selectAllCheckbox.disabled = visibleIds.length === 0;
    dom.selectAllCheckbox.checked = visibleIds.length > 0 && selectedVisibleCount === visibleIds.length;
    dom.selectAllCheckbox.indeterminate = selectedVisibleCount > 0 && selectedVisibleCount < visibleIds.length;

    dom.batchBar.classList.toggle('has-selection', totalSelected > 0);
    dom.selectionInfo.textContent =
      totalSelected > 0 ? `已选 ${totalSelected} 项（当前列表 ${filteredVideos.length} 项）` : `共 ${filteredVideos.length} 项`;
    dom.btnClearSelection.hidden = totalSelected === 0;

    const disableBatch = totalSelected === 0;
    dom.btnBatchStart.disabled = disableBatch;
    dom.btnBatchDetect.disabled = disableBatch;
    dom.btnBatchRender.disabled = disableBatch;
    dom.btnBatchReset.disabled = disableBatch;
    dom.btnBatchDelete.disabled = disableBatch;
  }

  function renderCardProgress(v) {
    const job = v.active_job;
    if (!job) return '';
    if (job.status === 'running') {
      const pct = job.total > 0 ? Math.min(100, Math.round((job.progress / job.total) * 100)) : 0;
      const stageText = job.stage || jobKindLabel(job.kind);
      const countText = job.total > 0 ? `${pct}% (${job.progress}/${job.total})` : '准备中...';
      const fillClass = job.total > 0 ? 'progress-fill' : 'progress-fill indeterminate';
      const fillStyle = job.total > 0 ? `style="width:${pct}%"` : '';
      return `
        <div class="progress-wrap">
          <div class="progress-track"><div class="${fillClass}" ${fillStyle}></div></div>
          <span>${escapeHtml(stageText)} · ${escapeHtml(countText)}</span>
          <button type="button" class="sm ghost" data-job-action="cancel" data-job-id="${escapeHtml(job.id)}">取消</button>
        </div>`;
    }
    const pos = v.queue_position ? ` #${v.queue_position}` : '';
    return `
      <div class="progress-wrap">
        <span class="badge info">排队中${pos} · ${escapeHtml(jobKindLabel(job.kind))}</span>
        <button type="button" class="sm ghost" data-job-action="cancel" data-job-id="${escapeHtml(job.id)}">移出队列</button>
      </div>`;
  }

  function renderList() {
    const filtered = getFilteredVideos();
    updateFilterCounts();
    updateBatchBar(filtered);

    if (!filtered.length) {
      const msg =
        state.videos.length === 0
          ? '暂无视频素材（可将视频拖入页面、点击右上角上传，或放入 workspace/inputs/）'
          : '没有符合当前搜索/筛选条件的视频';
      dom.videoList.innerHTML = `<div class="empty-card">${escapeHtml(msg)}</div>`;
      return;
    }

    dom.videoList.innerHTML = filtered
      .map((v) => {
        const isSelected = state.selectedIds.has(v.id);
        let statusCls = '';
        if (v.active_job) statusCls = 'running';
        else if (v.latest_job?.status === 'failed') statusCls = 'failed';
        else if (v.needs_review) statusCls = 'review';
        else if (v.blurred && !v.output_stale) statusCls = 'blurred';

        const badges = [
          v.active_job ? `<span class="badge info">${v.active_job.status === 'running' ? '执行中' : '排队中'}</span>` : '',
          !v.active_job && v.latest_job?.status === 'failed' ? '<span class="badge danger">上次失败</span>' : '',
          v.needs_review ? '<span class="badge warn">待复核</span>' : '',
          v.output_stale ? '<span class="badge warn">成片已旧(需重渲染)</span>' : '',
          v.blurred && !v.output_stale ? '<span class="badge ok">已打码</span>' : '',
          !v.has_tracks && !v.active_job ? '<span class="badge muted">未检测</span>' : '',
        ].join('');

        const sizeText = v.file_size ? ` · ${fmtSize(v.file_size)}` : '';
        const timeMeta = [
          v.tracks_mtime ? `追踪: ${fmtTime(v.tracks_mtime)}` : '未追踪',
          v.output_mtime ? `成片: ${fmtTime(v.output_mtime)}` : '未渲染',
        ].join(' · ');
        const eid = encodeURIComponent(v.id);
        const editorUrl = withTokenUrl(`/editor?id=${eid}`);
        const outputUrl = withTokenUrl(`/api/videos/${eid}/output`);

        return `
          <div class="card ${statusCls} ${isSelected ? 'selected' : ''}" data-video-id="${escapeHtml(v.id)}">
            <input type="checkbox" class="card-check" data-select-id="${escapeHtml(v.id)}" ${isSelected ? 'checked' : ''} />
            <div class="card-main">
              <div class="card-title-row">
                <span class="card-title">${escapeHtml(v.filename)}</span>
                ${badges}
              </div>
              <div class="meta">${v.width || '?'}×${v.height || '?'} @ ${(v.fps || 0).toFixed(2)}fps · 帧数: ${v.total_frames || '?'} · 轨迹: ${v.track_count}${sizeText} · ${timeMeta}</div>
              ${renderCardProgress(v)}
            </div>
            <div class="actions">
              <button type="button" class="sm" data-action="detect" data-id="${escapeHtml(v.id)}">1. 检测</button>
              <a class="btn sm" href="${editorUrl}">2. 关键帧微调</a>
              <button type="button" class="sm primary" data-action="render" data-id="${escapeHtml(v.id)}">3. 渲染成片</button>
              ${v.has_output ? `<a class="btn sm" href="${outputUrl}" target="_blank">下载成片</a>` : ''}
              ${v.has_tracks || v.has_output ? `<button type="button" class="sm" data-action="reset" data-id="${escapeHtml(v.id)}" title="保留原片，清空检测轨迹与成片">清空状态</button>` : ''}
              <button type="button" class="sm danger" data-action="delete" data-id="${escapeHtml(v.id)}" title="彻底删除原片及全部产物">删除</button>
            </div>
          </div>`;
      })
      .join('');
  }

  async function loadData(silent = false) {
    if (state.loading) return;
    state.loading = true;
    try {
      const [videos, jobs] = await Promise.all([api('/api/videos'), api('/api/jobs')]);
      state.videos = videos;
      state.jobs = jobs;
      const validIds = new Set(videos.map((v) => v.id));
      for (const id of Array.from(state.selectedIds)) {
        if (!validIds.has(id)) state.selectedIds.delete(id);
      }
      renderJobs();
      renderList();
    } catch (err) {
      if (!silent) showToast(`刷新失败: ${err.message}`, 'error');
    } finally {
      state.loading = false;
    }
  }

  async function runBatchJobs(videoIds, mode, label) {
    try {
      const res = await api('/api/jobs/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_ids: videoIds, mode }),
      });
      const skipCount = res.skipped ? res.skipped.length : 0;
      if (res.count === 0) {
        showToast(`${label}：没有可加入队列的视频${skipCount ? `（已跳过 ${skipCount} 项）` : ''}`, 'warn');
      } else {
        const extra = skipCount ? `，跳过 ${skipCount} 项` : '';
        showToast(`${label}：已加入队列 ${res.count} 项${extra}`, 'ok');
      }
      await loadData();
    } catch (err) {
      showToast(`${label}失败: ${err.message}`, 'error');
    }
  }

  async function handleDeleteVideos(ids) {
    if (!ids.length) return;
    const names = ids.slice(0, 5).join('、') + (ids.length > 5 ? ` 等共 ${ids.length} 个` : '');
    const ok = await confirmDialog({
      title: ids.length === 1 ? '彻底删除视频' : `批量删除 ${ids.length} 个视频`,
      message: `确定彻底删除 ${names} 吗？\n\n将同时删除原视频文件、检测轨迹、原始检测数据与渲染成片，且正在运行的任务会被终止。此操作不可恢复。`,
      confirmText: '确认彻底删除',
      danger: true,
    });
    if (!ok) return;

    try {
      if (ids.length === 1) {
        await api(`/api/videos/${encodeURIComponent(ids[0])}`, { method: 'DELETE' });
        state.selectedIds.delete(ids[0]);
        showToast(`已彻底删除 ${ids[0]}`, 'ok');
      } else {
        const res = await api('/api/videos/batch-delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_ids: ids }),
        });
        for (const id of res.deleted || []) state.selectedIds.delete(id);
        showToast(`已彻底删除 ${res.count} 个视频`, 'ok');
      }
      await loadData();
    } catch (err) {
      showToast(`删除失败: ${err.message}`, 'error');
    }
  }

  async function handleResetVideos(ids) {
    if (!ids.length) return;
    const names = ids.slice(0, 5).join('、') + (ids.length > 5 ? ` 等共 ${ids.length} 个` : '');
    const ok = await confirmDialog({
      title: ids.length === 1 ? '清空检测状态' : `批量清空 ${ids.length} 个视频的检测状态`,
      message: `确定清空 ${names} 的检测与渲染结果吗？\n\n将保留输入原视频，仅清除轨迹数据与已渲染成片，恢复为未检测状态。`,
      confirmText: '确认清空',
      danger: false,
    });
    if (!ok) return;

    try {
      if (ids.length === 1) {
        await api(`/api/videos/${encodeURIComponent(ids[0])}/reset`, { method: 'POST' });
        showToast(`已清空 ${ids[0]} 的检测状态`, 'ok');
      } else {
        const res = await api('/api/videos/batch-reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_ids: ids }),
        });
        showToast(`已清空 ${res.count} 个视频的检测状态`, 'ok');
      }
      await loadData();
    } catch (err) {
      showToast(`清空状态失败: ${err.message}`, 'error');
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f && f.size > 0);
    if (!files.length) return;
    dom.uploadBar.hidden = false;
    let okCount = 0;
    for (let i = 0; i < files.length; i += 1) {
      const f = files[i];
      dom.uploadStatusText.textContent = `正在上传 (${i + 1}/${files.length}): ${f.name}...`;
      const fd = new FormData();
      fd.append('file', f);
      try {
        await api('/api/videos/upload', { method: 'POST', body: fd });
        okCount += 1;
      } catch (err) {
        showToast(`上传 ${f.name} 失败: ${err.message}`, 'error');
      }
    }
    dom.uploadBar.hidden = true;
    if (okCount > 0) {
      showToast(`成功上传 ${okCount} 个视频`, 'ok');
      await loadData();
    }
  }

  function closeStartAllMenu() {
    dom.startAllDropdown.hidden = true;
    dom.btnStartAllMenu.setAttribute('aria-expanded', 'false');
  }

  // Event bindings
  dom.btnStartAll.addEventListener('click', () => {
    closeStartAllMenu();
    runBatchJobs(null, 'pipeline', '全部开始 (检测+渲染)');
  });

  dom.btnStartAllMenu.addEventListener('click', (e) => {
    e.stopPropagation();
    const opening = dom.startAllDropdown.hidden;
    dom.startAllDropdown.hidden = !opening;
    dom.btnStartAllMenu.setAttribute('aria-expanded', String(opening));
  });

  dom.startAllDropdown.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-start-all]');
    if (!btn) return;
    const mode = btn.getAttribute('data-start-all');
    const labels = {
      unfinished: '仅补跑未完成项',
      detect: '全部仅检测',
      render: '全部仅渲染',
    };
    closeStartAllMenu();
    runBatchJobs(null, mode, labels[mode] || mode);
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('#startAllGroup')) closeStartAllMenu();
  });

  dom.btnStopAll.addEventListener('click', async () => {
    try {
      const res = await api('/api/jobs/cancel-all', { method: 'POST' });
      showToast(`已停止 ${res.cancelled} 个任务`, 'warn');
      await loadData();
    } catch (err) {
      showToast(`停止失败: ${err.message}`, 'error');
    }
  });

  dom.btnRefresh.addEventListener('click', () => loadData());
  dom.btnUpload.addEventListener('click', () => dom.fileInput.click());
  dom.fileInput.addEventListener('change', async (e) => {
    await uploadFiles(e.target.files);
    e.target.value = '';
  });

  // Drag & drop upload
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) {
      dragDepth += 1;
      dom.dropOverlay.hidden = false;
    }
  });
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dom.dropOverlay.hidden = true;
  });
  window.addEventListener('dragover', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) e.preventDefault();
  });
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    dragDepth = 0;
    dom.dropOverlay.hidden = true;
    if (e.dataTransfer?.files?.length) {
      await uploadFiles(e.dataTransfer.files);
    }
  });

  // Search, sort, filter
  dom.searchInput.addEventListener('input', (e) => {
    state.search = e.target.value;
    dom.btnClearSearch.hidden = !state.search;
    renderList();
  });

  dom.btnClearSearch.addEventListener('click', () => {
    state.search = '';
    dom.searchInput.value = '';
    dom.btnClearSearch.hidden = true;
    renderList();
    dom.searchInput.focus();
  });

  dom.sortSelect.addEventListener('change', (e) => {
    state.sort = e.target.value;
    renderList();
  });

  dom.filterPills.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    state.filter = btn.getAttribute('data-filter');
    dom.filterPills.querySelectorAll('button[data-filter]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    renderList();
  });

  // Jobs panel actions
  dom.jobsToggle.addEventListener('click', () => {
    state.jobsCollapsed = !state.jobsCollapsed;
    renderJobs();
  });

  dom.btnClearFinishedJobs.addEventListener('click', async () => {
    try {
      const res = await api('/api/jobs/clear-finished', { method: 'POST' });
      showToast(`已清空 ${res.cleared} 条历史记录`, 'ok');
      await loadData();
    } catch (err) {
      showToast(`清空记录失败: ${err.message}`, 'error');
    }
  });

  async function handleJobAction(action, jobId) {
    try {
      if (action === 'cancel') {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
        showToast('已取消任务', 'warn');
      } else if (action === 'delete') {
        await api(`/api/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
      }
      await loadData();
    } catch (err) {
      showToast(`操作失败: ${err.message}`, 'error');
    }
  }

  dom.jobsList.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-job-action]');
    if (!btn) return;
    handleJobAction(btn.getAttribute('data-job-action'), btn.getAttribute('data-job-id'));
  });

  // Batch selection & actions
  dom.selectAllCheckbox.addEventListener('change', () => {
    const filtered = getFilteredVideos();
    if (dom.selectAllCheckbox.checked) {
      for (const v of filtered) state.selectedIds.add(v.id);
    } else {
      for (const v of filtered) state.selectedIds.delete(v.id);
    }
    renderList();
  });

  dom.btnClearSelection.addEventListener('click', () => {
    state.selectedIds.clear();
    state.lastCheckedId = null;
    renderList();
  });

  dom.btnBatchStart.addEventListener('click', () => {
    runBatchJobs(Array.from(state.selectedIds), 'pipeline', '开始选中 (检测+渲染)');
  });
  dom.btnBatchDetect.addEventListener('click', () => {
    runBatchJobs(Array.from(state.selectedIds), 'detect', '批量检测');
  });
  dom.btnBatchRender.addEventListener('click', () => {
    runBatchJobs(Array.from(state.selectedIds), 'render', '批量渲染');
  });
  dom.btnBatchReset.addEventListener('click', () => {
    handleResetVideos(Array.from(state.selectedIds));
  });
  dom.btnBatchDelete.addEventListener('click', () => {
    handleDeleteVideos(Array.from(state.selectedIds));
  });

  // Delegated video card events (checkbox + Shift range select + action buttons)
  dom.videoList.addEventListener('click', async (e) => {
    const jobBtn = e.target.closest('[data-job-action]');
    if (jobBtn) {
      handleJobAction(jobBtn.getAttribute('data-job-action'), jobBtn.getAttribute('data-job-id'));
      return;
    }

    const cb = e.target.closest('input[data-select-id]');
    if (cb) {
      const id = cb.getAttribute('data-select-id');
      const filtered = getFilteredVideos();
      if (e.shiftKey && state.lastCheckedId && state.lastCheckedId !== id) {
        const ids = filtered.map((v) => v.id);
        const i1 = ids.indexOf(state.lastCheckedId);
        const i2 = ids.indexOf(id);
        if (i1 !== -1 && i2 !== -1) {
          const [lo, hi] = i1 < i2 ? [i1, i2] : [i2, i1];
          for (let i = lo; i <= hi; i += 1) {
            if (cb.checked) state.selectedIds.add(ids[i]);
            else state.selectedIds.delete(ids[i]);
          }
        }
      } else if (cb.checked) {
        state.selectedIds.add(id);
      } else {
        state.selectedIds.delete(id);
      }
      state.lastCheckedId = id;
      renderList();
      return;
    }

    const actionBtn = e.target.closest('button[data-action]');
    if (!actionBtn) return;
    const action = actionBtn.getAttribute('data-action');
    const id = actionBtn.getAttribute('data-id');

    try {
      if (action === 'detect') {
        await api(`/api/videos/${encodeURIComponent(id)}/detect`, { method: 'POST' });
        showToast(`已将 ${id} 加入检测队列`, 'ok');
        await loadData();
      } else if (action === 'render') {
        await api(`/api/videos/${encodeURIComponent(id)}/render`, { method: 'POST' });
        showToast(`已将 ${id} 加入渲染队列`, 'ok');
        await loadData();
      } else if (action === 'reset') {
        await handleResetVideos([id]);
      } else if (action === 'delete') {
        await handleDeleteVideos([id]);
      }
    } catch (err) {
      showToast(`操作失败: ${err.message}`, 'error');
    }
  });

  loadData();
  setInterval(() => loadData(true), 3000);
})();
