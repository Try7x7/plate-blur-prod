(() => {
  'use strict';

  const TOKEN_KEY = 'videoblur_auth_token';

  function getAuthToken() {
    const urlToken = new URLSearchParams(window.location.search).get('token');
    if (urlToken) {
      try { localStorage.setItem(TOKEN_KEY, urlToken); } catch (_e) {}
      return urlToken;
    }
    try { return localStorage.getItem(TOKEN_KEY) || ''; } catch (_e) { return ''; }
  }

  function withTokenUrl(url) {
    const token = getAuthToken();
    if (!token) return url;
    const sep = url.includes('?') ? '&' : '?';
    return `${url}${sep}token=${encodeURIComponent(token)}`;
  }

  async function api(url, opts = {}) {
    const headers = new Headers(opts.headers || {});
    const token = getAuthToken();
    if (token && !headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${token}`);
    }
    const resp = await fetch(url, { ...opts, headers });
    if (!resp.ok) {
      let msg = `${resp.status} ${resp.statusText}`;
      try {
        const text = await resp.text();
        try {
          const parsed = JSON.parse(text);
          msg = parsed.detail || text || msg;
        } catch (_e) {
          msg = text || msg;
        }
      } catch (_e) {}
      throw new Error(msg);
    }
    const ct = resp.headers.get('content-type') || '';
    return ct.includes('application/json') ? resp.json() : resp.text();
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtTime(ts) {
    if (!ts) return '-';
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString('zh-CN', { hour12: false });
  }

  function fmtSize(bytes) {
    if (!bytes) return '';
    const units = ['B', 'KB', 'MB', 'GB'];
    let v = bytes;
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(i === 0 ? 0 : 1)}${units[i]}`;
  }

  function showToast(message, type = 'info', duration = 3200) {
    let container = document.getElementById('toastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toastContainer';
      container.className = 'toast-container';
      document.body.appendChild(container);
    }
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, duration);
  }

  function confirmDialog({ title, message, confirmText = '确认', cancelText = '取消', danger = false }) {
    return new Promise((resolve) => {
      let backdrop = document.getElementById('confirmModal');
      if (!backdrop) {
        backdrop = document.createElement('div');
        backdrop.id = 'confirmModal';
        backdrop.className = 'modal-backdrop';
        backdrop.innerHTML = `
          <div class="modal-box" role="dialog" aria-modal="true">
            <h3 class="modal-title" id="confirmTitle"></h3>
            <p class="modal-body" id="confirmBody"></p>
            <div class="modal-actions">
              <button type="button" id="confirmCancel"></button>
              <button type="button" id="confirmOk"></button>
            </div>
          </div>`;
        document.body.appendChild(backdrop);
      }

      const titleEl = backdrop.querySelector('#confirmTitle');
      const bodyEl = backdrop.querySelector('#confirmBody');
      const cancelBtn = backdrop.querySelector('#confirmCancel');
      const okBtn = backdrop.querySelector('#confirmOk');

      titleEl.textContent = title || '确认操作';
      bodyEl.textContent = message || '';
      cancelBtn.textContent = cancelText;
      okBtn.textContent = confirmText;
      okBtn.className = danger ? 'danger' : 'primary';

      backdrop.hidden = false;

      const cleanup = (result) => {
        backdrop.hidden = true;
        cancelBtn.onclick = null;
        okBtn.onclick = null;
        backdrop.onclick = null;
        document.removeEventListener('keydown', onKey);
        resolve(result);
      };

      const onKey = (e) => {
        if (e.key === 'Escape') cleanup(false);
        if (e.key === 'Enter') cleanup(true);
      };

      cancelBtn.onclick = () => cleanup(false);
      okBtn.onclick = () => cleanup(true);
      backdrop.onclick = (e) => {
        if (e.target === backdrop) cleanup(false);
      };
      document.addEventListener('keydown', onKey);
      okBtn.focus();
    });
  }

  window.VB = {
    api,
    withTokenUrl,
    escapeHtml,
    fmtTime,
    fmtSize,
    showToast,
    confirmDialog,
  };
})();
