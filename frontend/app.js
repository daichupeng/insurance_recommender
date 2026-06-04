/* ── State ──────────────────────────────────────────────────────── */

let state = {
  messages: [],
  user_profile: null,
  intent_confirmed: false,
  is_sufficient: false,
  missing_fields: [],
  sufficiency_reason: '',
  turn_count: 0,
  mode: 'conversation',  // 'conversation' | 'comparison'
};

let policyCards = {};      // policy_name → card DOM element
let policyData  = {};      // policy_name → raw policy card data
let recommendStarted = false;

// Compare state
let selectedPolicies = new Set();  // policy_name strings
let compareSessionId = null;
let compareEvtSource = null;

// Simulator state
let simState = {
  policyName: null,
  inputSchema: [],
  outputSchema: [],
  annualPremium: null,
  totalPremium: null,
  sumAssured: null,
};

/* ── DOM refs ───────────────────────────────────────────────────── */

const app          = document.getElementById('app');
const messagesEl   = document.getElementById('messages');
const chatForm     = document.getElementById('chat-form');
const userInput    = document.getElementById('user-input');
const sendBtn      = document.getElementById('send-btn');
const typingEl     = document.getElementById('typing-indicator');
const resultsPanel = document.getElementById('results-panel');
const statusBar    = document.querySelector('.status-bar');
const statusText   = document.getElementById('status-text');
const policyGrid   = document.getElementById('policy-grid');
const resultsCount = document.getElementById('results-count');

// Compare bar
const compareBar     = document.getElementById('compare-bar');
const compareCount   = document.getElementById('compare-count');
const compareBtn     = document.getElementById('compare-btn');

compareBtn.addEventListener('click', startComparison);

// Simulator drawer
const simDrawer      = document.getElementById('sim-drawer');
const simDrawerTitle = document.getElementById('sim-drawer-title');
const simDrawerBody  = document.getElementById('sim-drawer-body');
const simDrawerClose = document.getElementById('sim-drawer-close');

simDrawerClose.addEventListener('click', closeSimDrawer);

/* ── Boot ───────────────────────────────────────────────────────── */

document.addEventListener('DOMContentLoaded', () => {
  autoGrow(userInput);
  appendMessage('assistant', 'Hi! I can help you find life insurance in Singapore. What are you looking for?');
  userInput.focus();
});

/* ── Auto-grow textarea ─────────────────────────────────────────── */

function autoGrow(el) {
  el.addEventListener('input', () => {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
  });
}

/* ── Form submit ────────────────────────────────────────────────── */

chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = userInput.value.trim();
  if (!text || sendBtn.disabled) return;

  appendMessage('user', text);
  userInput.value = '';
  userInput.style.height = 'auto';

  // ── Comparison mode: deliver answer to waiting engine ──────────
  if (state.mode === 'comparison') {
    setLoading(true);
    try {
      await fetch('/compare/reply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: compareSessionId, text }),
      });
    } catch {
      appendMessage('assistant', 'Failed to send reply. Please try again.');
    }
    setLoading(false);
    userInput.focus();
    return;
  }

  // ── Conversation mode: hard lock once recommendation started ───
  if (state.is_sufficient) return;

  state.messages.push({ role: 'user', content: text });
  setLoading(true);

  try {
    const res = await callChat();
    const wasSufficient = state.is_sufficient;
    applyState(res);

    if (!wasSufficient) {
      appendMessage('assistant', res.reply);
    }

    if (res.is_sufficient && !recommendStarted) {
      recommendStarted = true;
      lockInput();
      startRecommendation(res.user_profile);
    }
  } catch {
    appendMessage('assistant', 'Something went wrong. Please try again.');
  }

  setLoading(false);
  if (!state.is_sufficient) userInput.focus();
});

/* ── Enter to submit (Shift+Enter = newline) ────────────────────── */

userInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

/* ── API: chat ──────────────────────────────────────────────────── */

async function callChat() {
  const { mode, ...chatPayload } = state;  // strip client-only fields
  const res = await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(chatPayload),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function applyState(res) {
  state.messages           = res.messages;
  state.user_profile       = res.user_profile;
  state.intent_confirmed   = res.intent_confirmed ?? state.intent_confirmed;
  state.is_sufficient      = res.is_sufficient;
  state.missing_fields     = res.missing_fields;
  state.sufficiency_reason = res.sufficiency_reason;
  state.turn_count         = res.turn_count;
}

function lockInput() {
  userInput.disabled = true;
  userInput.readOnly = true;
  userInput.placeholder = 'Searching for policies…';
  sendBtn.disabled = true;
}

/* ── Recommendation engine via SSE ──────────────────────────────── */

function startRecommendation(profile) {
  // Reveal right panel with animation
  resultsPanel.classList.remove('hidden');
  // Tiny delay so 'hidden' removal + CSS transition fires properly
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      app.classList.add('split');
    });
  });

  const profileParam = encodeURIComponent(JSON.stringify(profile || {}));
  const evtSource = new EventSource(`/recommend/stream?profile=${profileParam}`);

  evtSource.addEventListener('status', (e) => {
    statusText.textContent = e.data;
  });

  evtSource.addEventListener('policy', (e) => {
    const policy = JSON.parse(e.data);
    renderPolicyCard(policy);
    const count = Object.keys(policyCards).length;
    resultsCount.textContent = `${count} found`;
  });

  evtSource.addEventListener('key_info', (e) => {
    const { policy_name, key_info, pros, cons } = JSON.parse(e.data);
    renderKeyInfo(policy_name, key_info, pros || [], cons || []);
  });

  evtSource.addEventListener('done', (e) => {
    const data = JSON.parse(e.data);
    statusText.textContent = `Done — ${data.count} policies found`;
    statusBar.classList.add('done');
    resultsCount.textContent = `${data.count} found`;
    evtSource.close();
  });

  evtSource.addEventListener('error', (e) => {
    try {
      const { message } = JSON.parse(e.data);
      statusText.textContent = `Error: ${message}`;
    } catch {
      statusText.textContent = 'An error occurred.';
    }
    statusBar.classList.add('done');
    evtSource.close();
  });

  evtSource.onerror = () => {
    if (evtSource.readyState === EventSource.CLOSED) return;
    statusText.textContent = 'Connection lost.';
    statusBar.classList.add('done');
    evtSource.close();
  };
}

/* ── Render a policy card ───────────────────────────────────────── */

function renderPolicyCard(policy) {
  const key = policy.policy_name;
  if (policyCards[key]) return;  // dedup

  // Store raw data for the simulator (premium, sum_assured)
  policyData[key] = policy;

  const roi     = policy.roi ?? 0;
  const roiCls  = roi > 0 ? 'roi-positive' : roi < 0 ? 'roi-negative' : 'roi-zero';
  const roiText = roi === 0 ? 'N/A' : `${roi > 0 ? '+' : ''}${roi.toFixed(1)}%`;

  const initial  = getInitial(policy.insurer || policy.policy_name);
  const avatarBg = stringToColor(policy.insurer || policy.policy_name);

  const pdfHtml = policy.pdf_url
    ? `<a class="pdf-link" href="${escHtml(policy.pdf_url)}" target="_blank" rel="noopener">Policy PDF</a>`
    : '';

  const card = document.createElement('div');
  card.className = 'policy-card';
  card.style.animationDelay = `${Object.keys(policyCards).length * 60}ms`;
  card.dataset.policyName = key;

  card.innerHTML = `
    <div class="card-header">
      <div class="card-select-wrap">
        <input type="checkbox" class="card-checkbox" data-policy="${escHtml(key)}" aria-label="Select for comparison" />
      </div>
      <div class="card-avatar" style="background:${avatarBg}">${escHtml(initial)}</div>
      <div class="card-name-block">
        <div class="card-policy-name">${escHtml(policy.policy_name)}</div>
        <div class="card-insurer">${escHtml(policy.insurer || '')}</div>
      </div>
    </div>
    <div class="card-stats">
      <div class="stat">
        <div class="stat-label">Annual Premium</div>
        <div class="stat-value">${escHtml(policy.annual_premium || 'N/A')}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Total Premium</div>
        <div class="stat-value">${escHtml(policy.total_premium || 'N/A')}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Coverage</div>
        <div class="stat-value">${escHtml(String(policy.coverage_term_years || 'N/A'))} yrs</div>
      </div>
      <div class="stat">
        <div class="stat-label">ROI</div>
        <div class="stat-value ${roiCls}">${roiText}</div>
      </div>
    </div>
    <div class="card-footer">
      <span class="card-badge">${escHtml(policy.credit_rating || 'N/A')}</span>
      ${pdfHtml}
      <button class="sim-btn" data-policy="${escHtml(key)}">Simulator</button>
    </div>
    <div class="key-info-section">
      <div class="key-info-loading">Retrieving coverage details…</div>
    </div>
  `;

  // Wire the Simulator button
  card.querySelector('.sim-btn').addEventListener('click', () => openSimulator(key));

  // Wire the selection checkbox
  card.querySelector('.card-checkbox').addEventListener('change', (e) => {
    if (e.target.checked) {
      if (selectedPolicies.size >= 5) {
        e.target.checked = false;
        return;
      }
      selectedPolicies.add(key);
      card.classList.add('selected');
    } else {
      selectedPolicies.delete(key);
      card.classList.remove('selected');
    }
    updateCompareBar();
  });

  policyCards[key] = card;
  policyGrid.appendChild(card);
}

/* ── Render key info into an existing card ──────────────────────── */

function renderKeyInfo(policyName, keyInfo, pros, cons) {
  const card = policyCards[policyName];
  if (!card) return;
  const section = card.querySelector('.key-info-section');
  if (!section) return;

  const hasPros = pros && pros.length > 0;
  const hasCons = cons && cons.length > 0;

  if (!hasPros && !hasCons) {
    section.innerHTML = '<div class="key-info-loading" style="color:var(--text-tertiary)">No coverage details available.</div>';
    return;
  }

  let html = '<div class="pros-cons">';

  if (hasPros) {
    html += '<div class="pros-col">';
    html += '<div class="pros-cons-label pros-label">Pros</div>';
    html += '<ul class="pros-cons-list">';
    for (const p of pros) {
      html += `<li class="pro-item">${escHtml(p)}</li>`;
    }
    html += '</ul></div>';
  }

  if (hasCons) {
    html += '<div class="cons-col">';
    html += '<div class="pros-cons-label cons-label">Cons</div>';
    html += '<ul class="pros-cons-list">';
    for (const c of cons) {
      html += `<li class="con-item">${escHtml(c)}</li>`;
    }
    html += '</ul></div>';
  }

  html += '</div>';
  section.innerHTML = html;
}

/* ── Message helpers ────────────────────────────────────────────── */

function appendMessage(role, text) {
  const wrap = document.createElement('div');
  wrap.className = `message ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'message-bubble';
  bubble.textContent = text;
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return bubble;
}

/* ── Loading state ──────────────────────────────────────────────── */

function setLoading(on) {
  sendBtn.disabled = on;
  userInput.disabled = on;
  typingEl.classList.toggle('hidden', !on);
  if (on) messagesEl.scrollTop = messagesEl.scrollHeight;
}

/* ── Utilities ──────────────────────────────────────────────────── */

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getInitial(name) {
  const words = (name || '').split(/\s+/).filter(Boolean);
  if (words.length >= 2) return (words[0][0] + words[1][0]).toUpperCase();
  return (words[0] || '?')[0].toUpperCase();
}

function stringToColor(str) {
  // Deterministic pastel-ish accent from insurer name
  const palette = [
    '#0071e3', '#5856d6', '#ff2d55', '#ff9500',
    '#34c759', '#5ac8fa', '#af52de', '#ff3b30',
  ];
  let hash = 0;
  for (let i = 0; i < str.length; i++) hash = str.charCodeAt(i) + ((hash << 5) - hash);
  return palette[Math.abs(hash) % palette.length];
}

/* ── Compare bar ────────────────────────────────────────────────── */

function updateCompareBar() {
  const n = selectedPolicies.size;
  if (n >= 2) {
    compareBar.classList.remove('hidden');
    compareCount.textContent = `${n} selected`;
    compareBtn.disabled = false;
  } else {
    compareBar.classList.add('hidden');
  }
  // Disable unchecked checkboxes once 5 are selected
  const atMax = n >= 5;
  document.querySelectorAll('.card-checkbox').forEach(cb => {
    if (!cb.checked) cb.disabled = atMax;
  });
}

async function startComparison() {
  if (selectedPolicies.size < 2) return;

  // Close any existing comparison session
  if (compareEvtSource) { compareEvtSource.close(); compareEvtSource = null; }

  compareBtn.disabled = true;
  compareSessionId = crypto.randomUUID();

  // Unlock and switch to comparison mode
  userInput.disabled = false;
  userInput.readOnly = false;
  userInput.placeholder = 'Answer the questions below…';
  sendBtn.disabled = false;
  state.mode = 'comparison';

  appendMessage('assistant', `Starting comparison for: ${[...selectedPolicies].join(', ')}…`);

  // Start the session on the server
  try {
    const res = await fetch('/compare/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: compareSessionId,
        policy_names: [...selectedPolicies],
        user_profile: state.user_profile,
      }),
    });
    if (!res.ok) {
      const { detail } = await res.json().catch(() => ({}));
      appendMessage('assistant', `Could not start comparison: ${detail || res.status}`);
      _resetCompareMode();
      return;
    }
  } catch (err) {
    appendMessage('assistant', `Network error starting comparison: ${err}`);
    _resetCompareMode();
    return;
  }

  // Open SSE stream
  compareEvtSource = new EventSource(`/compare/stream?session_id=${compareSessionId}`);

  compareEvtSource.addEventListener('status', (e) => {
    // Silently swallow status updates (engine already said "Starting…")
  });

  compareEvtSource.addEventListener('ask_user', (e) => {
    const { question } = JSON.parse(e.data);
    appendMessage('assistant', question);
    setLoading(false);
    userInput.focus();
  });

  compareEvtSource.addEventListener('result', (e) => {
    const { text } = JSON.parse(e.data);
    const bubble = appendMessage('assistant', text);
    if (bubble) bubble.classList.add('comparison-result');
  });

  compareEvtSource.addEventListener('done', () => {
    compareEvtSource.close();
    compareEvtSource = null;
    _resetCompareMode();
    appendMessage('assistant', 'Comparison complete. You can select new policies to compare again.');
  });

  compareEvtSource.addEventListener('error', (e) => {
    let msg = 'An error occurred during comparison.';
    try { msg = JSON.parse(e.data).message; } catch {}
    appendMessage('assistant', `Comparison error: ${msg}`);
    compareEvtSource.close();
    compareEvtSource = null;
    _resetCompareMode();
  });

  compareEvtSource.onerror = () => {
    if (compareEvtSource && compareEvtSource.readyState === EventSource.CLOSED) return;
    appendMessage('assistant', 'Connection lost during comparison.');
    if (compareEvtSource) { compareEvtSource.close(); compareEvtSource = null; }
    _resetCompareMode();
  };
}

function _resetCompareMode() {
  state.mode = 'conversation';
  compareSessionId = null;
  compareBtn.disabled = false;
  // Re-lock input (recommendation is done, no further conversation needed)
  lockInput();
}

/* ── Simulator ──────────────────────────────────────────────────── */

function openSimulator(policyName) {
  const btn = policyCards[policyName]?.querySelector('.sim-btn');

  simState.policyName = policyName;
  simDrawerTitle.textContent = `Claim Simulator — ${policyName}`;
  simDrawer.classList.add('open');

  // Show building spinner
  simDrawerBody.innerHTML = `
    <div class="sim-building">
      <div class="sim-building-spinner"></div>
      <span id="sim-status-text">Initialising claim retriever…</span>
    </div>`;

  if (btn) {
    btn.disabled = true;
    btn.classList.add('building');
    btn.innerHTML = `<span class="sim-btn-spinner"></span> Building…`;
  }

  const p = policyData[policyName] || {};
  const params = new URLSearchParams({
    policy_name: policyName,
    annual_premium: p.annual_premium || '',
    total_premium:  p.total_premium  || '',
    sum_assured:    p.sum_assured    || state.user_profile?.sum_assured || 0,
  });

  const evtSource = new EventSource(`/simulator/build?${params}`);

  evtSource.addEventListener('status', (e) => {
    const el = document.getElementById('sim-status-text');
    if (el) el.textContent = e.data;
  });

  evtSource.addEventListener('schemas', (e) => {
    const data = JSON.parse(e.data);
    simState.inputSchema   = data.input_schema  || [];
    simState.outputSchema  = data.output_schema || [];
    simState.annualPremium = data.annual_premium || null;
    simState.totalPremium  = data.total_premium  || null;
    simState.sumAssured    = data.sum_assured    || null;
  });

  evtSource.addEventListener('done', () => {
    evtSource.close();
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('building');
      btn.innerHTML = 'Simulator';
    }
    renderSimForm();
  });

  evtSource.addEventListener('error', (e) => {
    evtSource.close();
    let msg = 'An error occurred.';
    try { msg = JSON.parse(e.data).message; } catch {}
    simDrawerBody.innerHTML = `<div class="sim-error">${escHtml(msg)}</div>`;
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('building');
      btn.innerHTML = 'Simulator';
    }
  });

  evtSource.onerror = () => {
    if (evtSource.readyState === EventSource.CLOSED) return;
    evtSource.close();
    simDrawerBody.innerHTML = `<div class="sim-error">Connection lost while building simulator.</div>`;
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('building');
      btn.innerHTML = 'Simulator';
    }
  };
}

function closeSimDrawer() {
  simDrawer.classList.remove('open');
}

// Keys that should be locked to values from the recommendation step
const LOCKED_KEYS = new Set(['premium', 'annual_premium', 'sum_assured', 'sum_insured', 'coverage_amount']);

function renderSimForm() {
  const schema = simState.inputSchema;
  if (!schema.length) {
    simDrawerBody.innerHTML = `<div class="sim-error">No input schema returned by the simulator.</div>`;
    return;
  }

  // Determine which fields to lock and their pre-filled values
  function lockedValue(field) {
    const k = (field.key || '').toLowerCase();
    if (k.includes('annual_premium') || k === 'annual_premium') return simState.annualPremium;
    if (k.includes('total_premium')  || k === 'total_premium')  return simState.totalPremium;
    if (k.includes('sum_assured') || k.includes('sum_insured') || k.includes('coverage_amount'))
      return simState.sumAssured;
    // Also check by presence of 'premium' broadly only if we have the value
    if (k.includes('premium') && simState.annualPremium) return simState.annualPremium;
    return null;
  }

  function buildFieldHtml(field) {
    const locked = lockedValue(field);
    const val = locked !== null && locked !== undefined && locked !== '' && locked !== 0
      ? locked
      : (field.default ?? '');

    const isLocked = locked !== null && locked !== undefined && locked !== '' && locked !== 0;

    if (field.type === 'select' && Array.isArray(field.options)) {
      const opts = field.options.map(o =>
        `<option value="${escHtml(String(o.value))}"${String(val) === String(o.value) ? ' selected' : ''}>${escHtml(o.label)}</option>`
      ).join('');
      return `<select name="${escHtml(field.key)}" ${isLocked ? 'disabled' : ''}>${opts}</select>`;
    }
    if (field.type === 'boolean') {
      return `<select name="${escHtml(field.key)}">
        <option value="true"${val === true || val === 'true' ? ' selected' : ''}>Yes</option>
        <option value="false"${val === false || val === 'false' ? ' selected' : ''}>No</option>
      </select>`;
    }
    const inputType = field.type === 'integer' ? 'number' : (field.type === 'number' ? 'number' : 'text');
    return `<input type="${inputType}" name="${escHtml(field.key)}" value="${escHtml(String(val))}" ${isLocked ? 'readonly' : ''} />`;
  }

  let fieldsHtml = schema.map(field => `
    <div class="sim-field">
      <label>${escHtml(field.label || field.key)}</label>
      ${buildFieldHtml(field)}
    </div>`).join('');

  simDrawerBody.innerHTML = `
    <form class="sim-form" id="sim-form">
      <div>
        <div class="sim-section-label">Inputs</div>
        <div class="sim-fields">${fieldsHtml}</div>
      </div>
      <button type="submit" class="sim-run-btn">Calculate</button>
    </form>
    <div id="sim-results-area"></div>`;

  document.getElementById('sim-form').addEventListener('submit', runSimulator);
}

async function runSimulator(e) {
  e.preventDefault();
  const form    = e.target;
  const runBtn  = form.querySelector('.sim-run-btn');
  runBtn.disabled = true;
  runBtn.textContent = 'Calculating…';

  const inputs = {};
  for (const field of simState.inputSchema) {
    const el = form.elements[field.key];
    if (!el) continue;
    const raw = el.value;
    if (field.type === 'number' || field.type === 'integer') {
      inputs[field.key] = raw === '' ? (field.default ?? 0) : Number(raw);
    } else if (field.type === 'boolean') {
      inputs[field.key] = raw === 'true';
    } else {
      inputs[field.key] = raw;
    }
  }

  try {
    const res = await fetch('/simulator/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ policy_name: simState.policyName, inputs }),
    });
    const data = await res.json();
    renderSimResults(data);
  } catch (err) {
    document.getElementById('sim-results-area').innerHTML =
      `<div class="sim-error">Request failed: ${escHtml(String(err))}</div>`;
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = 'Calculate';
  }
}

function renderSimResults(data) {
  const area = document.getElementById('sim-results-area');
  if (!area) return;

  if (data.error) {
    area.innerHTML = `<div class="sim-error">${escHtml(data.error)}</div>`;
    return;
  }

  const outputSchema = simState.outputSchema;
  let cardsHtml = '';
  let notesHtml = '';

  for (const field of outputSchema) {
    const val = data[field.key];
    if (field.key === 'notes' || field.type === 'text') {
      if (val) notesHtml = `<div class="sim-notes">${escHtml(String(val))}</div>`;
      continue;
    }
    const numVal = Number(val);
    const isZero = numVal === 0 || val === null || val === undefined;
    const display = isZero ? '—' : (
      typeof numVal === 'number' && !isNaN(numVal)
        ? `$${numVal.toLocaleString('en-SG', {minimumFractionDigits: 0, maximumFractionDigits: 2})}`
        : escHtml(String(val ?? '—'))
    );
    const valCls = isZero ? 'zero' : 'money';
    cardsHtml += `
      <div class="sim-output-card">
        <div class="sim-output-label">${escHtml(field.label || field.key)}</div>
        <div class="sim-output-value ${valCls}">${display}</div>
        ${field.description ? `<div class="sim-output-desc">${escHtml(field.description)}</div>` : ''}
      </div>`;
  }

  area.innerHTML = `
    <div class="sim-results">
      <div class="sim-results-label">Results</div>
      <div class="sim-output-grid">${cardsHtml}</div>
      ${notesHtml}
    </div>`;
}

