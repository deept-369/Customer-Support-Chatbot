/* ═══════════════════════════════════════════════════
   Support AI — Chat Logic
═══════════════════════════════════════════════════ */

const chatMessages = document.getElementById('chatMessages');
const userInput    = document.getElementById('userInput');
const btnSend      = document.getElementById('btnSend');
const statusDot    = document.getElementById('statusDot');
const statusText   = document.getElementById('statusText');
const statusPill   = document.getElementById('statusPill');
const docList      = document.getElementById('docList');
const welcomeState = document.getElementById('welcomeState');

let isWaiting = false;   // block double-sends while bot is responding


/* ─── Status polling ────────────────────────────────────── */
function pollStatus() {
  fetch('/api/status')
    .then(r => r.json())
    .then(data => {
      const { state, message, documents } = data;

      // dot colour
      statusDot.className = 'status-indicator ' + state;

      // truncate long messages
      statusText.textContent = message.length > 60
        ? message.slice(0, 57) + '…'
        : message;

      // update send button
      if (state === 'ready') {
        btnSend.disabled = false;
        userInput.disabled = false;
        userInput.placeholder = 'Type your question…';
      } else {
        btnSend.disabled = true;
        userInput.disabled = true;
        userInput.placeholder = state === 'error'
          ? 'Error — see sidebar'
          : 'Please wait, loading models…';
      }

      // update doc list
      if (documents && documents.length > 0) {
        docList.innerHTML = documents.map(d => {
          const icon = d.endsWith('.pdf') ? '⬡' : d.endsWith('.docx') ? '⬢' : '⬟';
          return `<li class="doc-item">
            <span class="doc-icon">${icon}</span>
            <span class="doc-name" title="${d}">${d}</span>
          </li>`;
        }).join('');
      }

      // keep polling until ready or error
      if (state !== 'ready' && state !== 'error') {
        setTimeout(pollStatus, 1800);
      }
    })
    .catch(() => setTimeout(pollStatus, 3000));
}

pollStatus();


/* ─── Message rendering ─────────────────────────────────── */
function hideWelcome() {
  if (welcomeState && welcomeState.parentNode) {
    welcomeState.style.display = 'none';
  }
}

function appendUserMessage(text) {
  hideWelcome();
  const group = document.createElement('div');
  group.className = 'msg-group';
  group.innerHTML = `
    <div class="msg-row-user">
      <div class="msg-user">${escapeHTML(text)}</div>
    </div>`;
  chatMessages.appendChild(group);
  scrollBottom();
  return group;
}

function appendBotThinking() {
  const group = document.createElement('div');
  group.className = 'msg-group';
  group.innerHTML = `
    <div class="msg-row-bot">
      <div class="bot-avatar">◈</div>
      <div class="msg-bot-wrap">
        <div class="msg-bot thinking" id="thinkingBubble">
          <div class="thinking-dots">
            <span></span><span></span><span></span>
          </div>
        </div>
      </div>
    </div>`;
  chatMessages.appendChild(group);
  scrollBottom();
  return group;
}

function replaceBotThinking(group, answer, sources, elapsed) {
  const wrap = group.querySelector('.msg-bot-wrap');

  // Build source attribution line
  const uniqueSources = [...new Set(sources.map(s => s.source))];
  const srcLine = uniqueSources.length
    ? `<div class="msg-meta">
         <span class="msg-time">${elapsed}s</span>
         <button class="btn-sources" onclick="openModal(${group.dataset.idx})">
           ⊞ ${uniqueSources.length} source${uniqueSources.length > 1 ? 's' : ''}
         </button>
       </div>`
    : `<div class="msg-meta"><span class="msg-time">${elapsed}s</span></div>`;

  wrap.innerHTML = `
    <div class="msg-bot">${escapeHTML(answer)}</div>
    ${srcLine}`;

  // Store sources for modal
  group.dataset.sources = JSON.stringify(sources);
  scrollBottom();
}

/* ─── Send flow ─────────────────────────────────────────── */
async function sendMessage() {
  const text = userInput.value.trim();
  if (!text || isWaiting) return;

  isWaiting = true;
  btnSend.disabled = true;
  userInput.value = '';
  autoResize(userInput);

  // User bubble
  appendUserMessage(text);

  // Bot thinking bubble
  const botGroup = appendBotThinking();
  botGroup.dataset.idx = document.querySelectorAll('.msg-group').length - 1;

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();

    if (!res.ok) {
      replaceBotThinking(botGroup,
        data.error || 'Something went wrong. Please try again.', [], '—');
    } else {
      replaceBotThinking(botGroup, data.answer, data.sources, data.time);
    }
  } catch (err) {
    replaceBotThinking(botGroup,
      'Network error — is the server running?', [], '—');
  }

  isWaiting = false;
  btnSend.disabled = false;
  userInput.focus();
}

/* ─── Example chips ─────────────────────────────────────── */
function sendChip(btn) {
  userInput.value = btn.textContent;
  sendMessage();
}

/* ─── Source modal ──────────────────────────────────────── */
function openModal(idx) {
  const groups = document.querySelectorAll('.msg-group[data-sources]');
  // find by idx stored in data-idx
  const group = document.querySelector(`.msg-group[data-idx="${idx}"]`);
  if (!group) return;

  const sources = JSON.parse(group.dataset.sources || '[]');
  const body = document.getElementById('modalBody');
  body.innerHTML = sources.map((s, i) => `
    <div class="source-card">
      <div class="source-card-header">
        <span class="source-filename">📄 ${escapeHTML(s.source)}</span>
        <span class="source-score">score ${s.score}</span>
      </div>
      <p class="source-snippet">"${escapeHTML(s.snippet)}…"</p>
    </div>
  `).join('');

  document.getElementById('modalOverlay').classList.add('open');
}

function closeModal() {
  document.getElementById('modalOverlay').classList.remove('open');
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeModal();
});

/* ─── Re-index ──────────────────────────────────────────── */
function reindex() {
  const btn = document.getElementById('btnReindex');
  btn.textContent = '↺ Re-indexing…';
  btn.disabled = true;

  fetch('/api/reindex', { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      statusDot.className = 'status-indicator loading';
      statusText.textContent = 'Re-indexing documents…';
      btnSend.disabled = true;
      userInput.disabled = true;
      btn.textContent = '↺ Re-index Documents';
      btn.disabled = false;
      setTimeout(pollStatus, 1000);
    });
}

/* ─── Clear chat ────────────────────────────────────────── */
function clearChat() {
  chatMessages.innerHTML = '';
  // Re-add welcome state
  const ws = document.createElement('div');
  ws.className = 'welcome-state';
  ws.id = 'welcomeState';
  ws.innerHTML = `
    <div class="welcome-icon">◈</div>
    <h2 class="welcome-heading">How can I help you?</h2>
    <p class="welcome-sub">Ask a question and I'll search your documents for the answer.</p>
    <div class="example-chips">
      <button class="chip" onclick="sendChip(this)">What is the return policy?</button>
      <button class="chip" onclick="sendChip(this)">How long does shipping take?</button>
      <button class="chip" onclick="sendChip(this)">How do I contact support?</button>
    </div>`;
  chatMessages.appendChild(ws);
}

/* ─── Keyboard & textarea helpers ───────────────────────── */
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

function scrollBottom() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function escapeHTML(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/* Focus input on load */
window.addEventListener('load', () => userInput.focus());