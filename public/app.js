const MIN_QUESTION_LEN = 5;
const MAX_QUESTION_LEN = 400;
const STORAGE_MODEL_KEY = 'tramites_ia_selected_model';

// Referencias del DOM
const ollamaStatusBadge = document.getElementById('ollamaStatusBadge');
const ollamaStatusText = document.getElementById('ollamaStatusText');
const refreshStatusBtn = document.getElementById('refreshStatusBtn');
const modelSelect = document.getElementById('modelSelect');
const ragBadge = document.getElementById('ragBadge');
const clearChatBtn = document.getElementById('clearChatBtn');
const systemAlert = document.getElementById('systemAlert');
const systemAlertTitle = document.getElementById('systemAlertTitle');
const systemAlertMessage = document.getElementById('systemAlertMessage');
const quickChips = document.getElementById('quickChips');
const chatMessages = document.getElementById('chatMessages');
const chatForm = document.getElementById('chatForm');
const questionInput = document.getElementById('questionInput');
const sendBtn = document.getElementById('sendBtn');
const validationMessage = document.getElementById('validationMessage');
const charCounter = document.getElementById('charCounter');
const inputBox = questionInput.closest('.input-box');

let isSending = false;
const initialWelcomeHTML = chatMessages.innerHTML;

/**
 * Escapa caracteres HTML para evitar inyección XSS antes de formatear texto.
 */
function escapeHtml(raw) {
  return String(raw)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Aplica formato enriquecido ligero (negritas y código en línea) sobre texto ya escapado.
 */
function formatInline(escapedText) {
  return escapedText
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

/**
 * Convierte texto con viñetas, listas numeradas y párrafos en HTML semántico y seguro.
 */
function renderFormattedAnswer(text) {
  const lines = String(text || '').split(/\r?\n/);
  const htmlParts = [];
  let currentListType = null; // 'ul' | 'ol' | null

  const closeOpenList = () => {
    if (currentListType) {
      htmlParts.push(`</${currentListType}>`);
      currentListType = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();

    if (!line) {
      closeOpenList();
      continue;
    }

    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      closeOpenList();
      htmlParts.push(`<p><strong>${formatInline(escapeHtml(headingMatch[1]))}</strong></p>`);
      continue;
    }

    const bulletMatch = line.match(/^[-*•]\s+(.+)$/);
    if (bulletMatch) {
      if (currentListType !== 'ul') {
        closeOpenList();
        currentListType = 'ul';
        htmlParts.push('<ul>');
      }
      htmlParts.push(`<li>${formatInline(escapeHtml(bulletMatch[1]))}</li>`);
      continue;
    }

    const orderedMatch = line.match(/^\d+[.)]\s+(.+)$/);
    if (orderedMatch) {
      if (currentListType !== 'ol') {
        closeOpenList();
        currentListType = 'ol';
        htmlParts.push('<ol>');
      }
      htmlParts.push(`<li>${formatInline(escapeHtml(orderedMatch[1]))}</li>`);
      continue;
    }

    closeOpenList();
    htmlParts.push(`<p>${formatInline(escapeHtml(line))}</p>`);
  }

  closeOpenList();
  return htmlParts.join('') || `<p>${formatInline(escapeHtml(text))}</p>`;
}

/**
 * Ajusta automáticamente la altura del textarea conforme escribe el usuario.
 */
function autoResizeTextarea() {
  questionInput.style.height = 'auto';
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 120)}px`;
}

/**
 * Desplaza suavemente el contenedor de mensajes al final.
 */
function scrollToBottom() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Muestra u oculta una alerta institucional en la parte superior.
 */
function showSystemAlert(title, message) {
  systemAlertTitle.textContent = title;
  systemAlertMessage.textContent = message;
  systemAlert.classList.remove('hidden');
}

function hideSystemAlert() {
  systemAlert.classList.add('hidden');
}

/**
 * Consulta GET /api/models para verificar conexión con Ollama, modelos instalados e índice RAG.
 */
async function checkOllamaAndModels() {
  ollamaStatusBadge.className = 'status-pill status-checking';
  ollamaStatusText.textContent = 'Verificando Ollama…';

  try {
    const res = await fetch('/api/models');
    const data = await res.json();

    // Poblar selector de modelos
    if (Array.isArray(data.models) && data.models.length > 0) {
      const savedModel = localStorage.getItem(STORAGE_MODEL_KEY);
      modelSelect.innerHTML = '';

      for (const item of data.models) {
        const opt = document.createElement('option');
        opt.value = item.name;
        opt.textContent = item.size ? `${item.label} (${item.size})` : item.label;
        modelSelect.appendChild(opt);
      }

      const availableNames = data.models.map((m) => m.name);
      if (savedModel && availableNames.includes(savedModel)) {
        modelSelect.value = savedModel;
      } else if (data.defaultModel && availableNames.includes(data.defaultModel)) {
        modelSelect.value = data.defaultModel;
      }
    }

    // Actualizar estado del índice vectorial RAG
    if (data.vectorStore?.ready) {
      ragBadge.textContent = `Índice RAG: ${data.vectorStore.totalFragments} fragmentos`;
      ragBadge.classList.remove('rag-missing');
    } else {
      ragBadge.textContent = 'Índice RAG: pendiente (npm run ingest)';
      ragBadge.classList.add('rag-missing');
    }

    // Actualizar estado de conexión de Ollama
    if (data.online) {
      ollamaStatusBadge.className = 'status-pill status-online';
      ollamaStatusText.textContent = 'Ollama Conectado';

      if (!data.vectorStore?.ready) {
        showSystemAlert(
          'Falta generar el índice vectorial RAG',
          'Ollama está activo, pero aún no existe data/vector_store.json. Ejecuta "npm run ingest" en la terminal antes de realizar consultas.'
        );
      } else {
        hideSystemAlert();
      }
    } else {
      ollamaStatusBadge.className = 'status-pill status-offline';
      ollamaStatusText.textContent = 'Ollama Desconectado';
      showSystemAlert(
        'Servicio local de Ollama no detectado',
        data.message || 'Verifica que Ollama esté encendido en tu equipo ejecutando "ollama serve".'
      );
    }
  } catch (_err) {
    ollamaStatusBadge.className = 'status-pill status-offline';
    ollamaStatusText.textContent = 'Servidor sin conexión';
    showSystemAlert(
      'No se pudo contactar al servidor backend',
      'Asegúrate de que el servidor Node.js esté activo ejecutando "npm start".'
    );
  }
}

/**
 * Valida la longitud de la pregunta y devuelve un mensaje de error o cadena vacía si es válida.
 */
function validateQuestion(rawValue) {
  const trimmed = rawValue.trim();
  if (!trimmed) {
    return 'Por favor escribe una pregunta antes de enviar.';
  }
  if (trimmed.length < MIN_QUESTION_LEN) {
    return `La consulta debe tener al menos ${MIN_QUESTION_LEN} caracteres.`;
  }
  if (trimmed.length > MAX_QUESTION_LEN) {
    return `La consulta no puede superar los ${MAX_QUESTION_LEN} caracteres.`;
  }
  return '';
}

/**
 * Actualiza el contador de caracteres en vivo.
 */
function updateCharacterCounter() {
  const len = questionInput.value.trim().length;
  charCounter.textContent = `${len} / ${MAX_QUESTION_LEN}`;

  charCounter.classList.remove('limit-warning', 'limit-exceeded');
  if (len > MAX_QUESTION_LEN) {
    charCounter.classList.add('limit-exceeded');
  } else if (len >= MAX_QUESTION_LEN - 40) {
    charCounter.classList.add('limit-warning');
  }

  if (validationMessage.textContent && len >= MIN_QUESTION_LEN && len <= MAX_QUESTION_LEN) {
    validationMessage.textContent = '';
    inputBox.classList.remove('input-invalid');
  }
}

/**
 * Agrega un mensaje del estudiante al historial visual.
 */
function appendUserMessage(questionText) {
  const article = document.createElement('article');
  article.className = 'message message-user';
  article.innerHTML = `
    <div class="message-avatar" aria-hidden="true">TÚ</div>
    <div class="message-body">
      <div class="message-header">
        <span class="message-author">Estudiante</span>
      </div>
      <div class="message-content">
        <p>${escapeHtml(questionText)}</p>
      </div>
    </div>
  `;
  chatMessages.appendChild(article);
  scrollToBottom();
}

/**
 * Crea un bloque temporal de carga mientras Ollama ejecuta embedding + generación.
 */
function appendLoadingIndicator(modelName) {
  const article = document.createElement('article');
  article.className = 'message message-assistant';
  article.innerHTML = `
    <div class="message-avatar" aria-hidden="true">IA</div>
    <div class="message-body">
      <div class="typing-indicator">
        <div class="typing-dots" aria-hidden="true">
          <span></span><span></span><span></span>
        </div>
        <span>Consultando documentos oficiales con <strong>${escapeHtml(modelName)}</strong>…</span>
      </div>
    </div>
  `;
  chatMessages.appendChild(article);
  scrollToBottom();
  return article;
}

/**
 * Deduplica fuentes documentales idénticas (documento + sección + página).
 */
function deduplicateSources(sources) {
  if (!Array.isArray(sources)) return [];
  const seen = new Set();
  const unique = [];

  for (const src of sources) {
    const key = `${src.document}|${src.section}|${src.page}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(src);
    }
  }
  return unique;
}

/**
 * Renderiza la respuesta estandarizada de POST /api/chat con fuentes, modelo y latencia.
 */
function appendAssistantResponse(payload) {
  const { answer, modelUsed, foundInDocs, sources, latencyMs } = payload;
  const uniqueSources = deduplicateSources(sources);
  const latencyFormatted =
    typeof latencyMs === 'number'
      ? latencyMs >= 1000
        ? `${(latencyMs / 1000).toFixed(2)} s (${latencyMs} ms)`
        : `${latencyMs} ms`
      : null;

  const verificationBadge = foundInDocs
    ? '<span class="badge badge-verified">✓ Respaldado en documentos oficiales</span>'
    : '<span class="badge badge-unverified">! Dato no localizado en documentos · Acudir a Control Escolar</span>';

  let sourcesHTML = '';
  if (foundInDocs && uniqueSources.length > 0) {
    const itemsHTML = uniqueSources
      .map(
        (src) => `
          <div class="source-item">
            <span aria-hidden="true">📘</span>
            <span class="source-doc">${escapeHtml(src.document)}</span>
            <span>— ${escapeHtml(src.section)}</span>
            <span class="source-page">Pág. ${escapeHtml(src.page)}</span>
          </div>
        `
      )
      .join('');

    sourcesHTML = `
      <div class="sources-box">
        <div class="sources-title">Fuentes oficiales consultadas (${uniqueSources.length})</div>
        <div class="sources-list">${itemsHTML}</div>
      </div>
    `;
  }

  const article = document.createElement('article');
  article.className = 'message message-assistant';
  article.innerHTML = `
    <div class="message-avatar" aria-hidden="true">IA</div>
    <div class="message-body">
      <div class="message-header">
        <span class="message-author">Asistente de Control Escolar</span>
        ${verificationBadge}
      </div>
      <div class="message-content">
        ${renderFormattedAnswer(answer)}
      </div>
      <div class="message-meta-footer">
        ${sourcesHTML}
        <div class="meta-tags">
          <span class="meta-chip">Modelo: ${escapeHtml(modelUsed || modelSelect.value)}</span>
          ${latencyFormatted ? `<span class="meta-chip">Latencia: ${escapeHtml(latencyFormatted)}</span>` : ''}
        </div>
      </div>
    </div>
  `;

  chatMessages.appendChild(article);
  scrollToBottom();
}

/**
 * Renderiza un mensaje de error amigable dentro de la conversación.
 */
function appendErrorMessage(errorMessage) {
  const article = document.createElement('article');
  article.className = 'message message-assistant';
  article.innerHTML = `
    <div class="message-avatar" aria-hidden="true">IA</div>
    <div class="message-body">
      <div class="message-header">
        <span class="message-author">Sistema</span>
        <span class="badge badge-error">Error de comunicación</span>
      </div>
      <div class="message-content">
        <p>${escapeHtml(errorMessage)}</p>
      </div>
    </div>
  `;
  chatMessages.appendChild(article);
  scrollToBottom();
}

/**
 * Envía la pregunta a POST /api/chat gestionando estados de interfaz.
 */
async function submitQuestion(rawQuestion) {
  if (isSending) return;

  const validationError = validateQuestion(rawQuestion);
  if (validationError) {
    validationMessage.textContent = validationError;
    inputBox.classList.add('input-invalid');
    questionInput.focus();
    return;
  }

  validationMessage.textContent = '';
  inputBox.classList.remove('input-invalid');

  const cleanQuestion = rawQuestion.trim();
  const chosenModel = modelSelect.value || 'qwen2.5:latest';

  isSending = true;
  sendBtn.disabled = true;
  questionInput.disabled = true;

  appendUserMessage(cleanQuestion);

  questionInput.value = '';
  autoResizeTextarea();
  updateCharacterCounter();

  const loadingNode = appendLoadingIndicator(chosenModel);

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: cleanQuestion,
        model: chosenModel
      })
    });

    const data = await response.json().catch(() => ({}));
    loadingNode.remove();

    if (!response.ok) {
      appendErrorMessage(data.error || `Error inesperado del servidor (HTTP ${response.status}).`);
      if (response.status === 503) {
        checkOllamaAndModels();
      }
      return;
    }

    appendAssistantResponse(data);
  } catch (_err) {
    loadingNode.remove();
    appendErrorMessage(
      'No fue posible conectar con el servidor. Verifica tu conexión local y que el servicio esté ejecutándose.'
    );
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    questionInput.disabled = false;
    questionInput.focus();
  }
}

// Eventos de interfaz
chatForm.addEventListener('submit', (event) => {
  event.preventDefault();
  submitQuestion(questionInput.value);
});

questionInput.addEventListener('input', () => {
  autoResizeTextarea();
  updateCharacterCounter();
});

questionInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    submitQuestion(questionInput.value);
  }
});

quickChips.addEventListener('click', (event) => {
  const chip = event.target.closest('.chip-btn');
  if (!chip || isSending) return;

  const presetQuestion = chip.getAttribute('data-question');
  if (presetQuestion) {
    submitQuestion(presetQuestion);
  }
});

modelSelect.addEventListener('change', () => {
  localStorage.setItem(STORAGE_MODEL_KEY, modelSelect.value);
});

refreshStatusBtn.addEventListener('click', () => {
  checkOllamaAndModels();
});

clearChatBtn.addEventListener('click', () => {
  if (isSending) return;
  chatMessages.innerHTML = initialWelcomeHTML;
  validationMessage.textContent = '';
  inputBox.classList.remove('input-invalid');
});

// Inicialización al cargar la página
updateCharacterCounter();
checkOllamaAndModels();
