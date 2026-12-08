import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cors from 'cors';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const OLLAMA_BASE_URL = (process.env.OLLAMA_BASE_URL || 'http://localhost:11434').replace(/\/+$/, '');
const DEFAULT_CHAT_MODEL = process.env.OLLAMA_CHAT_MODEL || 'qwen2.5:latest';

const VECTOR_STORE_PATH = path.join(__dirname, 'data', 'vector_store.json');
const TOP_K = 4;
// Umbral calibrado para vectores dispersos TF-IDF + similitud coseno (control anti-alucinación)
const SIMILARITY_THRESHOLD = 0.12;

const PRIORITY_MODELS = [
  'qwen2.5:latest',
  'qwen2.5-coder:1.5b',
  'qwen2.5-coder:latest',
  'llama2-uncensored:latest'
];

const MODEL_DESCRIPTIONS = {
  'qwen2.5:latest': 'Principal · Equilibrado y preciso (Por defecto)',
  'qwen2.5-coder:1.5b': 'Ultrarrápido · Bajo consumo de RAM',
  'qwen2.5-coder:latest': 'Avanzado · Alta precisión estructurada',
  'llama2-uncensored:latest': 'Alternativo · Llama 2 Local'
};

/**
 * Stopwords en español idénticas al motor de ingesta TF-IDF.
 */
const SPANISH_STOPWORDS = new Set([
  'a', 'al', 'algo', 'algun', 'alguna', 'algunas', 'alguno', 'algunos', 'ante', 'antes',
  'aquel', 'aquella', 'aquellas', 'aquello', 'aquellos', 'aqui', 'asi', 'aun', 'aunque',
  'bajo', 'bien', 'buen', 'buena', 'buenas', 'bueno', 'buenos', 'cada', 'casi', 'como',
  'con', 'contra', 'cual', 'cuales', 'cualquier', 'cuando', 'cuanta', 'cuantas', 'cuanto',
  'cuantos', 'cuya', 'cuyas', 'cuyo', 'cuyos', 'de', 'debe', 'deben', 'debo', 'decir',
  'del', 'desde', 'dia', 'dias', 'dime', 'donde', 'dos', 'durante', 'e', 'el', 'ella',
  'ellas', 'ello', 'ellos', 'en', 'entre', 'era', 'eran', 'eres', 'es', 'esa', 'esas',
  'ese', 'eso', 'esos', 'esta', 'estaba', 'estado', 'estan', 'estar', 'estas', 'este',
  'esto', 'estos', 'estoy', 'favor', 'fue', 'fueron', 'gracias', 'ha', 'haber', 'habia',
  'hace', 'hacen', 'hacer', 'hacia', 'han', 'hasta', 'hay', 'hola', 'hoy', 'ir', 'la',
  'las', 'le', 'les', 'lo', 'los', 'mas', 'me', 'mediante', 'mi', 'mis', 'misma', 'mismo',
  'muy', 'nada', 'necesita', 'necesitan', 'necesito', 'ni', 'ningun', 'ninguna', 'no',
  'noches', 'nos', 'nosotros', 'nuestra',
  'nuestro', 'o', 'otra', 'otras', 'otro', 'otros', 'para', 'pero', 'pide', 'piden',
  'poco', 'poder', 'por', 'porque', 'puede', 'pueden', 'puedo', 'pues', 'que', 'quien',
  'quienes', 'quiero', 'quisiera', 'saber', 'se', 'sea', 'sean', 'segun', 'ser', 'sera',
  'si', 'sido', 'siempre', 'sin', 'sino', 'sobre', 'solo', 'somos', 'son', 'soy', 'su',
  'sus', 'tal', 'tambien', 'tan', 'tanta', 'tanto', 'tardes', 'te', 'tener', 'tengo',
  'tiene', 'tienen', 'toda', 'todas', 'todo', 'todos', 'tras', 'tu', 'tus', 'u', 'un',
  'una', 'unas', 'uno', 'unos', 'usted', 'ustedes', 'va', 'van', 'voy', 'y', 'ya', 'yo'
]);

/**
 * Sinónimos frecuentes en consultas estudiantiles para enriquecer la recuperación léxica.
 */
const QUERY_SYNONYMS = {
  cuesta: ['costo', 'cuota'],
  cuestan: ['costo', 'cuota'],
  precio: ['costo', 'cuota'],
  pagar: ['pago', 'cuota'],
  abren: ['horario', 'atencion'],
  cierran: ['horario', 'atencion'],
  abre: ['horario', 'atencion'],
  reponer: ['reposicion'],
  perdi: ['extravio', 'reposicion'],
  extraviada: ['extravio', 'reposicion']
};

function normalizeSingular(word) {
  if (word.length <= 3 || /^\d+$/.test(word)) return word;
  if (word.endsWith('ciones')) return `${word.slice(0, -6)}cion`;
  if (word.endsWith('siones')) return `${word.slice(0, -6)}sion`;
  if (word.endsWith('ces') && word.length > 4) return `${word.slice(0, -3)}z`;
  if (word.endsWith('es') && !/[aeiou]es$/.test(word) && word.length > 4) {
    return word.slice(0, -2);
  }
  if (word.endsWith('s') && /[aeiou]s$/.test(word) && !word.endsWith('ss')) {
    return word.slice(0, -1);
  }
  return word;
}

function stemSpanish(word) {
  if (word.length < 5 || /^\d+$/.test(word)) return word;

  let w = word.replace(/r(me|te|se|nos|lo|la|los|las)$/, 'r');

  if (w.startsWith('reinscri')) return 'reinscri';
  if (w.startsWith('inscri')) return 'inscri';

  const suffixes = [
    'amientos', 'imientos', 'amiento', 'imiento', 'aciones', 'iciones',
    'acion', 'icion', 'ancias', 'encias', 'ancia', 'encia', 'idades',
    'idad', 'mente', 'adoras', 'adores', 'adora', 'ador', 'antes', 'ante',
    'ables', 'ibles', 'able', 'ible', 'istas', 'ista', 'ando', 'iendo',
    'aron', 'ieron', 'arse', 'erse', 'irse', 'ar', 'er', 'ir'
  ];

  for (const suffix of suffixes) {
    if (w.endsWith(suffix) && w.length - suffix.length >= 4) {
      return w.slice(0, -suffix.length);
    }
  }

  return w;
}

/**
 * Tokeniza y normaliza una consulta en español devolviendo características en vocabulario
 * y conteo de palabras completamente ajenas al dominio (OOV).
 */
function analyzeSpanishQuery(text, vocabIndexMap) {
  const clean = String(text || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ');

  const rawTokens = clean.split(/\s+/).filter((t) => t.length >= 2);
  const inVocabFeatures = [];
  const unknownWords = [];

  for (const rawToken of rawTokens) {
    if (SPANISH_STOPWORDS.has(rawToken)) continue;

    const candidates = [rawToken, ...(QUERY_SYNONYMS[rawToken] || [])];
    let matchedAny = false;

    for (const candidate of candidates) {
      if (SPANISH_STOPWORDS.has(candidate)) continue;
      const singular = normalizeSingular(candidate);
      if (SPANISH_STOPWORDS.has(singular) || singular.length < 2) continue;

      const stem = stemSpanish(singular);
      const stemKey = stem.length >= 4 && stem !== singular ? `#${stem}` : null;

      if (vocabIndexMap.has(singular)) {
        inVocabFeatures.push(singular);
        matchedAny = true;
      }
      if (stemKey && vocabIndexMap.has(stemKey)) {
        inVocabFeatures.push(stemKey);
        matchedAny = true;
      }
    }

    if (!matchedAny) {
      unknownWords.push(rawToken);
    }
  }

  return { inVocabFeatures, unknownWords };
}

/**
 * Calcula el vector TF-IDF normalizado (L2) de la consulta contra el vocabulario del índice.
 */
function computeQueryTfIdfVector(questionText, vocabIndexMap, idfValues, totalDocs = 15) {
  const { inVocabFeatures, unknownWords } = analyzeSpanishQuery(questionText, vocabIndexMap);
  const vector = new Array(idfValues.length).fill(0);
  if (inVocabFeatures.length === 0) return vector;

  const termCounts = new Map();
  for (const term of inVocabFeatures) {
    termCounts.set(term, (termCounts.get(term) || 0) + 1);
  }

  const unknownCounts = new Map();
  for (const unk of unknownWords) {
    unknownCounts.set(unk, (unknownCounts.get(unk) || 0) + 1);
  }

  const oovIdf = Math.log(totalDocs + 1) + 1;
  let normSquared = 0;

  for (const [term, count] of termCounts.entries()) {
    const idx = vocabIndexMap.get(term);
    const tf = 1 + Math.log(count);
    const weight = tf * idfValues[idx];
    vector[idx] = weight;
    normSquared += weight * weight;
  }

  for (const count of unknownCounts.values()) {
    const tf = 1 + Math.log(count);
    const oovWeight = tf * oovIdf;
    normSquared += oovWeight * oovWeight;
  }

  const norm = Math.sqrt(normSquared);
  if (norm > 0) {
    for (let i = 0; i < vector.length; i++) {
      if (vector[i] !== 0) {
        vector[i] = vector[i] / norm;
      }
    }
  }

  return vector;
}

const app = express();

app.use(cors());
app.use(express.json({ limit: '100kb' }));
app.use(express.static(path.join(__dirname, 'public')));

// Caché en memoria del vector store con recarga automática si cambia el archivo
let cachedVectorStore = null;
let cachedMtimeMs = 0;

/**
 * Carga data/vector_store.json con su vocabulario e IDF en memoria.
 */
async function loadVectorStore() {
  try {
    const stats = await fs.stat(VECTOR_STORE_PATH);
    if (cachedVectorStore && stats.mtimeMs === cachedMtimeMs) {
      return cachedVectorStore;
    }

    const raw = await fs.readFile(VECTOR_STORE_PATH, 'utf-8');
    const parsed = JSON.parse(raw);
    const documents = Array.isArray(parsed) ? parsed : parsed.documents;
    const vocabulary = Array.isArray(parsed.vocabulary) ? parsed.vocabulary : null;
    const idf = Array.isArray(parsed.idf) ? parsed.idf : null;

    if (!Array.isArray(documents) || documents.length === 0 || !vocabulary || !idf) {
      throw new Error(
        'El archivo vector_store.json no tiene el formato TF-IDF esperado. Ejecuta "npm run ingest" para regenerarlo.'
      );
    }

    const vocabIndexMap = new Map(vocabulary.map((term, idx) => [term, idx]));

    cachedVectorStore = {
      metadata: parsed.metadata || {
        engine: 'tfidf-cosine-es',
        embedModel: 'tfidf-local-es',
        totalFragments: documents.length
      },
      vocabulary,
      idf,
      vocabIndexMap,
      documents
    };
    cachedMtimeMs = stats.mtimeMs;
    return cachedVectorStore;
  } catch (err) {
    if (err.code === 'ENOENT') {
      return null;
    }
    throw err;
  }
}

/**
 * Calcula la similitud coseno entre el vector de consulta (normalizado L2 en el espacio
 * completo consulta ∪ vocabulario) y el vector TF-IDF normalizado L2 del documento.
 */
function cosineSimilarity(queryVec, docVec) {
  if (!Array.isArray(queryVec) || !Array.isArray(docVec) || queryVec.length !== docVec.length || queryVec.length === 0) {
    return 0;
  }

  let dotProduct = 0;
  let normDocSq = 0;

  for (let i = 0; i < queryVec.length; i++) {
    const q = queryVec[i];
    const d = docVec[i];
    if (d !== 0) {
      normDocSq += d * d;
      if (q !== 0) {
        dotProduct += q * d;
      }
    }
  }

  if (dotProduct === 0 || normDocSq === 0) return 0;
  return dotProduct / Math.sqrt(normDocSq);
}

/**
 * Construye el mensaje estándar cuando la consulta no se encuentra en documentos oficiales.
 */
function buildNotFoundMessage() {
  return (
    'Esta información no se encuentra en los documentos oficiales disponibles en el sistema. ' +
    'Para evitar proporcionarte datos inexactos, te sugerimos acudir directamente al **Departamento de Control Escolar** ' +
    '(Planta Baja del Edificio Administrativo, lunes a viernes de 08:30 a 14:00 h y de 16:00 a 19:30 h) ' +
    'o comunicarte al correo oficial `controlescolar@instituto.edu.mx`.'
  );
}

/**
 * GET /api/models
 * Verifica estado de Ollama, lista y prioriza modelos disponibles e informa estado del índice RAG.
 */
app.get('/api/models', async (_req, res) => {
  const vectorStore = await loadVectorStore().catch(() => null);
  const vectorStoreStatus = {
    ready: Boolean(vectorStore),
    totalFragments: vectorStore ? vectorStore.documents.length : 0,
    embedModel: vectorStore?.metadata?.embedModel || 'tfidf-local-es'
  };

  try {
    const response = await fetch(`${OLLAMA_BASE_URL}/api/tags`, {
      method: 'GET',
      signal: AbortSignal.timeout(5000)
    });

    if (!response.ok) {
      throw new Error(`Ollama respondió con código HTTP ${response.status}`);
    }

    const data = await response.json();
    const installedRaw = Array.isArray(data.models) ? data.models : [];
    const installedMap = new Map(installedRaw.map((m) => [m.name, m]));

    // Ordenar poniendo primero los modelos prioritarios instalados y después el resto
    const orderedNames = [
      ...PRIORITY_MODELS.filter((name) => installedMap.has(name)),
      ...installedRaw
        .map((m) => m.name)
        .filter((name) => !PRIORITY_MODELS.includes(name))
    ];

    const models = orderedNames.map((name) => {
      const meta = installedMap.get(name);
      const sizeGb = meta?.size ? `${(meta.size / (1024 ** 3)).toFixed(1)} GB` : null;
      return {
        name,
        label: MODEL_DESCRIPTIONS[name] ? `${name} — ${MODEL_DESCRIPTIONS[name]}` : name,
        size: sizeGb,
        prioritized: PRIORITY_MODELS.includes(name)
      };
    });

    const activeDefault = installedMap.has(DEFAULT_CHAT_MODEL)
      ? DEFAULT_CHAT_MODEL
      : (models[0]?.name || DEFAULT_CHAT_MODEL);

    return res.json({
      online: true,
      status: 'online',
      message: 'Conectado a Ollama correctamente.',
      ollamaBaseUrl: OLLAMA_BASE_URL,
      defaultModel: activeDefault,
      embedModel: vectorStoreStatus.embedModel,
      vectorStore: vectorStoreStatus,
      models
    });
  } catch (error) {
    return res.status(200).json({
      online: false,
      status: 'offline',
      message: `No se detectó conexión con Ollama en ${OLLAMA_BASE_URL}. Inicia el servicio local antes de consultar.`,
      ollamaBaseUrl: OLLAMA_BASE_URL,
      defaultModel: DEFAULT_CHAT_MODEL,
      embedModel: vectorStoreStatus.embedModel,
      vectorStore: vectorStoreStatus,
      models: PRIORITY_MODELS.map((name) => ({
        name,
        label: MODEL_DESCRIPTIONS[name] ? `${name} — ${MODEL_DESCRIPTIONS[name]}` : name,
        size: null,
        prioritized: true
      })),
      errorDetail: error.message
    });
  }
});

/**
 * POST /api/chat
 * Endpoint principal con validación estricta, recuperación TF-IDF + similitud coseno y generación controlada.
 */
app.post('/api/chat', async (req, res) => {
  const startTime = Date.now();

  const rawQuestion = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
  const selectedModel =
    typeof req.body?.model === 'string' && req.body.model.trim().length > 0
      ? req.body.model.trim()
      : DEFAULT_CHAT_MODEL;

  // 1. Validación estricta de entrada
  if (!rawQuestion) {
    return res.status(400).json({
      error: 'La pregunta no puede estar vacía. Por favor escribe tu consulta sobre trámites escolares.'
    });
  }

  if (rawQuestion.length < 5) {
    return res.status(400).json({
      error: 'La pregunta es demasiado corta (mínimo 5 caracteres).'
    });
  }

  if (rawQuestion.length > 400) {
    return res.status(400).json({
      error: `La pregunta supera el límite permitido de 400 caracteres (actual: ${rawQuestion.length}).`
    });
  }

  try {
    // 2. Cargar índice vectorial TF-IDF
    const vectorStore = await loadVectorStore();
    if (!vectorStore) {
      return res.status(503).json({
        error: 'La base vectorial aún no existe. Ejecuta "npm run ingest" para indexar los documentos oficiales.'
      });
    }

    // 3. Vectorizar la pregunta localmente mediante TF-IDF en español (sin /api/embed)
    const queryVector = computeQueryTfIdfVector(
      rawQuestion,
      vectorStore.vocabIndexMap,
      vectorStore.idf,
      vectorStore.documents.length
    );

    // 4. Calcular similitud coseno contra todos los fragmentos y elegir Top 4
    const scoredFragments = vectorStore.documents
      .map((doc) => ({
        ...doc,
        score: cosineSimilarity(queryVector, doc.embedding)
      }))
      .sort((a, b) => b.score - a.score);

    const topFragments = scoredFragments.slice(0, TOP_K);
    const maxSimilarity = topFragments[0]?.score ?? 0;

    // 5. Control anti-alucinación por umbral de similitud coseno TF-IDF
    if (maxSimilarity < SIMILARITY_THRESHOLD) {
      return res.json({
        answer: buildNotFoundMessage(),
        modelUsed: selectedModel,
        foundInDocs: false,
        sources: [],
        latencyMs: Date.now() - startTime
      });
    }

    // Filtrar dentro del Top 4 los fragmentos con relevancia significativa (> 0.08)
    const minSecondaryScore = Math.max(0.08, maxSimilarity * 0.35);
    const relevantFragments = topFragments.filter((frag) => frag.score >= minSecondaryScore);

    const contextText = relevantFragments
      .map(
        (frag, idx) =>
          `[FRAGMENTO ${idx + 1} | Documento: ${frag.document} | Sección: ${frag.section} | Página: ${frag.page}]\n${frag.content}`
      )
      .join('\n\n');

    const systemPrompt = `Eres el "Asistente Oficial de Trámites Escolares". Tu única función es orientar a estudiantes sobre trámites administrativos y académicos basándote EXCLUSIVAMENTE en los fragmentos oficiales proporcionados a continuación.

REGLAS ESTRICTAS E INQUEBRANTABLES:
1. Responde ÚNICAMENTE con la información contenida en los FRAGMENTOS OFICIALES. Prohibido usar conocimiento externo o suponer datos.
2. NUNCA inventes fechas, costos, requisitos, porcentajes, correos, teléfonos ni procedimientos que no estén explícitos en los fragmentos.
3. Redacta en español claro, cordial y directo, utilizando viñetas (-) o pasos numerados (1., 2., 3.) para facilitar la lectura.
4. Si la pregunta del usuario NO tiene relación con trámites escolares o el dato específico solicitado NO aparece en ninguno de los fragmentos proporcionados, responde ÚNICAMENTE con la etiqueta exacta [FUERA_DE_DOCUMENTOS] al inicio seguida de una breve indicación de que el dato no figura en los documentos oficiales y que debe acudir a Control Escolar.

FRAGMENTOS OFICIALES:
${contextText}`;

    // 6. Llamar a ${OLLAMA_BASE_URL}/api/chat (stream: false, temperature: 0.2)
    const chatResponse = await fetch(`${OLLAMA_BASE_URL}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: selectedModel,
        stream: false,
        options: {
          temperature: 0.2
        },
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: rawQuestion }
        ]
      }),
      signal: AbortSignal.timeout(120000)
    });

    if (!chatResponse.ok) {
      const errText = await chatResponse.text().catch(() => '');
      throw new Error(`Ollama /api/chat devolvió HTTP ${chatResponse.status}: ${errText}`);
    }

    const chatData = await chatResponse.json();
    let answerText = (chatData?.message?.content || '').trim();

    if (!answerText) {
      throw new Error('El modelo de Ollama devolvió una respuesta vacía.');
    }

    // Verificar si el modelo detectó que la consulta no está respaldada por los fragmentos
    let foundInDocs = true;
    if (answerText.includes('[FUERA_DE_DOCUMENTOS]')) {
      foundInDocs = false;
      answerText = answerText.replace(/\[FUERA_DE_DOCUMENTOS\]/g, '').trim();
      if (!answerText) {
        answerText = buildNotFoundMessage();
      }
    }

    const sources = foundInDocs
      ? relevantFragments.map((frag) => ({
          document: frag.document,
          section: frag.section,
          page: frag.page
        }))
      : [];

    return res.json({
      answer: answerText,
      modelUsed: selectedModel,
      foundInDocs,
      sources,
      latencyMs: Date.now() - startTime
    });
  } catch (error) {
    console.error('[ERROR /api/chat]:', error.message);

    const isConnectionError =
      error.cause?.code === 'ECONNREFUSED' ||
      error.name === 'TimeoutError' ||
      /fetch failed|ECONNREFUSED/i.test(error.message);

    if (isConnectionError) {
      return res.status(503).json({
        error: `No fue posible comunicarse con el servidor de modelos en ${OLLAMA_BASE_URL}. Verifica que esté encendido y con el modelo cargado.`
      });
    }

    return res.status(500).json({
      error: `Ocurrió un error al procesar tu consulta con IA: ${error.message}`
    });
  }
});

// Manejo de JSON malformado en peticiones
app.use((err, _req, res, next) => {
  if (err instanceof SyntaxError && 'body' in err) {
    return res.status(400).json({ error: 'El formato JSON enviado es inválido.' });
  }
  return next(err);
});

app.listen(PORT, () => {
  console.log('==========================================================');
  console.log(' Asistente de Trámites Escolares IA - Servidor Activo');
  console.log('==========================================================');
  console.log(`• Interfaz Web  : http://localhost:${PORT}`);
  console.log(`• Ollama API    : ${OLLAMA_BASE_URL}`);
  console.log(`• Modelo Chat   : ${DEFAULT_CHAT_MODEL}`);
  console.log('• Motor Vector  : TF-IDF + Similitud Coseno (Local JS)');
  console.log('==========================================================');
});
