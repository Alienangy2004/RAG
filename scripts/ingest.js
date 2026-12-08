import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

const SOURCE_FILE = path.join(ROOT_DIR, 'data', 'documentos_oficiales.json');
const OUTPUT_FILE = path.join(ROOT_DIR, 'data', 'vector_store.json');

/**
 * Lista de stopwords en español (artículos, preposiciones, pronombres y muletillas de consulta).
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
  'muy', 'nada', 'ni', 'ningun', 'ninguna', 'no', 'noches', 'nos', 'nosotros', 'nuestra',
  'nuestro', 'o', 'otra', 'otras', 'otro', 'otros', 'para', 'pero', 'pide', 'piden',
  'poco', 'poder', 'por', 'porque', 'puede', 'pueden', 'puedo', 'pues', 'que', 'quien',
  'quienes', 'quiero', 'quisiera', 'saber', 'se', 'sea', 'sean', 'segun', 'ser', 'sera',
  'si', 'sido', 'siempre', 'sin', 'sino', 'sobre', 'solo', 'somos', 'son', 'soy', 'su',
  'sus', 'tal', 'tambien', 'tan', 'tanta', 'tanto', 'tardes', 'te', 'tener', 'tengo',
  'tiene', 'tienen', 'toda', 'todas', 'todo', 'todos', 'tras', 'tu', 'tus', 'u', 'un',
  'una', 'unas', 'uno', 'unos', 'usted', 'ustedes', 'va', 'van', 'voy', 'y', 'ya', 'yo'
]);

/**
 * Normaliza plurales regulares en español para unificar singular/plural.
 */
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

/**
 * Extrae una raíz morfológica ligera en español para conectar verbos y sustantivos
 * (ej. "titularme" / "titulacion" -> "titul", "inscribirme" / "inscripcion" -> "inscri").
 */
function stemSpanish(word) {
  if (word.length < 5 || /^\d+$/.test(word)) return word;

  let w = word;

  // Quitar pronombres enclíticos en infinitivos (ej. titularme -> titular, inscribirse -> inscribir)
  w = w.replace(/r(me|te|se|nos|lo|la|los|las)$/, 'r');

  // Unificar familias frecuentes de trámites escolares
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
 * Tokeniza texto en español: minúsculas, elimina acentos/diacríticos, filtra stopwords
 * y genera términos normalizados junto con su raíz morfológica.
 */
function tokenizeSpanish(text) {
  const clean = String(text || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ');

  const rawTokens = clean.split(/\s+/).filter((t) => t.length >= 2);
  const features = [];

  for (const token of rawTokens) {
    if (SPANISH_STOPWORDS.has(token)) continue;

    const singular = normalizeSingular(token);
    if (SPANISH_STOPWORDS.has(singular) || singular.length < 2) continue;

    features.push(singular);

    const stem = stemSpanish(singular);
    if (stem.length >= 4 && stem !== singular) {
      features.push(`#${stem}`);
    }
  }

  return features;
}

/**
 * Construye los tokens de un documento ponderando con mayor peso el título de la sección
 * para mejorar la precisión semántica del vector TF-IDF.
 */
function tokenizeDocument(doc) {
  const sectionTokens = tokenizeSpanish(doc.section);
  const docNameTokens = tokenizeSpanish(String(doc.document || '').replace(/\.pdf$/i, '').replace(/_/g, ' '));
  const contentTokens = tokenizeSpanish(doc.content);

  // Triple peso a la sección oficial y peso simple al nombre del documento y contenido
  return [
    ...sectionTokens,
    ...sectionTokens,
    ...sectionTokens,
    ...docNameTokens,
    ...contentTokens
  ];
}

/**
 * Calcula un vector TF-IDF normalizado (norma L2 = 1) dado una lista de tokens,
 * el mapa de vocabulario y el arreglo IDF del corpus.
 */
function computeTfIdfVector(tokens, vocabIndexMap, idfValues) {
  const vector = new Array(idfValues.length).fill(0);
  if (tokens.length === 0) return vector;

  const termCounts = new Map();
  for (const token of tokens) {
    if (vocabIndexMap.has(token)) {
      termCounts.set(token, (termCounts.get(token) || 0) + 1);
    }
  }

  let normSquared = 0;
  for (const [term, count] of termCounts.entries()) {
    const idx = vocabIndexMap.get(term);
    // TF sublineal: 1 + ln(frecuencia) multiplicado por IDF suavizado
    const tf = 1 + Math.log(count);
    const weight = tf * idfValues[idx];
    vector[idx] = weight;
    normSquared += weight * weight;
  }

  const norm = Math.sqrt(normSquared);
  if (norm > 0) {
    for (let i = 0; i < vector.length; i++) {
      if (vector[i] !== 0) {
        vector[i] = Number((vector[i] / norm).toFixed(6));
      }
    }
  }

  return vector;
}

async function main() {
  const startedAt = Date.now();
  console.log('==========================================================');
  console.log(' Ingesta RAG Local (TF-IDF + Coseno) - Trámites Escolares');
  console.log('==========================================================');
  console.log(`• Motor Vector  : TF-IDF Español Puro (sin /api/embed)`);
  console.log(`• Fuente        : ${SOURCE_FILE}`);

  // 1. Leer fragmentos oficiales
  const rawContent = await fs.readFile(SOURCE_FILE, 'utf-8');
  const documents = JSON.parse(rawContent);

  if (!Array.isArray(documents) || documents.length === 0) {
    throw new Error('El archivo documentos_oficiales.json está vacío o no tiene formato de arreglo.');
  }

  console.log(`• Fragmentos    : ${documents.length} documentos cargados\n`);

  // 2. Tokenizar documentos y construir vocabulario + frecuencia documental (DF)
  const docTokensList = documents.map((doc) => tokenizeDocument(doc));
  const docFreqMap = new Map();

  for (const tokens of docTokensList) {
    const uniqueTerms = new Set(tokens);
    for (const term of uniqueTerms) {
      docFreqMap.set(term, (docFreqMap.get(term) || 0) + 1);
    }
  }

  const vocabulary = Array.from(docFreqMap.keys()).sort();
  const vocabIndexMap = new Map(vocabulary.map((term, index) => [term, index]));
  const totalDocs = documents.length;

  // IDF suavizado: ln((N + 1) / (df + 1)) + 1
  const idf = vocabulary.map((term) => {
    const df = docFreqMap.get(term) || 0;
    return Number((Math.log((totalDocs + 1) / (df + 1)) + 1).toFixed(6));
  });

  const dimensions = vocabulary.length;
  const indexedDocuments = [];

  // 3. Calcular vector TF-IDF normalizado para cada fragmento
  for (let i = 0; i < documents.length; i++) {
    const doc = documents[i];
    const progress = `[${String(i + 1).padStart(2, '0')}/${documents.length}]`;
    process.stdout.write(`${progress} Vectorizando "${doc.section}"... `);

    const embedding = computeTfIdfVector(docTokensList[i], vocabIndexMap, idf);

    indexedDocuments.push({
      id: doc.id,
      document: doc.document,
      section: doc.section,
      page: doc.page,
      content: doc.content,
      embedding
    });

    console.log(`OK (${dimensions} dims)`);
  }

  // 4. Guardar índice vectorial TF-IDF completo en data/vector_store.json
  const vectorStore = {
    metadata: {
      engine: 'tfidf-cosine-es',
      embedModel: 'tfidf-local-es',
      generatedAt: new Date().toISOString(),
      totalFragments: indexedDocuments.length,
      dimensions
    },
    vocabulary,
    idf,
    documents: indexedDocuments
  };

  const serializedJson = JSON.stringify(vectorStore, null, 2)
    .replace(
      /"embedding": \[\s+([\d.,eE+\-\s]+?)\s+\]/g,
      (_match, nums) => `"embedding": [${nums.replace(/\s+/g, ' ').trim()}]`
    )
    .replace(
      /"idf": \[\s+([\d.,eE+\-\s]+?)\s+\]/g,
      (_match, nums) => `"idf": [${nums.replace(/\s+/g, ' ').trim()}]`
    )
    .replace(
      /"vocabulary": \[\s+([\s\S]+?)\s+\],\n  "idf"/,
      (_match, items) => `"vocabulary": [${items.replace(/\s*\n\s*/g, ' ').trim()}],\n  "idf"`
    );

  await fs.writeFile(OUTPUT_FILE, serializedJson, 'utf-8');

  const elapsedMs = Date.now() - startedAt;
  console.log('\n==========================================================');
  console.log(' Índice vectorial TF-IDF guardado en: data/vector_store.json');
  console.log(` Total fragmentos: ${indexedDocuments.length} | Vocabulario: ${dimensions} términos | Tiempo: ${elapsedMs} ms`);
  console.log('==========================================================');
}

main().catch((error) => {
  console.error('\n[FALLO EN INGESTA]:', error.message);
  process.exit(1);
});
