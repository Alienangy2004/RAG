# DESARROLLO DE UNA APLICACIÓN WEB INTELIGENTE: DE LA INTEGRACIÓN DEL MODELO AL DESPLIEGUE EN LA NUBE

> **Proyecto:** Asistente de Trámites Escolares IA  
> **Arquitectura:** Aplicación Web Full-Stack (Node.js + Express + Vanilla ES Modules) con sistema **RAG (Retrieval-Augmented Generation)** basado en vectorización local **TF-IDF + Similitud Coseno** e inferencia con Modelos de Lenguaje Grande (**LLM**).

---

## 1. Investigación y Selección de la Problemática

### 1.1 Tres problemáticas actuales atendibles mediante Inteligencia Artificial

1. **Saturación en la atención de trámites administrativos y escolares (NLP + RAG):**  
   En instituciones de educación media superior y superior, los departamentos de Control Escolar reciben diariamente cientos de consultas repetitivas sobre requisitos de inscripción, costos de constancias, fechas de reinscripción, liberación de servicio social, residencias profesionales, becas y modalidades de titulación. Un asistente conversacional respaldado por *Retrieval-Augmented Generation (RAG)* permite responder al instante citando reglamentos oficiales vigentes.
2. **Análisis masivo de opiniones y reseñas de clientes en PyMEs (NLP / Análisis de Sentimientos):**  
   Las pequeñas y medianas empresas acumulan comentarios en redes sociales, encuestas y plataformas de comercio electrónico que no pueden clasificar manualmente. Mediante modelos de Procesamiento de Lenguaje Natural es posible categorizar polaridad (positiva, neutra, negativa), detectar quejas recurrentes y priorizar mejoras operativas automáticamente.
3. **Detección temprana de plagas en agricultura urbana y pequeños cultivos (Visión por Computadora):**  
   Productores locales y huertos urbanos suelen identificar enfermedades foliares o plagas cuando el daño ya comprometió la cosecha. El uso de redes neuronales convolucionales (CNN) o modelos multimodales sobre fotografías tomadas desde teléfonos móviles permite diagnosticar patógenos a tiempo y sugerir tratamientos específicos.

### 1.2 Problemática seleccionada e importancia de resolverla

Se seleccionó la **saturación en la atención de trámites administrativos y escolares**. Resolver esta problemática resulta crítico para cualquier institución educativa por tres razones fundamentales:

- **Reducción de filas y cuellos de botella en Control Escolar:** En periodos críticos (inicio de semestre, apertura de convocatorias SUBES o recepción de documentos de titulación), hasta el 70 % de la afluencia en ventanillas corresponde únicamente a dudas informativas que saturan al personal administrativo y retrasan los trámites presenciales que sí requieren validación física.
- **Eliminación de la desinformación mediante fuentes oficiales verificadas:** La comunicación informal entre estudiantes suele propagar requisitos desactualizados, costos erróneos o fechas vencidas, provocando pérdida de turnos y recargos por trámites extemporáneos. Un sistema RAG anclado exclusivamente a la normativa institucional garantiza precisión documental.
- **Disponibilidad ininterrumpida 24/7:** Mientras las ventanillas físicas operan en horarios acotados de lunes a viernes, la comunidad estudiantil consulta requisitos por la noche o en fines de semana para preparar su documentación y pagos bancarios con anticipación.

### 1.3 Usuarios de la aplicación

- **Estudiantes regulares y egresados:** Consultan procesos de reinscripción en el SII, emisión de constancias/kardex, bajas parciales o temporales, seguro facultativo IMSS, servicio social, residencias profesionales, actividades complementarias, becas y titulación integral.
- **Aspirantes de nuevo ingreso y padres de familia:** Verifican documentación original requerida, cuotas de inscripción, fechas del calendario escolar oficial y ubicación de ventanillas.
- **Personal administrativo y de Control Escolar:** Utiliza la herramienta como primer filtro automatizado de orientación, reduciendo la carga operativa repetitiva en ventanillas y correo electrónico.

### 1.4 Principales necesidades de los usuarios

- **Respuestas inmediatas en lenguaje natural:** Obtener instrucciones claras paso a paso o en viñetas sin tener que leer manuales completos en PDF.
- **Trazabilidad y citas exactas de la fuente oficial:** Conocer con certeza de qué documento PDF, sección y número de página proviene cada requisito, costo o fecha.
- **Honestidad ante información inexistente (control anti-alucinación):** Que el sistema jamás invente fechas, montos ni trámites; si un caso particular no figura en la base documental, debe indicarlo explícitamente y canalizar al usuario a Control Escolar.
- **Acceso multiplataforma sin instalación:** Interfaz web ligera, responsiva (*Mobile-First*) y utilizable al instante desde cualquier navegador móvil o computadora de escritorio.

---

## 2. Selección del Modelo y Herramientas de Inteligencia Artificial

### 2.1 Tipo de Inteligencia Artificial utilizada

La aplicación implementa **Procesamiento de Lenguaje Natural (NLP)** apoyado en **Modelos de Lenguaje Grande (LLM)** bajo una arquitectura **RAG (*Retrieval-Augmented Generation*)** en dos etapas:

1. **Recuperación Léxico-Vectorial Local (TF-IDF + Similitud Coseno en JavaScript puro):**  
   Un motor propio en español (`tfidf-cosine-es`) normaliza acentos mediante descomposición Unicode (`NFD`), filtra palabras vacías (*stopwords*), unifica plurales, extrae raíces morfológicas (*stemming*), expande sinónimos estudiantiles frecuentes y calcula la similitud coseno en un espacio vectorial de **615 dimensiones** sobre los fragmentos oficiales indexados.
2. **Generación Controlada con LLM:**  
   Los fragmentos más relevantes (**Top-4**) se inyectan dinámicamente en un `System Prompt` restrictivo con baja temperatura (`0.2`) para sintetizar una respuesta clara, estructurada y fiel al texto normativo.

### 2.2 Modelos y herramientas evaluadas

Durante el diseño arquitectónico se evaluaron tres alternativas principales para la capa de inferencia generativa:

| Herramienta / Proveedor | Modelos Evaluados | Características Principales | Ventajas | Limitaciones | Requerimientos Técnicos |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ollama (Inferencia Local / Servidor Propio)** | `qwen2.5:latest`<br>`qwen2.5-coder:1.5b`<br>`qwen2.5-coder:latest`<br>`llama2-uncensored:latest` | Ejecución local de modelos abiertos cuantizados mediante API REST (`/api/tags` y `/api/chat`). | Privacidad total de los datos institucionales, **cero costo por token**, sin límites de cuota (*rate limits*) y operación sin internet. | La velocidad de generación depende de la CPU/GPU del servidor; para acceso público requiere túnel HTTPS o VPS con recursos dedicados. | Ollama activo en puerto `11434`, 4 GB a 8 GB de RAM libre (`1.5b` opera con ~1.5 GB RAM; `7b/latest` requiere ~5 GB RAM). |
| **Groq Cloud API (Inferencia LPU en la Nube)** | `llama-3.1-8b-instant`<br>`llama-3.3-70b-versatile` | Plataforma cloud sobre unidades LPU (*Language Processing Units*) compatible con esquema REST estilo OpenAI. | Latencia ultrabaja (>300 tokens/s), ideal para despliegues *serverless* 24/7 en Vercel sin mantener hardware encendido. | Límites de peticiones por minuto en capa gratuita (*rate limiting*), dependencia de conexión a internet y envío del prompt a terceros. | Cuenta en Groq Cloud, variable secreta `GROQ_API_KEY` en backend y salida HTTPS. |
| **Google Gemini API / OpenAI API** | `gemini-2.5-flash`<br>`gpt-4o-mini` | Modelos propietarios multimodales en la nube con amplias ventanas de contexto y alta comprensión en español. | Excelente seguimiento de instrucciones complejas, alta disponibilidad global y SDKs maduros. | Costo variable por millón de tokens en producción, dependencia estricta de proveedor comercial y políticas externas de retención de datos. | Clave `GEMINI_API_KEY` u `OPENAI_API_KEY`, facturación activa para uso sostenido y conectividad HTTPS. |

### 2.3 Modelo seleccionado y justificación

En `server.js` y `scripts/ingest.js` se implementó una **arquitectura desacoplada y ligera orientada a soberanía de datos y eficiencia de recursos**:

1. **Inferencia con Ollama configurable por entorno (`OLLAMA_BASE_URL` y `OLLAMA_CHAT_MODEL`):**
   - **Entorno local:** Se seleccionó **`qwen2.5:latest`** como modelo principal por defecto debido a su sobresaliente redacción en español y apego estricto a instrucciones negativas (no inventar requisitos), acompañado en el selector por **`qwen2.5-coder:1.5b`** (modo ultrarrápido y de bajo consumo de RAM para equipos modestos), **`qwen2.5-coder:latest`** y **`llama2-uncensored:latest`**. Esto garantiza **privacidad total y costo operativo cero**.
   - **Despliegue híbrido / nube (Vercel o PaaS):** Al parametrizar el endpoint mediante `OLLAMA_BASE_URL`, el mismo backend Express puede desplegarse en la nube (por ejemplo, en Vercel) conectándose mediante túnel seguro HTTPS (`cloudflared` / `ngrok`) o a un servidor remoto compatible, o bien integrarse con APIs cloud de baja latencia como Groq (`GROQ_API_KEY` con `llama-3.1-8b-instant`) en escenarios *serverless* 24/7 donde no se desee mantener un servidor local encendido.
2. **Motor vectorial local TF-IDF en JavaScript puro (`scripts/ingest.js` y `server.js`):**
   - En lugar de depender del endpoint `/api/embed` (que no todos los servidores locales implementan y que obliga a cargar un segundo modelo pesado en RAM/VRAM), se construyó un motor propio de **TF-IDF + Similitud Coseno en español**. Indexa los 15 documentos oficiales en **~24 ms**, ocupa menos de **150 KB** en disco (`data/vector_store.json`) y ejecuta cada búsqueda vectorial en **menos de 2 ms** sin consumir memoria adicional.

---

## 3. Definición Funcional y Arquitectura del Sistema

### 3.1 Funciones principales de la aplicación

- **Consulta conversacional en lenguaje natural:** Permite redactar preguntas abiertas en español sobre cualquier trámite académico o administrativo.
- **Recuperación documental Top-K (`TOP_K = 4`):** Vectoriza la consulta y calcula la similitud coseno contra los **15 fragmentos normativos oficiales**, seleccionando hasta los 4 fragmentos más pertinentes con filtro secundario adaptativo (`Math.max(0.08, maxSimilarity * 0.35)`).
- **Control anti-alucinación de doble barrera:**
  1. *Barrera matemática previa:* Si la similitud coseno máxima es inferior a `SIMILARITY_THRESHOLD` (`0.12`), descarta la llamada al LLM y devuelve de inmediato un mensaje preventivo sugiriendo acudir a Control Escolar (`foundInDocs: false`, `sources: []`).
  2. *Barrera generativa:* `System Prompt` estricto con `temperature: 0.2` que obliga al modelo a emitir la etiqueta `[FUERA_DE_DOCUMENTOS]` si el dato específico no figura en los fragmentos recuperados.
- **Accesos rápidos de consultas frecuentes:** 9 botones preconfigurados (`#quickChips`) sobre los trámites de mayor demanda (constancias, servicio social, nuevo ingreso, reinscripción, residencias, titulación, becas SUBES, horarios/ventanillas y calendario 2026).
- **Selector dinámico de modelos IA:** Lista desplegable (`#modelSelect`) alimentada por `GET /api/models`, priorizando los modelos configurados y guardando la elección del usuario en `localStorage` (`tramites_ia_selected_model`).
- **Monitoreo de estado en tiempo real:** Indicador visual de conexión con el servidor de modelos (`Ollama Conectado` / `Ollama Desconectado`), botón de reconexión manual (`#refreshStatusBtn`) e insignia de estado del índice RAG (`Índice RAG: 15 fragmentos`).
- **Limpieza de historial:** Botón `Limpiar chat` (`#clearChatBtn`) que reinicia la sesión visual conservando la tarjeta institucional de bienvenida.
- **Citas verificables y medición de latencia:** Cada respuesta muestra las fuentes deduplicadas (`documento`, `sección` y `página`), el modelo empleado (`modelUsed`) y el tiempo exacto de respuesta (`latencyMs`).

### 3.2 Diagrama general de la arquitectura del sistema

```mermaid
flowchart TD
    U["Usuario (Navegador Móvil o Escritorio)"] -->|"Escribe consulta o toca chip rápido"| FE["Frontend Web Estático (public/index.html, styles.css, app.js)"]
    FE -->|"1. GET /api/models"| BE_MODELS["Backend Express (server.js: Verificación de estado)"]
    BE_MODELS -->|"GET /api/tags (timeout 5s)"| LLM_SRV["Servidor LLM (Ollama Local :11434 o Endpoint Remoto Cloud)"]
    BE_MODELS -->|"Estado online/offline + lista modelos + estado RAG"| FE

    FE -->|"2. POST /api/chat { question, model }"| BE_CHAT["Backend Express (server.js: Validación 5-400 chars)"]
    BE_CHAT -->|"Carga en caché con mtime"| VS["Índice Vectorial TF-IDF (data/vector_store.json - 15 fragmentos, 615 dims)"]
    IND["Script de Ingesta (scripts/ingest.js)"] -->|"Lee corpus y calcula TF-IDF"| VS
    DOCS["Base Documental (data/documentos_oficiales.json)"] --> IND

    VS -->|"Similitud Coseno Top-4"| GUARD{"¿maxSimilarity >= 0.12?"}
    GUARD -->|"No (Fuera de dominio)"| SAFE_RES["Respuesta Anti-Alucinación (foundInDocs: false, sources: [])"]
    GUARD -->|"Sí (Contexto oficial válido)"| PROMPT["Construcción de System Prompt estricto (temperature: 0.2)"]
    PROMPT -->|"POST /api/chat (stream: false)"| LLM_SRV
    LLM_SRV -->|"Respuesta generada"| CHECK_TAG{"¿Contiene etiqueta FUERA_DE_DOCUMENTOS?"}
    CHECK_TAG -->|"Sí"| SAFE_RES
    CHECK_TAG -->|"No"| OK_RES["Respuesta Verificada JSON (answer, modelUsed, foundInDocs: true, sources, latencyMs)"]
    SAFE_RES --> FE
    OK_RES --> FE
    FE -->|"Renderiza Markdown seguro, citas y latencia"| U
```

### 3.3 Componentes principales de la aplicación

| Archivo / Ruta | Rol dentro de la Arquitectura |
| :--- | :--- |
| `package.json` | Configuración del proyecto Node.js en modo ES Modules (`"type": "module"`), dependencias ligeras (`express`, `cors`, `dotenv`) y scripts `ingest`, `start` y `dev`. |
| `.env.example` / `.env` | Variables de entorno para puerto del servidor (`PORT=3000`), URL base del motor LLM (`OLLAMA_BASE_URL`) y modelo por defecto (`OLLAMA_CHAT_MODEL=qwen2.5:latest`). |
| `data/documentos_oficiales.json` | Base de conocimiento institucional con **15 fragmentos normativos** (`tramite-01` a `tramite-15`) estructurados con `id`, `document`, `section`, `page` y `content` a través de 5 documentos oficiales 2026. |
| `scripts/ingest.js` | Pipeline offline de indexación RAG: normaliza texto en español, elimina *stopwords*, aplica singularización y *stemming*, pondera títulos de sección (`3x`), calcula pesos TF-IDF normalizados L2 y genera `data/vector_store.json`. |
| `data/vector_store.json` | Almacén vectorial persistente autodefinido: incluye `metadata`, `vocabulary` (615 términos), vector global `idf` y los 15 objetos documentales con sus respectivos vectores `embedding`. |
| `server.js` | Servidor backend en Express: sirve el frontend estático (`public/`), administra caché en memoria del índice vectorial, ejecuta la recuperación TF-IDF + similitud coseno y expone `GET /api/models` y `POST /api/chat`. |
| `public/index.html` | Estructura semántica HTML5 accesible (`aria-live`, `role="status"`, `role="alert"`) con encabezado de estado, selector de modelos, panel de consultas rápidas, área de conversación y formulario de envío. |
| `public/styles.css` | Hoja de estilos institucional con arquitectura **Mobile-First**, variables CSS personalizadas, diseño adaptable (`100dvh`) y *breakpoints* progresivos para tableta (`640px`) y escritorio (`960px`). |
| `public/app.js` | Lógica cliente en JavaScript modular: validación de caracteres en tiempo real, consumo asíncrono de API (`fetch`), sanitización anti-XSS, formateador Markdown ligero, deduplicación de fuentes y control de estados UI. |

### 3.4 Funciones ejecutadas en el Frontend (`public/app.js`)

El cliente web ejecuta seis responsabilidades clave sin depender de *frameworks* externos pesados:

1. **Verificación inicial y sincronización de modelos (`checkOllamaAndModels`):** Al cargar la vista (o presionar `#refreshStatusBtn`), consulta `GET /api/models`, puebla dinámicamente el `<select id="modelSelect">`, recupera el último modelo elegido desde `localStorage`, actualiza el indicador `#ollamaStatusBadge` (`Ollama Conectado` / `Ollama Desconectado`) y verifica si el índice RAG está listo (`#ragBadge`).
2. **Validación preventiva y contador en vivo (`validateQuestion`, `updateCharacterCounter`, `autoResizeTextarea`):** Evalúa en cada pulsación que la consulta limpia (`.trim()`) tenga entre **`5` y `400` caracteres**, cambiando el color del contador (`#charCounter`) a advertencia ámbar desde los `360` caracteres y a rojo si supera `400`, además de autoajustar la altura del `<textarea>` hasta `120px`.
3. **Disparo de consultas frecuentes (`quickChips`):** Permite lanzar cualquiera de las 9 preguntas predefinidas con un solo clic o toque táctil, reutilizando el mismo flujo de validación y envío.
4. **Comunicación asíncrona y bloqueo de concurrencia (`submitQuestion`):** Activa la bandera `isSending`, deshabilita temporalmente el campo de texto y el botón `Consultar`, inserta el indicador animado de carga (`appendLoadingIndicator`) y ejecuta `fetch('/api/chat', { method: 'POST', ... })`.
5. **Sanitización XSS y renderizado tipográfico (`escapeHtml`, `formatInline`, `renderFormattedAnswer`):** Escapa cualquier etiqueta HTML maliciosa antes de transformar encabezados (`#`), listas con viñetas (`-`, `*`, `•`), listas numeradas (`1.`), negritas (`**texto**`) y código en línea (`` `texto` ``) en HTML semántico limpio.
6. **Presentación de resultados, citas y errores (`appendAssistantResponse`, `deduplicateSources`, `appendErrorMessage`):** Deduplica fuentes repetidas por clave `document|section|page`, dibuja las insignias de respaldo oficial o advertencia, formatea la latencia (`ms` o `s`) y muestra alertas superiores (`#systemAlert`) cuando el servicio LLM no está disponible.

### 3.5 Necesidad de implementar un Backend (`server.js`)

Implementar un servidor intermedio en Node.js/Express en lugar de invocar al modelo directamente desde el navegador es indispensable por razones de seguridad, rendimiento e integridad funcional:

- **Protección de configuración sensible y credenciales:** Oculta al cliente la dirección interna o túnel privado del motor de inferencia (`OLLAMA_BASE_URL`) y, en despliegues cloud híbridos, protege claves secretas de API (como `GROQ_API_KEY`) que quedarían expuestas en el código fuente del navegador si se llamaran desde el frontend.
- **Integridad del `System Prompt` y control anti-alucinación:** Garantiza que el usuario final no pueda alterar las reglas del `System Prompt`, la temperatura (`0.2`) ni el umbral matemático `SIMILARITY_THRESHOLD = 0.12` desde las herramientas de desarrollo del navegador.
- **Ejecución eficiente del motor RAG en memoria:** `server.js` mantiene `data/vector_store.json` cacheado en RAM (`cachedVectorStore`) verificando únicamente la marca de tiempo `mtimeMs` del archivo, evitando descargar el índice vectorial completo a cada teléfono móvil que visita la página.
- **Gestión centralizada de CORS, límites y errores:** Limita el tamaño de carga JSON (`express.json({ limit: '100kb' })`), controla *timeouts* de red (`AbortSignal.timeout`) y estandariza códigos de estado HTTP (`400`, `500`, `503`).

### 3.6 Comunicación con el modelo de Inteligencia Artificial

La comunicación entre frontend, backend y servidor LLM se estructura mediante dos endpoints REST en `server.js`:

1. **`GET /api/models` (Diagnóstico y descubrimiento de modelos):**
   - Verifica la existencia y validez de `data/vector_store.json` (`loadVectorStore()`).
   - Realiza una petición `GET` a `${OLLAMA_BASE_URL}/api/tags` con `AbortSignal.timeout(5000)`.
   - Cruza los modelos instalados contra `PRIORITY_MODELS` (`qwen2.5:latest`, `qwen2.5-coder:1.5b`, `qwen2.5-coder:latest`, `llama2-uncensored:latest`) para ordenarlos por prioridad, calculando su tamaño en GB y asignando etiquetas descriptivas (`MODEL_DESCRIPTIONS`).
   - Si el servidor LLM está apagado, captura la excepción y devuelve un JSON controlado con `online: false`, `status: "offline"` y la lista base de respaldo para que la interfaz informe claramente al usuario sin romperse.

2. **`POST /api/chat` (Flujo completo RAG + Generación):**
   - **Paso 1 (Validación):** Extrae `question` y `model` (usando `DEFAULT_CHAT_MODEL` si no se especifica). Rechaza con HTTP `400` cualquier cadena vacía, menor a `5` o mayor a `400` caracteres.
   - **Paso 2 (Vectorización de consulta):** Ejecuta `computeQueryTfIdfVector()`, que aplica `analyzeSpanishQuery()` (normalización `NFD`, expansión `QUERY_SYNONYMS`, filtrado `SPANISH_STOPWORDS`, singularización y *stemming*) conservando el peso IDF de términos fuera de vocabulario (*OOV*) en la norma L2 para evitar falsos positivos.
   - **Paso 3 (Búsqueda por similitud coseno):** Calcula `cosineSimilarity()` contra los 15 vectores del índice, ordena de mayor a menor y selecciona los **Top 4** (`TOP_K = 4`).
   - **Paso 4 (Filtro anti-alucinación previo):** Si `maxSimilarity < 0.12`, responde inmediatamente sin invocar al LLM (`foundInDocs: false`, `sources: []`).
   - **Paso 5 (Llamada al LLM):** Construye el bloque `FRAGMENTOS OFICIALES` y envía una petición `POST` a `${OLLAMA_BASE_URL}/api/chat` con `stream: false`, `options: { temperature: 0.2 }`, los mensajes `system` y `user`, y un `AbortSignal.timeout(120000)`.
   - **Paso 6 (Post-procesamiento y respuesta):** Si el texto generado incluye `[FUERA_DE_DOCUMENTOS]`, limpia la etiqueta, marca `foundInDocs = false` y vacía `sources`; en caso contrario, adjunta los metadatos `{ document, section, page }` de los fragmentos utilizados y calcula `latencyMs = Date.now() - startTime`.

---

## 4. Diseño de Interfaz Gráfica y Prototipo

### 4.1 Diseño de la interfaz gráfica (`public/styles.css`)

La interfaz sigue una línea visual **institucional, limpia y de alta legibilidad**, construida bajo metodología **Mobile-First**:

- **Paleta cromática institucional:** Encabezado con degradado azul marino académico (`#0f172a` a `#1e3a8a`), acentos interactivos en azul real (`#2563eb`), superficies blancas (`#ffffff`) sobre fondos neutros (`#f1f5f9` / `#f8fafc`) para reducir la fatiga visual, e insignias semánticas de alto contraste: verde esmeralda (`#dcfce7` / `#166534`) para respuestas verificadas, ámbar (`#fef3c7` / `#92400e`) para avisos fuera de documentos y rojo (`#fee2e2` / `#991b1b`) para errores de conexión.
- **Adaptabilidad progresiva (*Responsive Design*):**
  - *Móviles (`< 640px`):* Estructura vertical a pantalla completa (`height: 100dvh`) sin desbordamientos; las consultas frecuentes se presentan como una cinta horizontal deslizable con el pulgar (`overflow-x: auto`) y el botón de envío compacta su etiqueta a ícono vectorial para maximizar el área de escritura.
  - *Tabletas (`>= 640px`):* La barra de herramientas alinea en una sola fila el selector de modelo (`min-width: 350px`) con las acciones de estado RAG y limpieza, mostrando texto e ícono en el botón `Consultar`.
  - *Escritorio (`>= 960px`):* El contenedor `.workspace` cambia a disposición de dos columnas (`flex-direction: row`), fijando a la izquierda un panel lateral de `310px` (`.quick-panel`) con lista vertical de trámites frecuentes y la tarjeta `.office-card` de horarios presenciales, dejando a la derecha una amplia ventana de conversación (`.chat-panel`).

### 4.2 Prototipo de las pantallas y secciones principales (`public/index.html`)

```text
+-----------------------------------------------------------------------------------+
| [Logo] Asistente de Trámites Escolares IA          (● Ollama Conectado) [↻]       |
|        Orientación oficial 24/7 con RAG + Ollama Local                            |
+-----------------------------------------------------------------------------------+
| Modelo Local: [ qwen2.5:latest — Principal (Por defecto) (4.7 GB) v ]             |
|                                     [Índice RAG: 15 fragmentos]  [ Limpiar chat ] |
+-----------------------------------------------------------------------------------+
| [!] Aviso del sistema (#systemAlert - visible solo si Ollama cae o falta ingesta) |
+---------------------------+-------------------------------------------------------+
| CONSULTAS FRECUENTES      |  [IA] Asistente de Control Escolar  [Base Oficial]    |
| Toca una pregunta:        |  ¡Hola! Soy tu asistente virtual conectado a la       |
|                           |  normativa vigente de Control Escolar...              |
| [📄 Constancias estudios] |                                                       |
| [🤝 Servicio Social     ] |                         Estudiante [TÚ]               |
| [🎒 Nuevo ingreso       ] |    ¿Cómo solicito una constancia y cuánto cuesta?     |
| [🔄 Reinscripción SII   ] |                                                       |
| [🏢 Residencias Prof.   ] |  [IA] Asistente de Control Escolar                    |
| [🎓 Titulación Integral ] |       [✓ Respaldado en documentos oficiales]          |
| [🏅 Becas y ficha SUBES ] |  Para solicitar una constancia oficial sigue estos    |
| [🕒 Horarios/ventanillas] |  pasos:                                               |
| [📅 Calendario 2026     ] |  1. Genera la línea de captura en el módulo SII...    |
|                           |  2. Efectúa el pago ($85.00 MXN simple / $120.00...)  |
| +-----------------------+ |  ---------------------------------------------------  |
| | Atención Presencial   | |  FUENTES OFICIALES CONSULTADAS (1)                    |
| | • Edif. Admin. P.B.   | |  📘 Guia_Tramites_Escolares_2026.pdf — Constancias    |
| | • Lun-Vie 08:30-14:00 | |     de Estudios y Kardex Oficial [Pág. 9]             |
| |   y 16:00-19:30 h     | |  (Modelo: qwen2.5:latest)  (Latencia: 1.42 s)         |
| +-----------------------+ |                                                       |
+---------------------------+-------------------------------------------------------+
| [ Escribe tu consulta escolar aquí...                              ] [Consultar ➤]|
|   Mensaje de validación (#validationMessage)                            38 / 400  |
+-----------------------------------------------------------------------------------+
```

Detalle funcional de cada sección real implementada en `public/index.html`:

1. **Encabezado y barra de modelo (`.topbar` y `.toolbar`):** Integra identidad institucional, píldora de estado `#ollamaStatusBadge` con punto luminoso semántico, botón `#refreshStatusBtn`, selector `#modelSelect`, insignia `#ragBadge` y botón `#clearChatBtn`.
2. **Descripción inicial y panel de consultas frecuentes (`.welcome-card` y `.quick-panel`):** Explica al estudiante los alcances de la base documental 2026, ofrece las 9 tarjetas interactivas `.chip-btn` y presenta en escritorio los datos de ubicación, horarios y correo de Control Escolar (`.office-card`).
3. **Módulo principal de interacción (`#chatMessages` y `#chatForm`):** Contenedor desplazable con `aria-live="polite"` acoplado en la parte inferior a una caja de texto autoexpandible (`#questionInput`, soporte `Enter` para enviar y `Shift+Enter` para salto de línea) con contador `#charCounter` (`0 / 400`).
4. **Espacio de resultados de la IA (`.message-assistant`):** Presenta la respuesta estructurada, insignia de verificación documental (`.badge-verified` o `.badge-unverified`), recuadro `.sources-box` con documento PDF, sección y número de página, y etiquetas `.meta-chip` con modelo y latencia.
5. **Mensajes de confirmación, carga y errores:** Incluye el indicador animado de tres puntos (`.typing-indicator`) con el nombre del modelo activo durante la inferencia, alertas superiores (`#systemAlert`), mensajes de validación al pie del campo (`#validationMessage`) y tarjetas de fallo de comunicación (`.badge-error`).

---

## 5. Especificación de Datos y Manejo de Errores

### 5.1 Datos que ingresa el usuario

Las peticiones enviadas por el cliente a `POST /api/chat` utilizan formato `application/json` con la siguiente especificación estricta:

| Campo | Tipo de Dato | Obligatorio | Restricciones Reales en Código (`app.js` y `server.js`) | Valor por Defecto |
| :--- | :--- | :---: | :--- | :--- |
| `question` | `string` | Sí | Se aplica `.trim()`. Longitud mínima: **`5` caracteres** (`MIN_QUESTION_LEN = 5`). Longitud máxima: **`400` caracteres** (`MAX_QUESTION_LEN = 400`). Tamaño máximo de payload HTTP: `100kb`. | N/A |
| `model` | `string` | No | Cadena no vacía tras `.trim()` correspondiente al identificador del modelo en el servidor LLM. | `"qwen2.5:latest"` (`DEFAULT_CHAT_MODEL`) |

**Ejemplo real de entrada JSON:**

```json
{
  "question": "¿Cómo solicito una constancia de estudios, cuánto cuesta y cuánto tarda?",
  "model": "qwen2.5:latest"
}
```

### 5.2 Resultados que genera el modelo de IA

El endpoint `POST /api/chat` de `server.js` responde siempre con una estructura JSON estandarizada de cinco propiedades:

**Caso A: Información localizada y respaldada en documentos oficiales (`foundInDocs: true`)**

```json
{
  "answer": "Para solicitar una constancia de estudios oficial debes seguir este procedimiento:\n\n1. Generar la línea de captura en el módulo de **Pagos del SII**.\n2. Efectuar el pago correspondiente y presentar o subir el comprobante en la **Ventanilla 2 de Control Escolar**.\n3. Indicar si requieres que vaya dirigida a un destinatario específico.\n\n**Costos vigentes y tiempo de entrega:**\n- Constancia de estudios simple: **$85.00 MXN**\n- Constancia con calificaciones y promedio general: **$120.00 MXN**\n- Constancia para trámite de beca o seguro facultativo IMSS: **Sin costo** (una vez por semestre)\n- Kardex certificado: **$160.00 MXN**\n- Tiempo oficial de entrega: **48 horas hábiles** a partir de la validación del pago.",
  "modelUsed": "qwen2.5:latest",
  "foundInDocs": true,
  "sources": [
    {
      "document": "Guia_Tramites_Escolares_2026.pdf",
      "section": "Constancias de Estudios y Kardex Oficial",
      "page": 9
    }
  ],
  "latencyMs": 1450
}
```

**Caso B: Consulta ajena o no contemplada en la normativa (`foundInDocs: false`)**

```json
{
  "answer": "Esta información no se encuentra en los documentos oficiales disponibles en el sistema. Para evitar proporcionarte datos inexactos, te sugerimos acudir directamente al **Departamento de Control Escolar** (Planta Baja del Edificio Administrativo, lunes a viernes de 08:30 a 14:00 h y de 16:00 a 19:30 h) o comunicarte al correo oficial `controlescolar@instituto.edu.mx`.",
  "modelUsed": "qwen2.5:latest",
  "foundInDocs": false,
  "sources": [],
  "latencyMs": 4
}
```

### 5.3 Posibles errores durante la interacción y su manejo

| Escenario de Error | Causa Técnica | Código HTTP | Respuesta y Manejo en la Aplicación |
| :--- | :--- | :---: | :--- |
| **Consulta vacía** | El usuario presiona enviar con el campo vacío o solo con espacios en blanco (`!rawQuestion`). | `400 Bad Request` | En frontend `validateQuestion()` bloquea el envío, resalta el borde en rojo (`.input-invalid`) y muestra `"Por favor escribe una pregunta antes de enviar."`. Si llega por API, `server.js` devuelve `{ error: "La pregunta no puede estar vacía..." }`. |
| **Consulta demasiado corta** | El texto limpio tiene entre `1` y `4` caracteres (`rawQuestion.length < 5`). | `400 Bad Request` | El frontend impide la petición indicando el mínimo de 5 caracteres; el backend rechaza con HTTP `400` (`"La pregunta es demasiado corta (mínimo 5 caracteres)."`). |
| **Exceso de caracteres** | La consulta supera los `400` caracteres (`rawQuestion.length > 400`). | `400 Bad Request` | El contador `#charCounter` cambia a rojo (`.limit-exceeded`), el cliente bloquea el envío y el backend valida y rechaza con HTTP `400` indicando la longitud actual recibida. |
| **Cuerpo JSON malformado** | Petición externa a la API con sintaxis JSON inválida (`SyntaxError`). | `400 Bad Request` | El middleware global de errores en `server.js` captura la excepción y responde `{ error: "El formato JSON enviado es inválido." }`. |
| **Información no encontrada / Fuera de dominio** | La similitud coseno máxima es `< 0.12` (`SIMILARITY_THRESHOLD`) o el LLM detecta ausencia del dato y emite `[FUERA_DE_DOCUMENTOS]`. | `200 OK` | No inventa datos: devuelve `foundInDocs: false` y `sources: []`. La interfaz muestra la insignia ámbar `! Dato no localizado en documentos · Acudir a Control Escolar` junto con horarios y correo oficial. |
| **Índice vectorial no generado** | No existe `data/vector_store.json` (`ENOENT` en `loadVectorStore()`). | `503 Service Unavailable` | `#ragBadge` marca `pendiente (npm run ingest)`, `#systemAlert` despliega aviso preventivo y `/api/chat` devuelve instrucciones para ejecutar `npm run ingest`. |
| **Servidor LLM desconectado ( o falta de conexión remota / API )** | Ollama no está ejecutándose en `OLLAMA_BASE_URL` (`ECONNREFUSED` / `fetch failed`) o el endpoint remoto cloud no responde. | `503 Service Unavailable` | `GET /api/models` reporta `online: false` cambiando la píldora superior a rojo (`Ollama Desconectado`) y mostrando `#systemAlert`. En `/api/chat` responde HTTP `503` y el frontend refresca automáticamente el estado. |
| **Tiempo de espera agotado (*Timeout*)** | El servidor de modelos tarda más de `5 s` en `/api/tags` o más de `120 s` en `/api/chat` (`TimeoutError`). | `503 Service Unavailable` | `AbortSignal.timeout` cancela limpiamente la espera colgada, devuelve HTTP `503` controlado y el bloque `finally` del frontend rehabilita la caja de texto. |
| **Error interno del modelo o red del cliente** | Modelo solicitado inexistente en el servidor LLM, respuesta vacía o caída de red del navegador. | `500 Internal Server Error` / Error Red | Se retira el indicador de carga (`loadingNode.remove()`), se muestra una burbuja `.badge-error` con el detalle legible y la interfaz permanece operativa para reintentar. |

---

## 6. Instalación, Ejecución Local y Despliegue en la Nube

### 6.1 Instalar dependencias

Clona el repositorio e instala los paquetes de Node.js (`express`, `cors`, `dotenv`):

```bash
npm install
```

### 6.2 Configurar variables de entorno (`.env`)

Crea tu archivo `.env` a partir de la plantilla `.env.example`:

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```

```bash
# Linux / macOS
cp .env.example .env
```

- **Modo Local con Ollama (configuración por defecto implementada):**
  ```env
  PORT=3000
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_CHAT_MODEL=qwen2.5:latest
  ```
  *(Asegúrate de tener Ollama activo y al menos `ollama pull qwen2.5:latest` o `ollama pull qwen2.5-coder:1.5b`).*

- **Modo Nube / Híbrido (Túnel Remoto o Proveedor Cloud):**
  - Apuntando a tu instancia remota/túnel HTTPS de Ollama:
    ```env
    PORT=3000
    OLLAMA_BASE_URL=https://tu-tunel-ollama.trycloudflare.com
    OLLAMA_CHAT_MODEL=qwen2.5-coder:1.5b
    ```
  - Si se integra o extiende con inferencia *serverless* en Groq Cloud para operación 24/7 sin servidor propio encendido, añade la clave privada en las variables de entorno del servidor (nunca en `public/`):
    ```env
    GROQ_API_KEY=gsk_tu_clave_privada_aqui
    GROQ_CHAT_MODEL=llama-3.1-8b-instant
    ```

### 6.3 Generar el índice vectorial RAG

Ejecuta el indexador local TF-IDF para procesar `data/documentos_oficiales.json` y construir `data/vector_store.json` (no requiere conexión a internet ni `/api/embed`):

```bash
npm run ingest
```

### 6.4 Ejecutar en entorno local

Inicia el servidor Express:

```bash
npm start
```

*(Para modo desarrollo con recarga automática usa `npm run dev`).*  
Abre en tu navegador: **`http://localhost:3000`**

### 6.5 Desplegar en Vercel

1. Ejecuta `npm run ingest` localmente y confirma que `data/vector_store.json` esté incluido en tu repositorio de **GitHub** (`.gitignore` ya excluye únicamente `node_modules`, `.env` y `.vercel`).
2. Si deseas enrutar todas las peticiones al servidor Express en Vercel, incluye un archivo `vercel.json` en la raíz (o usa la detección automática de Express en Vercel):
   ```json
   {
     "version": 2,
     "builds": [{ "src": "server.js", "use": "@vercel/node" }],
     "routes": [{ "src": "/(.*)", "dest": "server.js" }]
   }
   ```
3. Ingresa a [Vercel](https://vercel.com), selecciona **Add New Project** e importa tu repositorio de GitHub.
4. En **Environment Variables**, registra las variables de producción (`OLLAMA_BASE_URL` apuntando a tu túnel HTTPS / servidor remoto y `OLLAMA_CHAT_MODEL`, o `GROQ_API_KEY` en caso de usar adaptador cloud).
5. Haz clic en **Deploy** para obtener tu URL pública HTTPS con acceso móvil y de escritorio 24/7.
