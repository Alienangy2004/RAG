# Asistente de Trámites Escolares IA (RAG + Ollama)

Aplicación web inteligente diseñada para automatizar y agilizar la orientación sobre trámites escolares y administrativos mediante **RAG (Retrieval-Augmented Generation)** conectado a modelos locales en **Ollama**, con control anti-alucinación y citas verificables de documentos oficiales.

---

## Características Principales

- **RAG 100% Local con Ollama:** Generación de embeddings (`/api/embed`) y búsqueda por **similitud coseno** (Top 4 fragmentos) sin depender de APIs externas de pago.
- **Control Anti-Alucinación en Doble Capa:**
  1. Umbral vectorial estricto (`similitud < 0.40` descarta respuestas no documentadas y canaliza a Control Escolar con `foundInDocs: false`).
  2. `System Prompt` restrictivo con baja temperatura (`0.2`) y trazabilidad exacta de **documento, sección y página**.
- **Selector Dinámico de Modelos Locales:** Prioriza `qwen2.5:latest` (por defecto), `qwen2.5-coder:1.5b` (modo ultrarrápido / bajo consumo de RAM), `qwen2.5-coder:latest` y `llama2-uncensored:latest`.
- **Interfaz Mobile-First:** Diseño adaptable a smartphones, tabletas y escritorio con validación en tiempo real (`5` a `400` caracteres) y monitoreo de estado de Ollama.

---

## Requisitos Previos

1. **Node.js** `v18.18+` (recomendado `v20+` o `v24+`).
2. **Ollama** instalado y ejecutándose localmente (`http://localhost:11434`).
3. Modelos descargados en Ollama (al menos `qwen2.5:latest`):
   ```bash
   ollama pull qwen2.5:latest
   # Opcionales soportados en el selector:
   ollama pull qwen2.5-coder:1.5b
   ollama pull qwen2.5-coder:latest
   ollama pull llama2-uncensored:latest
   ```

---

## Instalación y Uso Local

1. **Instalar dependencias:**
   ```bash
   npm install
   ```

2. **Configurar variables de entorno (opcional, ya cuenta con valores por defecto):**
   - En Windows (PowerShell):
     ```powershell
     Copy-Item .env.example .env
     ```
   - En Linux / macOS:
     ```bash
     cp .env.example .env
     ```

3. **Generar el índice vectorial RAG (`data/vector_store.json`):**
   > Asegúrate de que Ollama esté encendido antes de ejecutar este paso.
   ```bash
   npm run ingest
   ```

4. **Iniciar el servidor:**
   ```bash
   npm start
   ```
   *(Para desarrollo con recarga automática usa `npm run dev`).*

5. Abre en tu navegador: **[http://localhost:3000](http://localhost:3000)**

---

## Endpoints de la API

### `GET /api/models`
Verifica la conectividad con `${OLLAMA_BASE_URL}/api/tags`, devuelve los modelos instalados priorizados y el estado del índice vectorial (`vector_store.json`).

### `POST /api/chat`
Recibe una consulta validada entre `5` y `400` caracteres:
```json
{
  "question": "¿Cómo solicito una constancia de estudios y cuánto cuesta?",
  "model": "qwen2.5:latest"
}
```
Respuesta estandarizada:
```json
{
  "answer": "Texto de la respuesta...",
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

---

## Cómo Exponerlo o Desplegarlo en la Nube

Tienes dos esquemas recomendados para publicar la aplicación en internet:

### Opción A: Exponer la app completa desde tu equipo (Rápido para demos)
Si tanto Node.js como Ollama corren en tu PC, expón el puerto `3000` mediante **Cloudflare Tunnel** o **ngrok**:
```bash
# Con Cloudflare Tunnel (sin cuenta requerida para túnel rápido):
cloudflared tunnel --url http://localhost:3000

# O con ngrok:
ngrok http 3000
```

### Opción B: Frontend + Backend en la nube (Render / Railway) conectado a tu Ollama local por túnel
1. Expón únicamente tu instancia local de Ollama (`11434`) con un túnel HTTPS:
   ```bash
   cloudflared tunnel --url http://localhost:11434
   # Ejemplo de URL generada: https://random-name.trycloudflare.com
   ```
   *(Si usas ngrok con Ollama, ejecuta `ngrok http 11434 --host-header="localhost:11434"`).*
2. Ejecuta `npm run ingest` localmente antes de subir el repositorio (para incluir `data/vector_store.json` ya indexado) o ejecútalo apuntando al túnel.
3. Despliega el repositorio en **Render**, **Railway** o **Fly.io** configurando las variables de entorno:
   - `PORT=3000`
   - `OLLAMA_BASE_URL=https://tu-tunel-o-servidor-ollama.ejemplo.com`
   - `OLLAMA_CHAT_MODEL=qwen2.5:latest`
   - `OLLAMA_EMBED_MODEL=qwen2.5:latest`
