'use strict';

const express = require('express');
const { GoogleAuth } = require('google-auth-library');
const fetch = require('node-fetch');
const crypto = require('crypto');

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: process.env.MAX_BODY_SIZE || '10mb' }));

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------
const PROJECT_ID = process.env.VERTEX_PROJECT;
const LOCATION = process.env.VERTEX_LOCATION || 'global';
// This is the default from the supplied project. Set VERTEX_MODEL explicitly in
// Cloud Run if you want a different model.
const MODEL = process.env.VERTEX_MODEL || 'gemini-3.1-pro-preview';
const FALLBACK_MODEL = process.env.VERTEX_FALLBACK_MODEL || '';
const API_KEY = process.env.PROXY_API_KEY || '';
const ALLOW_UNAUTHENTICATED = process.env.ALLOW_UNAUTHENTICATED === 'true';

const MAX_ATTEMPTS = readInt('VERTEX_MAX_ATTEMPTS', 5, 1, 10); // total attempts, including the first call
const INITIAL_RETRY_DELAY_MS = readInt('VERTEX_INITIAL_RETRY_DELAY_MS', 1000, 100, 30000);
const MAX_RETRY_DELAY_MS = readInt('VERTEX_MAX_RETRY_DELAY_MS', 30000, 1000, 120000);
const REQUEST_TIMEOUT_MS = readInt('VERTEX_REQUEST_TIMEOUT_MS', 120000, 10000, 600000);

// This queue is local to a single Node/Cloud Run instance. It smooths bursts
// handled by this instance; it is not a project-wide distributed rate limiter.
const MAX_CONCURRENT_REQUESTS = readInt('MAX_CONCURRENT_REQUESTS', 2, 1, 100);
const MAX_QUEUE_LENGTH = readInt('MAX_QUEUE_LENGTH', 50, 0, 10000);
let activeRequests = 0;
const requestQueue = [];

const RETRYABLE_STATUS_CODES = new Set([408, 429, 500, 502, 503, 504]);
const RETRYABLE_NETWORK_CODES = new Set([
  'ECONNRESET', 'ETIMEDOUT', 'ECONNABORTED', 'EAI_AGAIN', 'EPIPE',
  'ENOTFOUND', 'EHOSTUNREACH', 'ECONNREFUSED'
]);

const auth = new GoogleAuth({
  scopes: ['https://www.googleapis.com/auth/cloud-platform'],
});

function readInt(name, fallback, min, max) {
  const parsed = Number.parseInt(process.env[name] || '', 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function constantTimeEqual(a, b) {
  const left = Buffer.from(String(a));
  const right = Buffer.from(String(b));
  if (left.length !== right.length) return false;
  return crypto.timingSafeEqual(left, right);
}

// -----------------------------------------------------------------------------
// CORS and authentication
// -----------------------------------------------------------------------------
app.use((req, res, next) => {
  res.header('Access-Control-Allow-Origin', process.env.CORS_ORIGIN || '*');
  res.header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Api-Key');
  res.header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.header('Access-Control-Max-Age', '86400');
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});

function checkAuth(req, res) {
  // Fail closed by default: do not accidentally expose a public paid proxy.
  if (!API_KEY && !ALLOW_UNAUTHENTICATED) {
    res.status(503).json({
      error: 'Proxy is not configured: set PROXY_API_KEY. For local testing only, ALLOW_UNAUTHENTICATED=true can disable this check.'
    });
    return false;
  }

  if (API_KEY) {
    const authHeader = req.headers.authorization || '';
    const bearer = authHeader.startsWith('Bearer ')
      ? authHeader.slice('Bearer '.length)
      : (req.headers['x-api-key'] || '');

    if (!bearer || !constantTimeEqual(bearer, API_KEY)) {
      res.status(401).json({ error: 'Unauthorized' });
      return false;
    }
  }
  return true;
}

// -----------------------------------------------------------------------------
// Per-instance concurrency queue
// -----------------------------------------------------------------------------
class QueueFullError extends Error {
  constructor() {
    super('Proxy queue is full. Please retry shortly.');
    this.name = 'QueueFullError';
  }
}

async function acquireRequestSlot() {
  if (activeRequests < MAX_CONCURRENT_REQUESTS) {
    activeRequests += 1;
    return releaseRequestSlot;
  }

  if (requestQueue.length >= MAX_QUEUE_LENGTH) {
    throw new QueueFullError();
  }

  await new Promise(resolve => requestQueue.push(resolve));
  return releaseRequestSlot;
}

function releaseRequestSlot() {
  const next = requestQueue.shift();
  if (next) {
    // Transfer the occupied slot directly to the next queued request.
    next();
  } else {
    activeRequests = Math.max(0, activeRequests - 1);
  }
}

// -----------------------------------------------------------------------------
// Vertex AI request helpers
// -----------------------------------------------------------------------------
function buildVertexUrl(modelName, stream) {
  const baseUrl = LOCATION === 'global'
    ? 'https://aiplatform.googleapis.com'
    : `https://${LOCATION}-aiplatform.googleapis.com`;
  const action = stream ? 'streamGenerateContent?alt=sse' : 'generateContent';
  return `${baseUrl}/v1/projects/${encodeURIComponent(PROJECT_ID)}/locations/${encodeURIComponent(LOCATION)}/publishers/google/models/${encodeURIComponent(modelName)}:${action}`;
}

function contentToText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content.map(part => {
      if (typeof part === 'string') return part;
      if (part && typeof part.text === 'string') return part.text;
      return JSON.stringify(part);
    }).join('');
  }
  if (content == null) return '';
  return JSON.stringify(content);
}

function buildVertexBody(messages, maxTokens, temperature) {
  const systemMessages = messages.filter(m => m.role === 'system' || m.role === 'developer');
  const vertexMessages = messages
    .filter(m => m.role !== 'system' && m.role !== 'developer')
    .map(m => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: contentToText(m.content) }],
    }));

  const body = {
    contents: vertexMessages,
    generationConfig: {
      maxOutputTokens: Number.isFinite(Number(maxTokens)) && Number(maxTokens) > 0
        ? Number(maxTokens)
        : 8192,
      temperature: typeof temperature === 'number' ? temperature : 1.0,
    },
  };

  if (systemMessages.length > 0) {
    body.systemInstruction = {
      parts: [{ text: systemMessages.map(m => contentToText(m.content)).join('\n\n') }],
    };
  }

  return body;
}

function getRetryAfterMs(headers) {
  if (!headers || typeof headers.get !== 'function') return null;
  const value = headers.get('retry-after');
  if (!value) return null;

  const seconds = Number(value);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);

  const dateMs = Date.parse(value);
  if (Number.isFinite(dateMs)) return Math.max(0, dateMs - Date.now());
  return null;
}

function retryDelay(retryIndex, headers) {
  const retryAfter = getRetryAfterMs(headers);
  if (retryAfter !== null) {
    return Math.min(retryAfter, MAX_RETRY_DELAY_MS);
  }

  const base = Math.min(
    INITIAL_RETRY_DELAY_MS * (2 ** retryIndex),
    MAX_RETRY_DELAY_MS
  );
  // Equal-ish jitter prevents concurrent clients from retrying in lockstep.
  return Math.round(base * (0.5 + Math.random()));
}

function isRetryableNetworkError(error) {
  if (!error) return false;
  if (error.name === 'AbortError') return true;
  return RETRYABLE_NETWORK_CODES.has(error.code) || RETRYABLE_NETWORK_CODES.has(error.errno);
}

class VertexHttpError extends Error {
  constructor(status, bodyText, headers) {
    super(`Vertex AI returned HTTP ${status}`);
    this.name = 'VertexHttpError';
    this.status = status;
    this.bodyText = bodyText;
    this.headers = headers;
  }
}

async function fetchWithRetry(url, options, modelName, stream) {
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt += 1) {
    try {
      const response = await fetch(url, {
        ...options,
        timeout: REQUEST_TIMEOUT_MS,
      });

      if (response.ok) return response;

      const bodyText = await response.text();
      const retryable = RETRYABLE_STATUS_CODES.has(response.status);
      if (!retryable || attempt >= MAX_ATTEMPTS) {
        throw new VertexHttpError(response.status, bodyText, response.headers);
      }

      const delay = retryDelay(attempt - 1, response.headers);
      console.warn(JSON.stringify({
        event: 'vertex_retry',
        model: modelName,
        stream,
        status: response.status,
        attempt,
        nextAttempt: attempt + 1,
        delayMs: delay,
      }));
      await sleep(delay);
    } catch (error) {
      if (error instanceof VertexHttpError) throw error;

      if (!isRetryableNetworkError(error) || attempt >= MAX_ATTEMPTS) {
        throw error;
      }

      const delay = retryDelay(attempt - 1, null);
      console.warn(JSON.stringify({
        event: 'vertex_network_retry',
        model: modelName,
        stream,
        errorCode: error.code || error.name || 'UNKNOWN',
        attempt,
        nextAttempt: attempt + 1,
        delayMs: delay,
      }));
      await sleep(delay);
    }
  }

  throw new Error('Vertex AI request failed after retries.');
}

async function getAccessToken() {
  const client = await auth.getClient();
  const tokenResult = await client.getAccessToken();
  const token = tokenResult && tokenResult.token;
  if (!token) throw new Error('Google Cloud access token is unavailable. Check the Cloud Run service account permissions.');
  return token;
}

async function callVertex(modelName, stream, vertexBody, accessToken, allowFallback) {
  const makeCall = currentModel => fetchWithRetry(
    buildVertexUrl(currentModel, stream),
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${accessToken}`,
      },
      body: JSON.stringify(vertexBody),
    },
    currentModel,
    stream
  );

  try {
    return { response: await makeCall(modelName), modelName };
  } catch (error) {
    const canFallback = allowFallback
      && FALLBACK_MODEL
      && FALLBACK_MODEL !== modelName
      && error instanceof VertexHttpError
      && [429, 503].includes(error.status);

    if (!canFallback) throw error;

    console.warn(JSON.stringify({
      event: 'vertex_fallback',
      fromModel: modelName,
      toModel: FALLBACK_MODEL,
      status: error.status,
    }));
    return { response: await makeCall(FALLBACK_MODEL), modelName: FALLBACK_MODEL };
  }
}

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch (_) {
    return text;
  }
}

function openAiFinishReason(vertexReason) {
  if (!vertexReason) return null;
  if (vertexReason === 'MAX_TOKENS') return 'length';
  if (vertexReason === 'SAFETY' || vertexReason === 'BLOCKLIST' || vertexReason === 'PROHIBITED_CONTENT') {
    return 'content_filter';
  }
  return 'stop';
}

// -----------------------------------------------------------------------------
// Streaming response conversion (Vertex SSE -> OpenAI-compatible SSE)
// -----------------------------------------------------------------------------
function streamVertexResponse(vertexResponse, res, modelName, completionId) {
  return new Promise(resolve => {
    const body = vertexResponse.body;
    let buffer = '';
    let settled = false;

    const finish = () => {
      if (settled) return;
      settled = true;
      if (!res.destroyed && !res.writableEnded) {
        res.write('data: [DONE]\n\n');
        res.end();
      }
      resolve();
    };

    const writeChunk = (delta, finishReason = null) => {
      if (res.destroyed || res.writableEnded) return;
      const chunk = {
        id: completionId,
        object: 'chat.completion.chunk',
        created: Math.floor(Date.now() / 1000),
        model: modelName,
        choices: [{ index: 0, delta, finish_reason: finishReason }],
      };
      res.write(`data: ${JSON.stringify(chunk)}\n\n`);
    };

    const processLine = line => {
      const trimmed = line.trim();
      if (!trimmed.startsWith('data:')) return;
      const jsonText = trimmed.slice(5).trim();
      if (!jsonText || jsonText === '[DONE]') return;

      let data;
      try {
        data = JSON.parse(jsonText);
      } catch (error) {
        console.warn('Could not parse a Vertex SSE event:', error.message);
        return;
      }

      const candidate = data.candidates && data.candidates[0];
      const parts = candidate && candidate.content && Array.isArray(candidate.content.parts)
        ? candidate.content.parts
        : [];
      const text = parts.map(part => typeof part.text === 'string' ? part.text : '').join('');
      if (text) writeChunk({ content: text });

      const finishReason = openAiFinishReason(candidate && candidate.finishReason);
      if (finishReason) writeChunk({}, finishReason);
    };

    body.on('data', chunk => {
      buffer += chunk.toString('utf8');
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || '';
      for (const line of lines) processLine(line);
    });

    body.on('end', () => {
      if (buffer) processLine(buffer);
      finish();
    });

    body.on('error', error => {
      console.error('Vertex stream error:', error.message);
      if (!res.destroyed && !res.writableEnded) {
        res.write(`event: error\ndata: ${JSON.stringify({ error: { message: 'Vertex AI stream was interrupted.' } })}\n\n`);
      }
      finish();
    });

    res.on('close', () => {
      if (!res.writableEnded && !settled) {
        body.destroy();
        settled = true;
        resolve();
      }
    });
  });
}

// -----------------------------------------------------------------------------
// Routes
// -----------------------------------------------------------------------------
app.get('/', (req, res) => res.json({ status: 'ok' }));

app.get(['/v1/models', '/v1/v1/models'], (req, res) => {
  if (!checkAuth(req, res)) return;
  res.json({
    object: 'list',
    data: [{ id: MODEL, object: 'model', created: 1700000000, owned_by: 'google' }],
  });
});

async function handleChat(req, res) {
  if (!checkAuth(req, res)) return;

  let releaseSlot;
  try {
    if (!PROJECT_ID) {
      return res.status(500).json({ error: 'Missing VERTEX_PROJECT environment variable.' });
    }

    const body = req.body || {};
    const messages = Array.isArray(body.messages)
      ? body.messages
      : (typeof body.prompt === 'string' ? [{ role: 'user', content: body.prompt }] : null);

    if (!messages || messages.length === 0) {
      return res.status(400).json({ error: 'Provide a non-empty messages array or a prompt string.' });
    }
    if (messages.some(message => !message || typeof message.role !== 'string')) {
      return res.status(400).json({ error: 'Each message must contain a role.' });
    }

    const modelName = String(body.model || MODEL).trim();
    if (!modelName) return res.status(400).json({ error: 'Model name cannot be empty.' });

    const stream = body.stream === true;
    const vertexBody = buildVertexBody(
      messages,
      body.max_tokens ?? body.max_completion_tokens,
      body.temperature
    );

    releaseSlot = await acquireRequestSlot();
    const accessToken = await getAccessToken();
    const result = await callVertex(
      modelName,
      stream,
      vertexBody,
      accessToken,
      modelName === MODEL
    );

    const vertexResponse = result.response;
    const servedModel = result.modelName;
    const completionId = `chatcmpl-${Date.now()}`;

    if (stream) {
      res.status(200);
      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      if (typeof res.flushHeaders === 'function') res.flushHeaders();
      await streamVertexResponse(vertexResponse, res, servedModel, completionId);
      return;
    }

    const responseText = await vertexResponse.text();
    const data = parseJson(responseText);
    if (typeof data !== 'object' || data === null) {
      return res.status(502).json({ error: { message: 'Vertex AI returned an invalid JSON response.', raw: responseText } });
    }

    const candidate = data.candidates && data.candidates[0];
    const parts = candidate && candidate.content && Array.isArray(candidate.content.parts)
      ? candidate.content.parts
      : [];
    const outputText = parts.map(part => typeof part.text === 'string' ? part.text : '').join('');
    const usage = data.usageMetadata || {};

    return res.json({
      id: completionId,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: servedModel,
      choices: [{
        index: 0,
        message: { role: 'assistant', content: outputText },
        finish_reason: openAiFinishReason(candidate && candidate.finishReason) || 'stop',
      }],
      usage: {
        prompt_tokens: usage.promptTokenCount || 0,
        completion_tokens: usage.candidatesTokenCount || 0,
        total_tokens: usage.totalTokenCount || 0,
      },
    });
  } catch (error) {
    if (error instanceof QueueFullError) {
      res.setHeader('Retry-After', '3');
      return res.status(503).json({ error: { message: error.message, code: 'PROXY_QUEUE_FULL' } });
    }

    if (error instanceof VertexHttpError) {
      const parsedBody = parseJson(error.bodyText);
      console.error(JSON.stringify({
        event: 'vertex_request_failed',
        status: error.status,
        model: req.body && req.body.model ? req.body.model : MODEL,
        error: typeof parsedBody === 'string' ? parsedBody.slice(0, 1000) : parsedBody,
      }));
      return res.status(error.status).json({ error: parsedBody });
    }

    console.error('Proxy request failed:', error && error.stack ? error.stack : error);
    if (res.headersSent) {
      if (!res.writableEnded) res.end();
      return;
    }

    return res.status(502).json({
      error: {
        message: error && error.message ? error.message : 'Unexpected proxy error.',
        code: error && error.code ? error.code : 'PROXY_ERROR',
      },
    });
  } finally {
    if (releaseSlot) releaseSlot();
  }
}

app.post('/', handleChat);
app.post('/v1/chat/completions', handleChat);
app.post('/v1/v1/chat/completions', handleChat);
app.post('/v1/completions', handleChat);
app.post('/v1/v1/completions', handleChat);

const PORT = process.env.PORT || 8080;
app.listen(PORT, () => {
  console.log(`Vertex proxy listening on port ${PORT}`);
  console.log(JSON.stringify({
    location: LOCATION,
    model: MODEL,
    fallbackConfigured: Boolean(FALLBACK_MODEL),
    maxAttempts: MAX_ATTEMPTS,
    maxConcurrentRequestsPerInstance: MAX_CONCURRENT_REQUESTS,
  }));

  if (!PROJECT_ID) console.warn('WARNING: VERTEX_PROJECT is not configured.');
  if (!API_KEY && !ALLOW_UNAUTHENTICATED) {
    console.warn('WARNING: PROXY_API_KEY is not configured; chat routes will return HTTP 503.');
  }
});
