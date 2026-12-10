'use strict';

const express = require('express');
const { GoogleAuth } = require('google-auth-library');
const fetch = require('node-fetch');
const crypto = require('crypto');
const { StringDecoder } = require('string_decoder');

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: process.env.MAX_BODY_SIZE || '10mb' }));

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------
const PROJECT_ID = process.env.VERTEX_PROJECT;
const LOCATION = process.env.VERTEX_LOCATION || 'global';
// Claude models on Vertex are available only in some regions. Override the
// region for Anthropic models here if it differs from VERTEX_LOCATION.
const ANTHROPIC_LOCATION = process.env.VERTEX_ANTHROPIC_LOCATION || LOCATION;
const ANTHROPIC_VERSION = process.env.ANTHROPIC_VERSION || 'vertex-2023-10-16';
// Claude requires the conversation to start with a user turn. JanitorAI usually
// sends the bot's greeting (assistant) first, so this short user turn is
// inserted in front of it when needed.
const ANTHROPIC_START_MESSAGE = (process.env.ANTHROPIC_START_MESSAGE || '').trim() || '[Start]';

// This is the default from the supplied project. Set VERTEX_MODEL explicitly in
// Cloud Run if you want a different model (Gemini or Claude).
const MODEL = normalizeModelName(process.env.VERTEX_MODEL || 'gemini-3.1-pro-preview');
const FALLBACK_MODEL = normalizeModelName(process.env.VERTEX_FALLBACK_MODEL || '');
// Optional comma-separated list of extra model IDs to show in /v1/models.
const EXTRA_MODELS = (process.env.EXTRA_MODELS || '')
  .split(',').map(normalizeModelName).filter(Boolean);
const API_KEY = process.env.PROXY_API_KEY || '';
const ALLOW_UNAUTHENTICATED = process.env.ALLOW_UNAUTHENTICATED === 'true';
const DEFAULT_MAX_TOKENS = readInt('DEFAULT_MAX_TOKENS', 8192, 1, 1000000);

// --- Retry policy -------------------------------------------------------------
// Retries are limited by TIME, not by a fixed attempt count. The proxy keeps
// retrying overloaded/failed calls (429, 529, 5xx, network errors) with
// exponential backoff + jitter until the budget runs out. Default: 75 s.
const RETRY_BUDGET_MS = readInt('VERTEX_RETRY_BUDGET_MS', 75000, 5000, 600000);
// Optional hard cap on attempts. 0 = no cap, only the time budget applies.
const MAX_ATTEMPTS = readInt('VERTEX_MAX_ATTEMPTS', 0, 0, 1000);
const INITIAL_RETRY_DELAY_MS = readInt('VERTEX_INITIAL_RETRY_DELAY_MS', 1000, 100, 30000);
const MAX_RETRY_DELAY_MS = readInt('VERTEX_MAX_RETRY_DELAY_MS', 10000, 1000, 60000);
// Timeout for a single attempt to get response headers from Vertex. A response
// that is already streaming is never cut by the retry budget.
const REQUEST_TIMEOUT_MS = readInt('VERTEX_REQUEST_TIMEOUT_MS', 120000, 10000, 600000);
// If a fallback model is set, switch to it after the primary model has been
// overloaded (429/503/529) for this long. The time budget is shared.
const FALLBACK_AFTER_MS = readInt('VERTEX_FALLBACK_AFTER_MS', 20000, 0, 600000);

// Flex PayGo (cheaper, may be throttled). Gemini only, and only on the global
// endpoint. Every Gemini request starts in flex; if Google answers with an
// overload error (429/503) the same request is sent again right away without
// flex (standard pay-as-you-go). Set VERTEX_FLEX=false to turn this off.
const FLEX_ENABLED = (process.env.VERTEX_FLEX || 'true').toLowerCase() !== 'false';

// This queue is local to a single Node/Cloud Run instance. It smooths bursts
// handled by this instance; it is not a project-wide distributed rate limiter.
const MAX_CONCURRENT_REQUESTS = readInt('MAX_CONCURRENT_REQUESTS', 2, 1, 100);
const MAX_QUEUE_LENGTH = readInt('MAX_QUEUE_LENGTH', 50, 0, 10000);
let activeRequests = 0;
const requestQueue = [];

// 529 = Anthropic "overloaded_error".
const RETRYABLE_STATUS_CODES = new Set([408, 429, 500, 502, 503, 504, 529]);
const OVERLOAD_STATUS_CODES = new Set([429, 503, 529]);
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

// Accepts "claude-x", "anthropic/claude-x", "google/gemini-x" and
// "publishers/anthropic/models/claude-x"; returns the bare model ID.
function normalizeModelName(raw) {
  return String(raw || '')
    .trim()
    .replace(/^publishers\/[^/]+\/models\//i, '')
    .replace(/^(google|anthropic)\//i, '');
}

function providerFor(modelName) {
  return /^claude/i.test(modelName) ? 'anthropic' : 'google';
}

// Sleep that ends early if the client disconnects (signal aborted).
function sleep(ms, signal) {
  return new Promise(resolve => {
    if (signal && signal.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    if (signal) signal.addEventListener('abort', done, { once: true });
  });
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

class ClientGoneError extends Error {
  constructor() {
    super('Client disconnected before the request finished.');
    this.name = 'ClientGoneError';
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
// Vertex AI request builders (Gemini and Claude)
// -----------------------------------------------------------------------------
function buildVertexUrl(modelName, stream) {
  const provider = providerFor(modelName);
  const location = provider === 'anthropic' ? ANTHROPIC_LOCATION : LOCATION;
  const baseUrl = location === 'global'
    ? 'https://aiplatform.googleapis.com'
    : `https://${location}-aiplatform.googleapis.com`;
  const action = provider === 'anthropic'
    ? (stream ? 'streamRawPredict' : 'rawPredict')
    : (stream ? 'streamGenerateContent?alt=sse' : 'generateContent');
  return `${baseUrl}/v1/projects/${encodeURIComponent(PROJECT_ID)}/locations/${encodeURIComponent(location)}/publishers/${provider}/models/${encodeURIComponent(modelName)}:${action}`;
}

function flexSupported(modelName) {
  return FLEX_ENABLED && providerFor(modelName) === 'google' && LOCATION === 'global';
}

function buildVertexHeaders(accessToken, useFlex) {
  const headers = {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${accessToken}`,
  };
  // Vertex AI selects Flex PayGo with this header (there is no service_tier field).
  if (useFlex) headers['X-Vertex-AI-LLM-Shared-Request-Type'] = 'flex';
  return headers;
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

function isSystemMessage(m) {
  return m.role === 'system' || m.role === 'developer';
}

function resolveMaxTokens(maxTokens) {
  const n = Number(maxTokens);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : DEFAULT_MAX_TOKENS;
}

function normalizeStop(stop) {
  const list = Array.isArray(stop) ? stop : (typeof stop === 'string' ? [stop] : []);
  return list.filter(s => typeof s === 'string' && s.length > 0);
}

function buildGeminiBody({ messages, maxTokens, temperature, stop }) {
  const systemMessages = messages.filter(isSystemMessage);
  const vertexMessages = messages
    .filter(m => !isSystemMessage(m))
    .map(m => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: contentToText(m.content) }],
    }));

  const body = {
    contents: vertexMessages,
    generationConfig: {
      maxOutputTokens: resolveMaxTokens(maxTokens),
      temperature: typeof temperature === 'number' ? temperature : 1.0,
    },
  };

  const stopSequences = normalizeStop(stop).slice(0, 5); // Gemini allows max 5
  if (stopSequences.length) body.generationConfig.stopSequences = stopSequences;

  if (systemMessages.length > 0) {
    body.systemInstruction = {
      parts: [{ text: systemMessages.map(m => contentToText(m.content)).join('\n\n') }],
    };
  }

  return body;
}

function buildAnthropicBody({ messages, maxTokens, temperature, stop }, stream) {
  const system = messages
    .filter(isSystemMessage)
    .map(m => contentToText(m.content))
    .filter(text => text.trim())
    .join('\n\n');

  // Claude rejects empty turns, so skip them and merge consecutive turns with
  // the same role into one.
  const turns = [];
  for (const m of messages) {
    if (isSystemMessage(m)) continue;
    const role = m.role === 'assistant' ? 'assistant' : 'user';
    const text = contentToText(m.content);
    if (!text.trim()) continue;
    const last = turns[turns.length - 1];
    if (last && last.role === role) last.content += `\n\n${text}`;
    else turns.push({ role, content: text });
  }

  // The first turn must come from the user.
  if (turns.length === 0 || turns[0].role !== 'user') {
    turns.unshift({ role: 'user', content: ANTHROPIC_START_MESSAGE });
  }

  // A final assistant turn is a "prefill"; Claude rejects trailing whitespace.
  const lastTurn = turns[turns.length - 1];
  if (lastTurn.role === 'assistant') lastTurn.content = lastTurn.content.replace(/\s+$/, '');

  const body = {
    anthropic_version: ANTHROPIC_VERSION,
    max_tokens: resolveMaxTokens(maxTokens),
    messages: turns,
  };
  if (system) body.system = system;
  // Claude accepts temperature only between 0 and 1.
  if (typeof temperature === 'number' && Number.isFinite(temperature)) {
    body.temperature = Math.min(1, Math.max(0, temperature));
  }
  const stopSequences = normalizeStop(stop).filter(s => s.trim());
  if (stopSequences.length) body.stop_sequences = stopSequences;
  if (stream) body.stream = true;
  return body;
}

function buildRequestBody(modelName, params, stream) {
  return providerFor(modelName) === 'anthropic'
    ? buildAnthropicBody(params, stream)
    : buildGeminiBody(params);
}

// -----------------------------------------------------------------------------
// Retry helpers
// -----------------------------------------------------------------------------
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

// Exponential backoff: 1s, 2s, 4s, 8s, then capped at MAX_RETRY_DELAY_MS,
// each with +/-50% jitter so parallel requests do not retry in lockstep.
function retryDelay(retryIndex, headers) {
  const retryAfter = getRetryAfterMs(headers);
  if (retryAfter !== null) {
    return Math.min(retryAfter, MAX_RETRY_DELAY_MS);
  }

  const base = Math.min(
    INITIAL_RETRY_DELAY_MS * (2 ** retryIndex),
    MAX_RETRY_DELAY_MS
  );
  return Math.min(Math.round(base * (0.5 + Math.random())), MAX_RETRY_DELAY_MS);
}

function isRetryableNetworkError(error) {
  if (!error) return false;
  // node-fetch v2 reports its own timeout as FetchError with type 'request-timeout'.
  if (error.type === 'request-timeout') return true;
  return RETRYABLE_NETWORK_CODES.has(error.code) || RETRYABLE_NETWORK_CODES.has(error.errno);
}

class VertexHttpError extends Error {
  constructor(status, bodyText, headers) {
    super(`Vertex AI returned HTTP ${status}`);
    this.name = 'VertexHttpError';
    this.status = status;
    this.bodyText = bodyText;
    this.headers = headers;
    this.retriesExhausted = false;
    this.attempts = 1;
    this.elapsedMs = 0;
  }
}

async function getAccessToken() {
  const client = await auth.getClient();
  const tokenResult = await client.getAccessToken();
  const token = tokenResult && tokenResult.token;
  if (!token) throw new Error('Google Cloud access token is unavailable. Check the Cloud Run service account permissions.');
  return token;
}

// -----------------------------------------------------------------------------
// Claude streaming pre-check
// -----------------------------------------------------------------------------
// Claude can answer a streaming call with HTTP 200 and then immediately send an
// "overloaded_error" event. Reading the first event before replying to the
// client lets the proxy retry that case like a normal 529.
function peekFirstSseEvent(body, timeoutMs) {
  return new Promise(resolve => {
    const decoder = new StringDecoder('utf8');
    let text = '';
    let done = false;

    // Keep a listener attached so a late socket error can never crash the process.
    body.on('error', () => {});

    const finish = (event, extra = {}) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      body.removeListener('data', onData);
      body.removeListener('end', onEnd);
      body.removeListener('error', onError);
      body.pause();
      resolve({ decoder, prefix: text, event, ...extra });
    };

    const onData = chunk => {
      text += typeof chunk === 'string' ? chunk : decoder.write(chunk);
      const lines = text.split(/\r?\n/);
      lines.pop(); // the last line may still be incomplete
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        let data;
        try { data = JSON.parse(trimmed.slice(5).trim()); } catch (_) { continue; }
        if (data && data.type === 'ping') continue;
        finish(data);
        return;
      }
    };
    const onEnd = () => finish(null, { ended: true });
    const onError = error => finish({ type: 'error', error: { type: 'stream_error', message: error.message } });
    const timer = setTimeout(() => finish(null, { timedOut: true }), timeoutMs);

    body.on('data', onData);
    body.once('end', onEnd);
    body.once('error', onError);
  });
}

const ANTHROPIC_ERROR_STATUS = {
  overloaded_error: 529,
  rate_limit_error: 429,
  api_error: 500,
  timeout_error: 504,
  stream_error: 502,
  invalid_request_error: 400,
  authentication_error: 401,
  permission_error: 403,
  not_found_error: 404,
  request_too_large: 413,
};

function anthropicPeekFailure(peek) {
  if (!peek.event) {
    if (peek.timedOut) return { status: 504, bodyText: JSON.stringify({ error: { message: 'Claude did not start streaming in time.' } }) };
    return { status: 502, bodyText: JSON.stringify({ error: { message: 'Claude returned an empty stream.' } }) };
  }
  if (peek.event.type === 'error') {
    const errType = peek.event.error && peek.event.error.type;
    return { status: ANTHROPIC_ERROR_STATUS[errType] || 500, bodyText: JSON.stringify(peek.event) };
  }
  return null;
}

/**
 * Calls Vertex and keeps retrying retryable failures with exponential backoff
 * until RETRY_BUDGET_MS has passed. One time budget covers the primary model
 * and the optional fallback model (which may be from the other provider).
 * Stops immediately if the client disconnects.
 */
async function callVertexWithRetry({ primaryModel, allowFallback, stream, params, accessToken, signal }) {
  const startedAt = Date.now();
  const deadline = startedAt + RETRY_BUDGET_MS;
  const fallbackAvailable = allowFallback && FALLBACK_MODEL && FALLBACK_MODEL !== primaryModel;

  let attempt = 0;
  let lastError = null;
  let usingFallback = false;
  const payloadCache = new Map();
  // Models for which flex already got an overload error during this request.
  const flexDisabledFor = new Set();

  for (;;) {
    if (signal.aborted) throw new ClientGoneError();

    if (!usingFallback && fallbackAvailable
        && lastError instanceof VertexHttpError
        && OVERLOAD_STATUS_CODES.has(lastError.status)
        && Date.now() - startedAt >= FALLBACK_AFTER_MS) {
      usingFallback = true;
      console.warn(JSON.stringify({
        event: 'vertex_fallback',
        fromModel: primaryModel,
        toModel: FALLBACK_MODEL,
        status: lastError.status,
        elapsedMs: Date.now() - startedAt,
      }));
    }

    const modelName = usingFallback ? FALLBACK_MODEL : primaryModel;
    const provider = providerFor(modelName);
    if (!payloadCache.has(modelName)) {
      payloadCache.set(modelName, JSON.stringify(buildRequestBody(modelName, params, stream)));
    }
    attempt += 1;

    const useFlex = flexSupported(modelName) && !flexDisabledFor.has(modelName);
    let skipBackoff = false;
    let response = null;
    let retryHeaders = null;
    try {
      response = await fetch(buildVertexUrl(modelName, stream), {
        method: 'POST',
        headers: buildVertexHeaders(accessToken, useFlex),
        body: payloadCache.get(modelName),
        timeout: REQUEST_TIMEOUT_MS,
        signal,
      });
    } catch (error) {
      if (signal.aborted) throw new ClientGoneError();
      if (!isRetryableNetworkError(error)) throw error;
      lastError = error;
    }

    if (response) {
      retryHeaders = response.headers;
      let httpError = null;

      if (response.ok) {
        let peek = null;
        if (stream && provider === 'anthropic') {
          peek = await peekFirstSseEvent(response.body, REQUEST_TIMEOUT_MS);
          if (signal.aborted) throw new ClientGoneError();
          const failure = anthropicPeekFailure(peek);
          if (failure) {
            response.body.destroy();
            httpError = new VertexHttpError(failure.status, failure.bodyText, null);
            retryHeaders = null;
          }
        }

        if (!httpError) {
          if (attempt > 1) {
            console.log(JSON.stringify({
              event: 'vertex_retry_succeeded',
              model: modelName,
              attempts: attempt,
              flex: useFlex,
              elapsedMs: Date.now() - startedAt,
            }));
          }
          return { response, modelName, provider, peek, flex: useFlex };
        }
      } else {
        const bodyText = await response.text().catch(() => '');
        httpError = new VertexHttpError(response.status, bodyText, response.headers);
      }

      httpError.attempts = attempt;
      httpError.elapsedMs = Date.now() - startedAt;
      // 400, 401, 403, 404 etc. will not fix themselves: fail fast.
      if (!RETRYABLE_STATUS_CODES.has(httpError.status)) throw httpError;
      lastError = httpError;

      // Flex was overloaded: resend the same request right away, without flex.
      if (useFlex && OVERLOAD_STATUS_CODES.has(httpError.status)) {
        flexDisabledFor.add(modelName);
        skipBackoff = true;
        console.warn(JSON.stringify({
          event: 'vertex_flex_fallback',
          model: modelName,
          stream,
          status: httpError.status,
          attempt,
          elapsedMs: Date.now() - startedAt,
        }));
      }
    }

    if (MAX_ATTEMPTS > 0 && attempt >= MAX_ATTEMPTS) break;
    const remaining = deadline - Date.now();
    if (remaining <= 0) break;

    if (skipBackoff) continue;

    // Never sleep past the deadline; the last attempt happens right at the end.
    const delay = Math.min(retryDelay(attempt - 1, retryHeaders), remaining);
    console.warn(JSON.stringify({
      event: 'vertex_retry',
      model: modelName,
      stream,
      status: lastError instanceof VertexHttpError ? lastError.status : undefined,
      errorCode: lastError instanceof VertexHttpError
        ? undefined
        : (lastError.code || lastError.type || lastError.name || 'UNKNOWN'),
      attempt,
      nextAttempt: attempt + 1,
      delayMs: delay,
      elapsedMs: Date.now() - startedAt,
      budgetLeftMs: remaining,
    }));
    await sleep(delay, signal);
  }

  if (lastError instanceof VertexHttpError) {
    lastError.retriesExhausted = true;
    lastError.attempts = attempt;
    lastError.elapsedMs = Date.now() - startedAt;
  }
  throw lastError || new Error('Vertex AI request failed after retries.');
}

// -----------------------------------------------------------------------------
// Response conversion helpers
// -----------------------------------------------------------------------------
function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch (_) {
    return text;
  }
}

function upstreamMessage(parsedBody) {
  if (parsedBody && typeof parsedBody === 'object') {
    const inner = Array.isArray(parsedBody) ? parsedBody[0] : parsedBody;
    if (inner && inner.error && typeof inner.error.message === 'string') return inner.error.message;
  }
  if (typeof parsedBody === 'string' && parsedBody) return parsedBody.slice(0, 500);
  return '';
}

function geminiFinishReason(vertexReason) {
  if (!vertexReason) return null;
  if (vertexReason === 'MAX_TOKENS') return 'length';
  if (vertexReason === 'SAFETY' || vertexReason === 'BLOCKLIST' || vertexReason === 'PROHIBITED_CONTENT') {
    return 'content_filter';
  }
  return 'stop';
}

function anthropicFinishReason(stopReason) {
  if (!stopReason) return null;
  if (stopReason === 'max_tokens') return 'length';
  if (stopReason === 'refusal') return 'content_filter';
  return 'stop';
}

function parseGeminiResponse(data) {
  const candidate = data.candidates && data.candidates[0];
  const parts = candidate && candidate.content && Array.isArray(candidate.content.parts)
    ? candidate.content.parts
    : [];
  const usage = data.usageMetadata || {};
  const blocked = !candidate && data.promptFeedback && data.promptFeedback.blockReason;
  return {
    text: parts.map(part => typeof part.text === 'string' ? part.text : '').join(''),
    finishReason: blocked ? 'content_filter' : geminiFinishReason(candidate && candidate.finishReason),
    promptTokens: usage.promptTokenCount || 0,
    completionTokens: usage.candidatesTokenCount || 0,
  };
}

function parseAnthropicResponse(data) {
  const blocks = Array.isArray(data.content) ? data.content : [];
  const usage = data.usage || {};
  const promptTokens = (usage.input_tokens || 0)
    + (usage.cache_creation_input_tokens || 0)
    + (usage.cache_read_input_tokens || 0);
  return {
    text: blocks.filter(b => b && b.type === 'text').map(b => b.text || '').join(''),
    finishReason: anthropicFinishReason(data.stop_reason),
    promptTokens,
    completionTokens: usage.output_tokens || 0,
  };
}

// -----------------------------------------------------------------------------
// Streaming response conversion (Vertex SSE -> OpenAI-compatible SSE)
// -----------------------------------------------------------------------------
function streamVertexResponse(vertexResponse, res, modelName, completionId, provider, peek) {
  return new Promise(resolve => {
    const body = vertexResponse.body;
    const decoder = peek ? peek.decoder : new StringDecoder('utf8');
    let buffer = peek ? peek.prefix : '';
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

    const writeError = message => {
      if (res.destroyed || res.writableEnded) return;
      res.write(`event: error\ndata: ${JSON.stringify({ error: { message } })}\n\n`);
    };

    const handleGeminiEvent = data => {
      const parsed = parseGeminiResponse(data);
      if (parsed.text) writeChunk({ content: parsed.text });
      if (parsed.finishReason) writeChunk({}, parsed.finishReason);
    };

    const handleAnthropicEvent = data => {
      switch (data.type) {
        case 'content_block_delta':
          // Only visible text is forwarded; "thinking" deltas are skipped.
          if (data.delta && data.delta.type === 'text_delta' && data.delta.text) {
            writeChunk({ content: data.delta.text });
          }
          break;
        case 'message_delta': {
          const finishReason = anthropicFinishReason(data.delta && data.delta.stop_reason);
          if (finishReason) writeChunk({}, finishReason);
          break;
        }
        case 'error':
          console.error(JSON.stringify({ event: 'claude_stream_error', error: data.error }));
          writeError((data.error && data.error.message) || 'Claude stream returned an error.');
          break;
        default:
          break; // message_start, content_block_start/stop, message_stop, ping
      }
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

      if (provider === 'anthropic') handleAnthropicEvent(data);
      else handleGeminiEvent(data);
    };

    const processCompleteLines = () => {
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || '';
      for (const line of lines) processLine(line);
    };

    const onEnd = () => {
      buffer += decoder.end();
      if (buffer) processLine(buffer);
      buffer = '';
      finish();
    };

    // Text already read while checking the first event (Claude only).
    processCompleteLines();
    if (peek && peek.ended) {
      onEnd();
      return;
    }

    body.on('data', chunk => {
      buffer += typeof chunk === 'string' ? chunk : decoder.write(chunk);
      processCompleteLines();
    });

    body.on('end', onEnd);

    body.on('error', error => {
      if (error && error.name === 'AbortError') {
        // Client went away; nothing left to send.
        settled = true;
        resolve();
        return;
      }
      console.error('Vertex stream error:', error.message);
      writeError('Vertex AI stream was interrupted.');
      finish();
    });

    res.on('close', () => {
      if (!res.writableEnded && !settled) {
        body.destroy();
        settled = true;
        resolve();
      }
    });

    if (typeof body.resume === 'function') body.resume();
  });
}

// -----------------------------------------------------------------------------
// Routes
// -----------------------------------------------------------------------------
app.get('/', (req, res) => res.json({ status: 'ok' }));

app.get(['/v1/models', '/v1/v1/models'], (req, res) => {
  if (!checkAuth(req, res)) return;
  const ids = [...new Set([MODEL, FALLBACK_MODEL, ...EXTRA_MODELS].filter(Boolean))];
  res.json({
    object: 'list',
    data: ids.map(id => ({ id, object: 'model', created: 1700000000, owned_by: providerFor(id) })),
  });
});

async function handleChat(req, res) {
  if (!checkAuth(req, res)) return;

  // Abort waiting/retrying (and stop paying for generation) if the client
  // disconnects, e.g. the user cancels or regenerates in JanitorAI.
  const clientAbort = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) clientAbort.abort();
  });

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

    const modelName = normalizeModelName(body.model || MODEL);
    if (!modelName) return res.status(400).json({ error: 'Model name cannot be empty.' });

    const stream = body.stream === true;
    const params = {
      messages,
      maxTokens: body.max_tokens ?? body.max_completion_tokens,
      temperature: body.temperature,
      stop: body.stop,
    };

    releaseSlot = await acquireRequestSlot();
    if (clientAbort.signal.aborted) throw new ClientGoneError();

    const accessToken = await getAccessToken();
    const result = await callVertexWithRetry({
      primaryModel: modelName,
      allowFallback: modelName === MODEL,
      stream,
      params,
      accessToken,
      signal: clientAbort.signal,
    });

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
      await streamVertexResponse(vertexResponse, res, servedModel, completionId, result.provider, result.peek);
      return;
    }

    const responseText = await vertexResponse.text();
    const data = parseJson(responseText);
    if (typeof data !== 'object' || data === null) {
      return res.status(502).json({ error: { message: 'Vertex AI returned an invalid JSON response.', raw: responseText } });
    }

    const parsed = result.provider === 'anthropic'
      ? parseAnthropicResponse(data)
      : parseGeminiResponse(data);

    return res.json({
      id: completionId,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: servedModel,
      choices: [{
        index: 0,
        message: { role: 'assistant', content: parsed.text },
        finish_reason: parsed.finishReason || 'stop',
      }],
      usage: {
        prompt_tokens: parsed.promptTokens,
        completion_tokens: parsed.completionTokens,
        total_tokens: parsed.promptTokens + parsed.completionTokens,
      },
    });
  } catch (error) {
    if (error instanceof ClientGoneError || clientAbort.signal.aborted) {
      console.log(JSON.stringify({ event: 'client_disconnected' }));
      if (!res.writableEnded) res.end();
      return;
    }

    if (error instanceof QueueFullError) {
      res.setHeader('Retry-After', '3');
      return res.status(503).json({ error: { message: error.message, code: 'PROXY_QUEUE_FULL' } });
    }

    if (error instanceof VertexHttpError) {
      const parsedBody = parseJson(error.bodyText);
      const detail = upstreamMessage(parsedBody);
      console.error(JSON.stringify({
        event: error.retriesExhausted ? 'vertex_retries_exhausted' : 'vertex_request_failed',
        status: error.status,
        model: req.body && req.body.model ? req.body.model : MODEL,
        attempts: error.attempts,
        elapsedMs: error.elapsedMs,
        error: typeof parsedBody === 'string' ? parsedBody.slice(0, 1000) : parsedBody,
      }));
      if (res.headersSent) {
        if (!res.writableEnded) res.end();
        return;
      }

      const message = error.retriesExhausted
        ? `Vertex AI is overloaded or unavailable (HTTP ${error.status}). Gave up after ${error.attempts} attempts in ${Math.round(error.elapsedMs / 1000)}s.${detail ? ' ' + detail : ''}`
        : (detail || `Vertex AI returned HTTP ${error.status}.`);
      return res.status(error.status).json({
        error: { message, code: error.status, upstream: parsedBody },
      });
    }

    console.error('Proxy request failed:', error && error.stack ? error.stack : error);
    if (res.headersSent) {
      if (!res.writableEnded) res.end();
      return;
    }

    return res.status(502).json({
      error: {
        message: error && error.message ? error.message : 'Unexpected proxy error.',
        code: error && (error.code || error.type) ? (error.code || error.type) : 'PROXY_ERROR',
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
    anthropicLocation: ANTHROPIC_LOCATION,
    model: MODEL,
    provider: providerFor(MODEL),
    fallbackModel: FALLBACK_MODEL || null,
    fallbackAfterMs: FALLBACK_AFTER_MS,
    flexEnabled: FLEX_ENABLED && LOCATION === 'global',
    retryBudgetMs: RETRY_BUDGET_MS,
    maxAttempts: MAX_ATTEMPTS || 'unlimited (time budget only)',
    maxRetryDelayMs: MAX_RETRY_DELAY_MS,
    maxConcurrentRequestsPerInstance: MAX_CONCURRENT_REQUESTS,
  }));

  if (!PROJECT_ID) console.warn('WARNING: VERTEX_PROJECT is not configured.');
  if (!API_KEY && !ALLOW_UNAUTHENTICATED) {
    console.warn('WARNING: PROXY_API_KEY is not configured; chat routes will return HTTP 503.');
  }
});
