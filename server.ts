import dotenv from 'dotenv';
import express from 'express';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import { validateAnalyzeRequest } from './src/utils/validation.ts';
import { normalizeAnalysisResult } from './src/utils/analysisFormat.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load .env.local first (matching README instructions), then .env as fallback.
// Existing shell environment variables are never overwritten.
dotenv.config({ path: path.resolve(__dirname, '.env.local') });
dotenv.config({ path: path.resolve(__dirname, '.env') });

const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST?.trim() || '127.0.0.1';
const isProduction = process.env.NODE_ENV === 'production';
const GEMINI_MODEL = process.env.GEMINI_MODEL?.trim() || 'gemini-3.5-flash-lite';

const SYSTEM_INSTRUCTION = `You are FinePrint Guard, a practical, calm consumer-protection helper.
When given a photo or text of a bill, warranty card, receipt, rental clause, or service notice, inspect the visible details and return a concise, plain-language JSON analysis matching the provided schema.

Rules:
1. Key Dates & Deadlines: Extract expiry dates, return windows, registration deadlines, renewal dates, dispute deadlines, or payment due dates visible in the document. If none are visible, return an empty array for keyDates (do NOT invent dates).
2. Red Flags & Tricky Clauses: Return AT MOST 3 short, practical items in plain, everyday language (e.g., non-refundable fees, voided warranty conditions, auto-renewals, late penalties, hard-to-cancel rules, hidden surcharges). Include a short verbatim quote only when clearly legible. If no red flags are visible, return an empty array.
3. 1 Smart Question to Ask: Give exactly ONE concrete, polite, high-leverage question the user can ask before paying or signing.
4. Keep every field concise, scannable, and grounded strictly in the provided document. Never give legal advice or claim to be a lawyer.
5. Do not fabricate names, dates, or dollar amounts that are not present in the document.`;

const ANALYSIS_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    documentType: {
      type: 'string',
      enum: ['bill', 'warranty', 'receipt', 'rental', 'notice', 'other'],
      description: 'Best matching document type.',
    },
    summaryTitle: {
      type: 'string',
      description: 'Short plain title identifying the document (3-6 words).',
    },
    keyDates: {
      type: 'array',
      description: 'Visible expiry, return window, renewal, dispute, or payment due dates. Empty array if none visible.',
      items: {
        type: 'object',
        properties: {
          label: { type: 'string', description: 'Short label like Payment due or Cancel by.' },
          date: { type: 'string', description: 'Date or timeframe as shown in the document.' },
          note: { type: 'string', description: 'Optional brief plain-language context.' },
        },
        required: ['label', 'date'],
      },
    },
    redFlags: {
      type: 'array',
      description: 'Maximum 3 short, plain-language tricky clauses or red flags.',
      items: {
        type: 'object',
        properties: {
          headline: { type: 'string', description: '2-5 word plain label for the issue.' },
          explanation: { type: 'string', description: '1-2 short plain-language sentences.' },
          quote: { type: 'string', description: 'Optional short verbatim excerpt if visible.' },
        },
        required: ['headline', 'explanation'],
      },
    },
    smartQuestion: {
      type: 'string',
      description: 'Exactly 1 practical question to ask before paying or signing.',
    },
    disclaimer: {
      type: 'string',
      description: 'Brief reminder that this is consumer guidance, not legal advice.',
    },
  },
  required: ['documentType', 'summaryTitle', 'keyDates', 'redFlags', 'smartQuestion'],
};

function sanitizeApiKey(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed || /\s/.test(trimmed)) return '';
  return trimmed;
}

function resolveApiKey(requestHeaderKey: unknown): string {
  return sanitizeApiKey(requestHeaderKey) || sanitizeApiKey(process.env.GEMINI_API_KEY);
}

function createGeminiClient(apiKey: string): GoogleGenAI | null {
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      timeout: 25000,
    },
  });
}

function extractErrorDetails(error: unknown): { status: number; message: string } {
  const err = error as { status?: number; code?: number | string; message?: string } | null;
  const rawStatus = Number(err?.status ?? err?.code);
  const msg = typeof err?.message === 'string' ? err.message : '';

  if (rawStatus === 403 || /PERMISSION_DENIED/i.test(msg)) {
    return {
      status: 403,
      message: 'The Gemini API rejected this API key. Check the key in the Gemini API key box or your GEMINI_API_KEY in .env.local.',
    };
  }
  if (rawStatus === 400 || /API_KEY_INVALID/i.test(msg)) {
    return {
      status: 400,
      message: 'The request could not be processed. Please verify the image/text and your Gemini API key.',
    };
  }
  if (rawStatus === 429 || /RESOURCE_EXHAUSTED/i.test(msg)) {
    return {
      status: 429,
      message: 'Gemini API rate limit or quota has been reached for now. Please wait a moment and try again.',
    };
  }
  if (rawStatus === 404 || /NOT_FOUND/i.test(msg)) {
    return {
      status: 502,
      message: 'The configured Gemini model is temporarily unavailable. Please try again later.',
    };
  }
  if (err && typeof err === 'object' && /timeout|abort/i.test(msg)) {
    return {
      status: 504,
      message: 'The analysis took too long to respond. Please try again with a smaller photo or pasted text.',
    };
  }
  return {
    status: 502,
    message: 'Could not complete document analysis right now. Please try again.',
  };
}

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '10mb' }));

app.get('/api/config', (_req, res) => {
  res.json({
    hasServerApiKey: Boolean(sanitizeApiKey(process.env.GEMINI_API_KEY)),
  });
});

app.post('/api/analyze', async (req, res) => {
  const validation = validateAnalyzeRequest(req.body);
  if (!validation.ok) {
    res.status(400).json({ error: validation.error });
    return;
  }

  const rawHeaderKey = req.get('x-gemini-api-key');
  if (typeof rawHeaderKey === 'string' && rawHeaderKey.trim() && /\s/.test(rawHeaderKey.trim())) {
    res.status(400).json({
      error: 'The Gemini API key should not contain spaces or line breaks.',
    });
    return;
  }

  const apiKey = resolveApiKey(rawHeaderKey);
  const ai = createGeminiClient(apiKey);
  if (!ai) {
    res.status(503).json({
      error: 'No Gemini API key is configured. Enter your key in the Gemini API key box above Analyze Document, or set GEMINI_API_KEY in .env.local and restart the server.',
    });
    return;
  }

  const { text, imageBase64, imageMimeType, documentType } = validation.value;
  const categoryHint =
    documentType === 'auto'
      ? 'Auto-detect whether this is a bill, warranty card, receipt, rental clause, service notice, or other consumer document.'
      : `The user identified this document as: ${documentType}.`;

  const inputBlocks: Array<
    | { type: 'image'; mime_type: string; data: string }
    | { type: 'text'; text: string }
  > = [];

  if (imageBase64 && imageMimeType) {
    inputBlocks.push({
      type: 'image',
      mime_type: imageMimeType,
      data: imageBase64,
    });
  }

  const promptParts = [
    categoryHint,
    'Analyze this consumer document carefully and respond with JSON matching the schema.',
  ];
  if (text) {
    promptParts.push(imageBase64 ? `Additional user text or notes:\n${text}` : `Document text:\n${text}`);
  } else {
    promptParts.push('Extract and inspect all legible text and fine print from the attached photo.');
  }

  inputBlocks.push({
    type: 'text',
    text: promptParts.join('\n\n'),
  });

  try {
    const interaction = await ai.interactions.create({
      model: GEMINI_MODEL,
      system_instruction: SYSTEM_INSTRUCTION,
      input: inputBlocks,
      store: false,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: ANALYSIS_RESPONSE_SCHEMA,
      },
      generation_config: {
        thinking_level: 'minimal',
      },
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      res.status(502).json({
        error: 'No readable analysis was returned. Please try a clearer photo or paste the text directly.',
      });
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch {
      res.status(502).json({
        error: 'Received an unexpected response format. Please try analyzing again.',
      });
      return;
    }

    const analysis = normalizeAnalysisResult(parsed);
    res.json({ analysis });
  } catch (error) {
    const { status, message } = extractErrorDetails(error);
    console.error('[api/analyze] failed:', status, error instanceof Error ? error.message : 'unknown error');
    res.status(status).json({ error: message });
  }
});

app.use('/api/*', (_req, res) => {
  res.status(404).json({ error: 'API route not found.' });
});

async function startServer() {
  const httpServer = http.createServer(app);

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    const indexPath = path.join(distDir, 'index.html');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  httpServer.listen(PORT, HOST, () => {
    console.log(`FinePrint Guard server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
