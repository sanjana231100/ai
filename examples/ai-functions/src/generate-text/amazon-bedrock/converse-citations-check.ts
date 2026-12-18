import { createAmazonBedrock } from '@ai-sdk/amazon-bedrock';
import { EventStreamCodec } from '@smithy/eventstream-codec';
import { fromUtf8, toUtf8 } from '@smithy/util-utf8';
import { generateText, streamText } from 'ai';
import assert from 'node:assert/strict';

const modelId = 'anthropic.claude-3-haiku-20240307-v1:0';
const codec = new EventStreamCodec(toUtf8, fromUtf8);

const policyText = 'Refunds are available within 30 days of purchase.';
const reportText = 'Revenue increased by 25%.';

const messages = [
  {
    role: 'user' as const,
    content: [
      {
        type: 'file' as const,
        mediaType: 'text/plain',
        filename: 'policy.txt',
        data: new TextEncoder().encode(policyText),
        providerOptions: {
          bedrock: { citations: { enabled: true } },
        },
      },
      {
        type: 'file' as const,
        mediaType: 'image/png',
        data: Uint8Array.from([0, 1, 2, 3]),
      },
      {
        type: 'file' as const,
        mediaType: 'application/pdf',
        filename: 'report.pdf',
        data: Uint8Array.from([0, 1, 2, 3]),
        providerOptions: {
          bedrock: { citations: { enabled: true } },
        },
      },
      {
        type: 'text' as const,
        text: 'How long do I have to request a refund? Cite the document.',
      },
    ],
  },
];

function providerMetadata(metadata: Record<string, string | number>) {
  return {
    amazonBedrock: metadata,
    bedrock: metadata,
  };
}

function documentSource({
  id,
  mediaType,
  title,
  filename,
  metadata,
}: {
  id: string;
  mediaType: string;
  title: string;
  filename?: string;
  metadata: Record<string, string | number>;
}) {
  return {
    type: 'source',
    sourceType: 'document',
    id,
    mediaType,
    title,
    ...(filename != null ? { filename } : {}),
    providerMetadata: providerMetadata(metadata),
  };
}

const charMetadata = {
  citedText: policyText,
  documentIndex: 0,
  startCharIndex: 0,
  endCharIndex: policyText.length,
};
const pageMetadata = {
  citedText: reportText,
  documentIndex: 1,
  startPageNumber: 5,
  endPageNumber: 6,
};
const chunkMetadata = {
  citedText: 'within 30 days',
  documentIndex: 0,
  startChunkIndex: 2,
  endChunkIndex: 3,
};

const charCitation = {
  title: 'policy',
  sourceContent: [{ text: policyText }],
  location: {
    documentChar: {
      documentIndex: 0,
      start: 0,
      end: policyText.length,
    },
  },
};
const pageCitation = {
  title: 'report',
  sourceContent: [{ text: reportText }],
  location: {
    documentPage: { documentIndex: 1, start: 5, end: 6 },
  },
};
const chunkCitation = {
  title: 'policy',
  sourceContent: [{ text: 'within 30 days' }],
  location: {
    documentChunk: { documentIndex: 0, start: 2, end: 3 },
  },
};

function usage(inputTokens: number, outputTokens: number) {
  return {
    inputTokens,
    outputTokens,
    totalTokens: inputTokens + outputTokens,
  };
}

function encodeEvents(events: Array<{ type: string; data: object }>) {
  const frames = events.map(event =>
    codec.encode({
      headers: {
        ':message-type': { type: 'string', value: 'event' },
        ':event-type': { type: 'string', value: event.type },
      },
      body: fromUtf8(JSON.stringify({ ...event.data, p: 'checksum' })),
    }),
  );
  const bytes = new Uint8Array(
    frames.reduce((sum, frame) => sum + frame.length, 0),
  );
  let offset = 0;
  for (const frame of frames) {
    bytes.set(frame, offset);
    offset += frame.length;
  }
  return bytes;
}

function createModel(fetch: typeof globalThis.fetch) {
  return createAmazonBedrock({
    region: 'us-east-1',
    apiKey: 'test-key',
    fetch,
  });
}

function withoutId(value: object) {
  const record = { ...(value as Record<string, unknown>) };
  if (typeof record.id !== 'string' || record.id.length === 0) {
    throw new Error('source id must be a non-empty string');
  }
  delete record.id;
  return record;
}

function assertSources(actual: readonly object[], expected: readonly object[]) {
  assert.equal(actual.length, expected.length);
  const ids = actual.map(source => (source as { id?: unknown }).id);
  assert.equal(new Set(ids).size, ids.length);
  assert.deepEqual(actual.map(withoutId), expected.map(withoutId));
}

function jsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
}

function eventStreamResponse(events: Array<{ type: string; data: object }>) {
  return new Response(encodeEvents(events), {
    status: 200,
    headers: { 'content-type': 'application/vnd.amazon.eventstream' },
  });
}

async function readSources<T extends { type: string }>(
  stream: AsyncIterable<T>,
) {
  const parts: T[] = [];
  for await (const part of stream) {
    parts.push(part);
  }
  return parts.filter(part => part.type === 'source');
}

async function checkGenerate() {
  const urls: string[] = [];
  const bedrock = createModel(async (input, init) => {
    const url = String(input);
    urls.push(url);
    assert.equal(init?.method, 'POST');
    if (url.endsWith('/converse')) {
      return jsonResponse({
        output: {
          message: {
            role: 'assistant',
            content: [
              {
                citationsContent: {
                  content: [{ text: 'You have 30 days.' }],
                  citations: [charCitation, pageCitation],
                },
              },
              {
                citationsContent: {
                  content: [{ text: ' See the report.' }],
                  citations: [chunkCitation],
                },
              },
            ],
          },
        },
        stopReason: 'end_turn',
        usage: usage(20, 12),
      });
    }
    throw new Error(`unexpected url ${url}`);
  });

  const result = await generateText({
    model: bedrock(modelId),
    messages,
  });

  const expectedSources = [
    documentSource({
      id: 'src-1',
      mediaType: 'text/plain',
      title: 'policy',
      filename: 'policy.txt',
      metadata: charMetadata,
    }),
    documentSource({
      id: 'src-2',
      mediaType: 'application/pdf',
      title: 'report',
      filename: 'report.pdf',
      metadata: pageMetadata,
    }),
    documentSource({
      id: 'src-3',
      mediaType: 'text/plain',
      title: 'policy',
      filename: 'policy.txt',
      metadata: chunkMetadata,
    }),
  ];

  assert.equal(result.text, 'You have 30 days. See the report.');
  assert.notEqual(result.text, policyText);
  assertSources(result.sources, expectedSources);
  assert.ok(urls.some(url => url.endsWith('/converse')));
  assert.ok(urls.every(url => !url.endsWith('/converse-stream')));
}

async function checkGenerateWithoutCitations() {
  const bedrock = createModel(async () => {
    return jsonResponse({
      output: {
        message: {
          role: 'assistant',
          content: [{ text: 'Plain answer' }],
        },
      },
      stopReason: 'end_turn',
      usage: usage(4, 2),
    });
  });

  const result = await generateText({
    model: bedrock(modelId),
    messages,
  });

  assert.equal(result.text, 'Plain answer');
  assert.deepEqual(result.sources, []);
}

async function checkGenerateMalformedCitation() {
  const bedrock = createModel(async () => {
    return jsonResponse({
      output: {
        message: {
          role: 'assistant',
          content: [
            {
              citationsContent: {
                content: [{ text: 'Cited answer' }],
                citations: [
                  'not-an-object',
                  { title: 5, location: 'bad' },
                  pageCitation,
                ],
              },
            },
          ],
        },
      },
      stopReason: 'end_turn',
      usage: usage(8, 3),
    });
  });

  const result = await generateText({
    model: bedrock(modelId),
    messages,
  });

  assert.equal(result.text, 'Cited answer');
  assertSources(result.sources, [
    documentSource({
      id: 'src-1',
      mediaType: 'application/pdf',
      title: 'report',
      filename: 'report.pdf',
      metadata: pageMetadata,
    }),
  ]);
}

async function checkStream() {
  const urls: string[] = [];
  const bedrock = createModel(async input => {
    const url = String(input);
    urls.push(url);
    if (url.endsWith('/converse-stream')) {
      return eventStreamResponse([
        {
          type: 'contentBlockStart',
          data: { contentBlockIndex: 0, start: {} },
        },
        {
          type: 'contentBlockDelta',
          data: {
            contentBlockIndex: 0,
            delta: { citation: charCitation },
          },
        },
        {
          type: 'contentBlockDelta',
          data: {
            contentBlockIndex: 0,
            delta: { text: 'You have 30 days' },
          },
        },
        {
          type: 'contentBlockStop',
          data: { contentBlockIndex: 0 },
        },
        {
          type: 'contentBlockStart',
          data: { contentBlockIndex: 1, start: {} },
        },
        {
          type: 'contentBlockDelta',
          data: {
            contentBlockIndex: 1,
            delta: { citation: pageCitation },
          },
        },
        {
          type: 'contentBlockDelta',
          data: {
            contentBlockIndex: 1,
            delta: { text: '. See the report.' },
          },
        },
        {
          type: 'contentBlockStop',
          data: { contentBlockIndex: 1 },
        },
        {
          type: 'messageStop',
          data: { stopReason: 'end_turn' },
        },
        {
          type: 'metadata',
          data: { usage: usage(20, 8) },
        },
      ]);
    }
    throw new Error(`unexpected url ${url}`);
  });

  const result = streamText({
    model: bedrock(modelId),
    messages,
  });
  const sourceParts = await readSources(result.stream);
  const text = await result.text;
  const sources = await result.sources;
  const expectedSources = [
    documentSource({
      id: 'src-1',
      mediaType: 'text/plain',
      title: 'policy',
      filename: 'policy.txt',
      metadata: charMetadata,
    }),
    documentSource({
      id: 'src-2',
      mediaType: 'application/pdf',
      title: 'report',
      filename: 'report.pdf',
      metadata: pageMetadata,
    }),
  ];

  assert.equal(text, 'You have 30 days. See the report.');
  assert.notEqual(text, policyText);
  assertSources(sourceParts, expectedSources);
  assert.deepEqual(sources, sourceParts);
  assert.ok(urls.some(url => url.endsWith('/converse-stream')));
}

async function checkStreamWithoutCitations() {
  const bedrock = createModel(async () => {
    return eventStreamResponse([
      {
        type: 'contentBlockDelta',
        data: { contentBlockIndex: 0, delta: { text: 'Plain answer' } },
      },
      {
        type: 'contentBlockStop',
        data: { contentBlockIndex: 0 },
      },
      {
        type: 'messageStop',
        data: { stopReason: 'end_turn' },
      },
    ]);
  });

  const result = streamText({
    model: bedrock(modelId),
    prompt: 'Hello',
  });
  const sourceParts = await readSources(result.stream);

  assert.equal(await result.text, 'Plain answer');
  assert.deepEqual(sourceParts, []);
  assert.deepEqual(await result.sources, []);
}

async function checkStreamMalformedCitations() {
  const bedrock = createModel(async () => {
    return eventStreamResponse([
      {
        type: 'contentBlockDelta',
        data: {
          contentBlockIndex: 0,
          delta: { citation: 'not-an-object' },
        },
      },
      {
        type: 'contentBlockDelta',
        data: {
          contentBlockIndex: 0,
          delta: { citation: { title: 5, location: 'bad' } },
        },
      },
      {
        type: 'contentBlockDelta',
        data: {
          contentBlockIndex: 0,
          delta: { citation: { title: 'partial' } },
        },
      },
      {
        type: 'contentBlockDelta',
        data: {
          contentBlockIndex: 0,
          delta: {
            citation: {
              location: { documentChar: { documentIndex: 0, start: 0 } },
            },
          },
        },
      },
      {
        type: 'contentBlockDelta',
        data: { contentBlockIndex: 0, delta: { text: 'Still here' } },
      },
      {
        type: 'contentBlockStop',
        data: { contentBlockIndex: 0 },
      },
      {
        type: 'messageStop',
        data: { stopReason: 'end_turn' },
      },
    ]);
  });

  const result = streamText({
    model: bedrock(modelId),
    messages,
  });
  const sourceParts = await readSources(result.stream);

  assert.equal(await result.text, 'Still here');
  assertSources(sourceParts, [
    documentSource({
      id: 'src-1',
      mediaType: 'text/plain',
      title: 'policy.txt',
      filename: 'policy.txt',
      metadata: { documentIndex: 0, startCharIndex: 0 },
    }),
  ]);
  assert.deepEqual(await result.sources, sourceParts);
}

await checkGenerate();
await checkGenerateWithoutCitations();
await checkGenerateMalformedCitation();
await checkStream();
await checkStreamWithoutCitations();
await checkStreamMalformedCitations();

console.log('converse citation checks passed');
