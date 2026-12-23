import { expect, it } from 'vitest'
import type { Context } from '@deepseek-ai/cordis'
import { Config } from '../src/config.js'
import { createEmbeddingProvider } from '../src/embedding.js'
import { MemoryRuntime } from '../src/runtime.js'
import type { MemoryRecord } from '../src/types.js'

it('停写仍能按回合记账：重复装配和改写查询只增益一次，下轮可再次增益', async () => {
  const config = Config({
    intake: { session: { enabled: false } },
    embedding: { mode: 'deterministic' }, reranker: { mode: 'deterministic' },
    score: { autoUseWeight: 0.5 }, section: { minRelevance: 0.55 },
  })
  const text = 'production database PostgreSQL'
  const [embedding] = await createEmbeddingProvider(config.embedding).embed([text])
  let record: MemoryRecord = {
    id: 'db', text, embedding: embedding!, imp: 4, valence: 0, arousal: 0, S: 4,
    epi: 0, red: 0, r_m: 0, tier: 'warm', con_route: { kind: 'pending' }, links: [],
    counters: { used_count: 0, suppressed_count: 0 }, flags: {},
    time_meta: { created_at: Date.now(), valid_at: Date.now() },
  }
  const unit = {
    loadAll: async () => ({ tables: { episodic: { db: record }, semantic: {} }, global: null }),
    async putRecord(_table: string, _key: string, value: MemoryRecord) { record = value },
    async close() {},
  }
  type Handler = (...args: unknown[]) => unknown
  const listeners = new Map<string, Handler[]>()
  const on = (event: string, cb: Handler) => {
    const handlers = listeners.get(event) ?? []
    handlers.push(cb)
    listeners.set(event, handlers)
    return () => listeners.delete(event)
  }
  const session = { id: 'one', header: { cwd: '/project' } }
  const agent = { id: session.id, session, ctx: { on } }
  const disposers: Array<() => unknown> = []
  const ctx = {
    on, agents: { list: () => [agent] }, tools: { register() {} }, logger: () => console,
    effect: (init: () => () => unknown) => disposers.push(init()),
    storage: { backend: { get: () => ({ kv: { open: async () => unit } }) } },
  } as unknown as Context
  await MemoryRuntime.start(ctx, config)
  const assemble = async (query: string) => {
    const message = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: query }] }
    for (const fn of listeners.get('agent/inbox/claimed')!) fn({ agent, message })
    const result = { sections: [] as { text: string }[] }
    for (const fn of listeners.get('system-prompt/assemble')!) await fn({}, {}, async () => result)
    expect(result.sections[0]?.text).toContain(text)
  }
  try {
    await assemble(text)
    await assemble(text)
    await assemble(`${text} deployment`)
    for (const fn of listeners.get('session/event')!) fn(session, { type: 'turn/end', data: { turn: 1 } })
    await assemble(text)
  } finally {
    for (const dispose of disposers.reverse()) await dispose()
  }
  expect(record.counters.used_count).toBe(2)
  expect(record.S).toBeCloseTo(4.5)
})
