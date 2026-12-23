import { describe, expect, it } from 'vitest'
import { WritePipeline, type MemoryStoreLike } from '../src/write-path.js'
import { Config } from '../src/config.js'
import type { EmbeddingProvider, InternalLlm, MemoryRecord, SemanticNode } from '../src/types.js'

const config = Config({
  embedding: { mode: 'deterministic', dimensions: 8, batchSize: 8 },
  write: { messageWindow: 10, maxInputTokens: 4096, maxCandidates: 8, minImportance: 3, contradictionTopK: 5, contradictionMinCos: 0.8 },
  retrieval: { l0TopK: 100, cslsTopK: 20, rerankTopK: 8, mmrTopK: 5, mmrLambda: 0.6, cslsK: 10, contextTurns: 3, coldCueBoost: 0.1, cueThreshold: 0.3, pprSeedK: 8, pprDamping: 0.5, pprWeight: 0.2 },
  tier: { hotThreshold: 8, coldThreshold: 2 },
  graph: { synonymCos: 0.8, maxDegree: 8 },
})

function makeRecord(over: Partial<MemoryRecord> = {}): MemoryRecord {
  const now = 1_000
  return {
    id: over.id ?? 'existing-1',
    text: over.text ?? 'existing text',
    embedding: over.embedding ?? [1, 0, 0, 0, 0, 0, 0, 0],
    imp: 5, valence: 0, arousal: 0,
    epi: 0, red: 0, r_m: 0, tier: 'warm',
    con_route: { kind: 'pending' }, links: [], S: 5,
    counters: { used_count: 0, suppressed_count: 0 },
    time_meta: { created_at: now, valid_at: now },
    flags: {},
    ...over,
  }
}

function makeNode(over: Partial<SemanticNode> = {}): SemanticNode {
  return {
    id: over.id ?? 'node-1',
    gist: over.gist ?? 'node gist',
    embedding: over.embedding ?? [1, 0, 0, 0, 0, 0, 0, 0],
    epi: 0, links: [], member_refs: [],
    time_meta: { created_at: 1_000, valid_at: 1_000 },
    S: 5, r_m: 0,
    ...over,
  }
}

/** 记录调用序的假存储。 */
class FakeStore implements MemoryStoreLike {
  readonly records = new Map<string, MemoryRecord>()
  readonly nodes = new Map<string, SemanticNode>()
  readonly softInvalidations: Array<{ id: string; by: string }> = []
  readonly nodeInvalidations: Array<{ id: string; by: string }> = []
  readonly refreshed: string[] = []
  similarCalls: number = 0
  similarNodesCalls: number = 0
  /** 控制 similar() 返回什么；为空时对已入库记录算真实余弦（与 MemoryStore 语义一致）。 */
  nextNeighbors: Array<{ id: string; cos: number; record: MemoryRecord }> = []
  /** 控制 similarNodes() 返回什么。 */
  nextNodeNeighbors: Array<{ id: string; cos: number; node: SemanticNode }> = []

  get(id: string) { return this.records.get(id) }
  getNode(id: string) { return this.nodes.get(id) }
  validMemories(): readonly MemoryRecord[] {
    return [...this.records.values()].filter((r) => !r.flags.forgotten && r.time_meta.invalid_at === undefined)
  }
  validNodes(): readonly SemanticNode[] {
    return [...this.nodes.values()].filter((n) => !n.forgotten && n.time_meta.invalid_at === undefined)
  }
  similar(vector: readonly number[], _k: number): readonly { id: string; cos: number; record: MemoryRecord }[] {
    this.similarCalls++
    if (this.nextNeighbors.length > 0) return this.nextNeighbors
    return this.validMemories()
      .map((record) => ({ id: record.id, cos: cosine(vector, record.embedding), record }))
      .sort((a, b) => b.cos - a.cos)
  }
  similarNodes(vector: readonly number[], _k: number): readonly { id: string; cos: number; node: SemanticNode }[] {
    this.similarNodesCalls++
    if (this.nextNodeNeighbors.length > 0) return this.nextNodeNeighbors
    return this.validNodes()
      .map((node) => ({ id: node.id, cos: cosine(vector, node.embedding), node }))
      .sort((a, b) => b.cos - a.cos)
  }
  async commitRecord(record: MemoryRecord, target?: { id: string; layer: 'episodic' | 'semantic' }): Promise<void> {
    this.records.set(record.id, record)
    if (!target) return
    const { id } = target
    const by = record.id
    const invalid_at = record.time_meta.valid_at
    if (target.layer === 'semantic') {
      this.nodeInvalidations.push({ id, by })
      const node = this.nodes.get(id)!
      this.nodes.set(id, { ...node, time_meta: { ...node.time_meta, invalid_at }, superseded_by: by })
    } else {
      this.softInvalidations.push({ id, by })
      const old = this.records.get(id)!
      this.records.set(id, { ...old, time_meta: { ...old.time_meta, invalid_at }, flags: { ...old.flags, superseded_by: by } })
    }
  }
  async refreshNeighborhood(id: string): Promise<{ r_m: number; red: number }> {
    this.refreshed.push(id)
    const record = this.records.get(id)
    if (record) this.records.set(id, { ...record, r_m: 0.42, red: 0.3 })
    return { r_m: 0.42, red: 0.3 }
  }
}

function cosine(a: readonly number[], b: readonly number[]): number {
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const x = a[i] ?? 0
    const y = b[i] ?? 0
    dot += x * y
    na += x * x
    nb += y * y
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb)
  return denom === 0 ? 0 : dot / denom
}

class FakeLlm implements InternalLlm {
  private queue: string[]
  readonly completions: Array<{ system: string; user: string; signal?: AbortSignal }> = []
  constructor(replies: string[]) { this.queue = [...replies] }
  async complete(system: string, user: string, signal?: AbortSignal): Promise<string> {
    this.completions.push({ system, user, signal })
    const reply = this.queue.shift()
    if (reply === undefined) throw new Error('FakeLlm exhausted')
    return reply
  }
}

const embedding: EmbeddingProvider = {
  dimensions: 8,
  async embed(texts: readonly string[]) {
    return texts.map((text, i) => {
      const v = new Array(8).fill(0)
      v[i % 8] = 1
      void text
      return v
    })
  },
}

const MESSAGES = [{ role: 'user' as const, text: '我把默认数据库从 MySQL 换成了 Postgres' }]

function importance(score: number): string {
  return JSON.stringify({ importance: score, valence: 0, arousal: 0, reasons: ['decision'] })
}

function extraction(score: number, ...texts: string[]): string {
  return JSON.stringify({
    memories: texts.map((text) => ({ text, importance: score, valence: -0.3, arousal: 0.6, reasons: ['decision'] })),
    turn_mood: { valence: 0, arousal: 0 },
  })
}

describe('WritePipeline.add', () => {
  it('主动保存不受抽取阈值限制；同轮结束再抽到同一句时不重复入库', async () => {
    const text = '发布前须让值班同事确认'
    const origin = { session_id: 's1', turn: 4, seq: 17 }
    const store = new FakeStore()
    const llm = new FakeLlm([importance(2), extraction(7, text)])
    const pipeline = new WritePipeline({ llm, embedding, store, config })

    const result = await pipeline.add(text, origin)
    expect(result.added).toBe(true)
    expect(store.records.get(result.id)).toMatchObject({ text, origin, imp: 2, S: 2 })
    expect(store.get(result.id)?.origin?.source).toBe('add')
    expect(await pipeline.add(text, origin)).toEqual({ added: false, id: result.id })
    const outcome = await pipeline.processTurn('s1', 4, [{ role: 'user', text }])
    expect(outcome.written).toEqual([])
    expect(outcome.dropped).toBe(0)
    expect(store.records.size).toBe(1)
  })

  it('近义陈述返回已有记忆 ID，不把判重误报为新增', async () => {
    const store = new FakeStore()
    store.records.set('db', makeRecord({ id: 'db', text: '生产环境用 PostgreSQL' }))
    const llm = new FakeLlm([importance(8), '{"index":0,"verdict":"duplicate"}'])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    expect(await pipeline.add('生产库是 Postgres')).toEqual({ added: false, id: 'db' })
    expect(store.records.size).toBe(1)
  })

  it('并发相同 add 只写一次；异常不会毒化等待中的写入', async () => {
    const store = new FakeStore()
    const llm = new FakeLlm([importance(5)])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const failed = pipeline.add('password=do-not-store')
    const first = pipeline.add('生产库是 Postgres')
    const other = pipeline.add('生产库是 Postgres')
    await expect(failed).rejects.toThrow()
    const result = await first
    expect(result.added).toBe(true)
    expect(await other).toEqual({ added: false, id: result.id })
    expect(store.records.size).toBe(1)
    expect(llm.completions).toHaveLength(1)
  })
})

describe('WritePipeline.update', () => {
  it('明确替换目标、保留历史，其他近邻即使被判矛盾也不失效；同一版本只可替换一次', async () => {
    const store = new FakeStore()
    store.records.set('old', makeRecord({ id: 'old', text: '用户使用 MySQL' }))
    store.records.set('other', makeRecord({ id: 'other', text: '业务团队使用 MySQL' }))
    const llm = new FakeLlm([importance(2), '{"index":0,"verdict":"contradicts"}'])
    const pipeline = new WritePipeline({ llm, embedding, store, config, now: () => 2000 })
    const origin = { session_id: 's1', turn: 4, seq: 17 }
    const [result, stale] = await Promise.all([
      pipeline.update('old', '用户改用 Postgres', origin),
      pipeline.update('old', '用户改用 SQLite', origin),
    ])
    expect(result.updated).toBe(true)
    expect(stale.updated).toBe(false)
    expect(store.get('old')).toMatchObject({
      text: '用户使用 MySQL', time_meta: { invalid_at: 2000 }, flags: { superseded_by: result.id },
    })
    expect(store.get('other')!.time_meta.invalid_at).toBeUndefined()
    expect(store.get(result.id!)).toMatchObject({
      text: '用户改用 Postgres', imp: 2, origin: { ...origin, source: 'update' },
      links: [{ kind: 'supersedes', target: 'old' }],
    })
    expect(llm.completions).toHaveLength(2)
    expect(llm.completions[1]!.user).not.toContain('用户使用 MySQL')
  })

  it('修订有效语义节点为新记录，刷新失败仍返回已提交的 id', async () => {
    const store = new FakeStore()
    store.nodes.set('gist', makeNode({ id: 'gist' }))
    store.refreshNeighborhood = async () => { throw new Error('sensitive database error') }
    const logs: string[] = []
    const pipeline = new WritePipeline({
      llm: new FakeLlm([importance(7)]), embedding, store, config, now: () => 3000, log: (m) => logs.push(m),
    })
    const result = await pipeline.update('gist', '不同的摘要')
    expect(result.updated).toBe(true)
    expect(store.getNode('gist')).toMatchObject({ time_meta: { invalid_at: 3000 }, superseded_by: result.id })
    expect(store.get(result.id!)?.links).toEqual([{ kind: 'supersedes', target: 'gist' }])
    expect(logs).toHaveLength(1)
    expect(logs[0]).not.toContain('sensitive')
  })

  it('不存在、失效、已遗忘或压缩的目标不可修订；空白、敏感或完全重复的内容不送模型', async () => {
    const store = new FakeStore()
    const inactive = { created_at: 1, valid_at: 1, invalid_at: 2 }
    store.records.set('old', makeRecord({ id: 'old', time_meta: inactive }))
    store.records.set('gone', makeRecord({ id: 'gone', flags: { forgotten: true } }))
    store.records.set('member', makeRecord({ id: 'member', flags: { compressed_into: 'gist' } }))
    store.nodes.set('expired', makeNode({ id: 'expired', time_meta: inactive }))
    store.nodes.set('forgotten', makeNode({ id: 'forgotten', forgotten: true }))
    store.nodes.set('gist', makeNode({ id: 'gist', gist: 'current gist' }))
    store.records.set('current', makeRecord({ id: 'current', text: 'current text' }))
    const llm = new FakeLlm([])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    for (const id of ['missing', 'old', 'gone', 'member', 'expired', 'forgotten']) {
      expect(await pipeline.update(id, 'new')).toMatchObject({ updated: false, error: expect.any(String) })
    }
    for (const text of [' ', 'token=do-not-store', '[REDACTED]', ' current text ', 'current gist']) {
      expect(await pipeline.update('current', text)).toMatchObject({ updated: false, error: expect.any(String) })
    }
    expect(llm.completions).toEqual([])
    expect(store.softInvalidations).toEqual([])
    expect(store.nodeInvalidations).toEqual([])
  })

  it('近义重复和提交失败不使目标失效，失败不泄露异常原文', async () => {
    const store = new FakeStore()
    store.records.set('old', makeRecord({ id: 'old' }))
    store.nodes.set('other', makeNode({ id: 'other', gist: '用户偏好 Postgres' }))
    const llm = new FakeLlm([
      importance(7), '{"index":0,"verdict":"duplicate"}',
      importance(7), '{"index":0,"verdict":"unrelated"}',
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    expect(await pipeline.update('old', '用户喜欢 Postgres')).toMatchObject({ updated: false, id: 'other' })
    store.commitRecord = async () => { throw new Error('private info') }
    const failed = await pipeline.update('old', '用户喜欢 SQLite')
    expect(failed.updated).toBe(false)
    expect(failed.error).not.toContain('private info')
    expect(store.validMemories().map((r) => r.id)).toEqual(['old'])
    expect(store.refreshed).toEqual([])
  })
})

describe('WritePipeline.processTurn', () => {
  it('省去已处理内容和空确认，保留其他补漏；遗忘和更正的旧文不送模型也不重新写入', async () => {
    const handled = '默认数据库为 Postgres'
    const forgotten = '默认数据库为 MySQL'
    const extra = '发布前必须通知运维'
    const store = new FakeStore()
    const llm = new FakeLlm([extraction(8, handled, forgotten, extra)])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const empty = await pipeline.processTurn('s1', 1, [
      { role: 'user', text: `请记住：${handled}。` },
      { role: 'assistant', text: '已保存。' },
    ], undefined, [handled])
    expect(empty.written).toEqual([])
    expect(llm.completions).toEqual([])
    const outcome = await pipeline.processTurn('s1', 2, [
      { role: 'user', text: `${handled}。${forgotten}。${extra}。` },
    ], undefined, [handled, forgotten], [forgotten])
    expect(llm.completions).toHaveLength(1)
    const prompt = llm.completions[0]!.user
    expect(prompt).not.toContain(forgotten)
    expect(prompt.split('USER:')[0]).toContain(handled)
    expect(prompt.split('USER:')[1]).not.toContain(handled)
    expect(prompt.split('USER:')[1]).toContain(extra)
    expect(outcome.written.map((record) => record.text)).toEqual([extra])
  })

  it('自动提取不补调单条 M5；不合格和敏感内容不会被嵌入', async () => {
    const llm = new FakeLlm([JSON.stringify({ memories: [
      '未判分', { text: '无分数' }, { text: '密钥=private', importance: 9 },
      { text: '非重要', importance: 1 }, { text: '正常内容', importance: 8 },
    ] })])
    const batches: (readonly string[])[] = []
    const pipeline = new WritePipeline({
      llm, store: new FakeStore(), config,
      embedding: { ...embedding, async embed(texts) { batches.push(texts); return embedding.embed(texts) } },
    })
    const outcome = await pipeline.processTurn('s1', 3, MESSAGES)
    expect(outcome.written).toHaveLength(1)
    expect(batches).toEqual([['正常内容']])
    expect(llm.completions).toHaveLength(1)
  })

  it('抽取同时判分，单次调用完成无近邻写入，S=imp、tier 正确', async () => {
    const store = new FakeStore()
    const llm = new FakeLlm([extraction(9, '用户把默认数据库从 MySQL 迁移到 Postgres')])
    const pipeline = new WritePipeline({ llm, embedding, store, config, now: () => 1234 })
    const outcome = await pipeline.processTurn('s1', 3, MESSAGES)

    expect(outcome.written.length).toBe(1)
    expect(outcome.dropped).toBe(0)
    const record = outcome.written[0]!
    expect(record.S).toBe(9)
    expect(record.tier).toBe('hot')
    expect(record.imp).toBe(9)
    expect(record.time_meta.valid_at).toBe(1234)
    expect(record.origin).toEqual({ session_id: 's1', turn: 3, seq: 0, source: 'turn' })
    expect(record.valence).toBe(-0.3)
    expect(record.arousal).toBe(0.6)
    expect(llm.completions).toHaveLength(1)
    expect(store.refreshed).toEqual([record.id])
    expect(store.records.get(record.id)!.r_m).toBeCloseTo(0.42)
  })

  it('M5 低分候选被丢弃不入库', async () => {
    const store = new FakeStore()
    const llm = new FakeLlm([extraction(2, '闲聊一句话')])
    const noEmbed = { ...embedding, embed: async () => { throw new Error('low scores must not be embedded') } }
    const pipeline = new WritePipeline({ llm, embedding: noEmbed, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written).toEqual([])
    expect(outcome.dropped).toBe(1)
    expect(store.records.size).toBe(0)
    // 低分在矛盾判定之前丢弃：similar 不应被调用
    expect(store.similarCalls).toBe(0)
  })

  it('contradicts：提交新记录时同时替换旧版本，新记录带 supersedes 链接', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'old-1', text: '用户默认数据库是 MySQL' })
    store.records.set('old-1', existing)
    store.nextNeighbors = [{ id: 'old-1', cos: 0.93, record: existing }]
    const llm = new FakeLlm([
      extraction(7, '用户把默认数据库从 MySQL 换成了 Postgres'),
      '{"index":0,"verdict":"contradicts"}',
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config, now: () => 2000 })
    const outcome = await pipeline.processTurn('s1', 2, MESSAGES)

    expect(outcome.superseded).toEqual([{ id: 'old-1', by: outcome.written[0]!.id }])
    expect(store.softInvalidations).toEqual([{ id: 'old-1', by: outcome.written[0]!.id }])
    expect(outcome.written[0]!.links).toEqual([{ kind: 'supersedes', target: 'old-1' }])
  })

  it('complements：新记录带 complements 链接，旧记录不动', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'old-2', text: '用户在维护数据库迁移工具' })
    store.nextNeighbors = [{ id: 'old-2', cos: 0.85, record: existing }]
    const llm = new FakeLlm([extraction(6, '用户为迁移工具写了回滚脚本'), '{"index":0,"verdict":"complements"}'])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written[0]!.links).toEqual([{ kind: 'complements', target: 'old-2' }])
    expect(store.softInvalidations).toEqual([])
  })

  it('duplicate：NOOP 不写库', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'old-3', text: '用户用 Postgres' })
    store.nextNeighbors = [{ id: 'old-3', cos: 0.99, record: existing }]
    const llm = new FakeLlm([extraction(6, '用户用 Postgres'), '{"index":0,"verdict":"duplicate"}'])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written).toEqual([])
    expect(outcome.dropped).toBe(1)
    expect(store.records.size).toBe(0)
  })

  it('与库中已有文本完全相同的候选走 NOOP（不消耗 M5 调用）', async () => {
    const store = new FakeStore()
    store.records.set('old-4', makeRecord({ id: 'old-4', text: '已存在的记忆文本' }))
    const llm = new FakeLlm([extraction(6, '已存在的记忆文本')])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, [{ role: 'user', text: '随便' }])
    // P3-1：turnMood 透传与记忆写入无关——无候选幸存时也携带本轮情绪观测
    expect(outcome).toEqual({
      turn: 1, written: [], superseded: [], dropped: 0,
      turnMood: { valence: 0, arousal: 0 },
    })
    expect(llm.completions.length).toBe(1)
  })

  it('近邻余弦低于 contradictionMinCos 时不送判定（不发生 LLM 矛盾调用）', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'far-1', text: '无关记忆' })
    store.nextNeighbors = [{ id: 'far-1', cos: 0.5, record: existing }]
    const llm = new FakeLlm([extraction(6, '候选')])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written.length).toBe(1)
    expect(llm.completions.length).toBe(1)
  })

  it('单候选失败不中断整轮：其余候选入库', async () => {
    const store = new FakeStore()
    const commit = store.commitRecord.bind(store)
    store.commitRecord = async (record, target) => {
      if (record.text === '候选甲') throw new Error('敏感错误详情')
      return commit(record, target)
    }
    const llm = new FakeLlm([extraction(7, '候选甲', '候选乙')])
    const logs: string[] = []
    const pipeline = new WritePipeline({ llm, embedding, store, config, log: (m) => logs.push(m) })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written.length).toBe(1)
    expect(outcome.dropped).toBe(1)
    expect(logs.length).toBe(1)
    expect(logs[0]).not.toMatch(/候选甲|敏感错误详情/)
    expect(outcome.written[0]!.text).toBe('候选乙')
  })

  it('signal 传播到 LLM 调用', async () => {
    const store = new FakeStore()
    const controller = new AbortController()
    const llm = new FakeLlm([extraction(5, '候选')])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    await pipeline.processTurn('s1', 1, MESSAGES, controller.signal)
    expect(llm.completions[0]!.signal).toBe(controller.signal)
  })

  it('messageWindow 截断：抽取只看到窗口内消息', async () => {
    const store = new FakeStore()
    const llm = new FakeLlm([extraction(5, '候选')])
    const pipeline = new WritePipeline({ llm, embedding, store, config: { ...config, write: { ...config.write, messageWindow: 2 } } })
    const longHistory = [
      { role: 'user' as const, text: 'msg1' }, { role: 'assistant' as const, text: 'msg2' },
      { role: 'user' as const, text: 'msg3' }, { role: 'assistant' as const, text: 'msg4' },
      { role: 'user' as const, text: 'msg5' },
    ]
    await pipeline.processTurn('s1', 1, longHistory)
    expect(llm.completions[0]!.user).toContain('msg4')
    expect(llm.completions[0]!.user).toContain('msg5')
    expect(llm.completions[0]!.user).not.toContain('msg3')
  })

  it('嵌入向量缺口：缺向量的候选丢弃，其余照常入库', async () => {
    const store = new FakeStore()
    const gappy: EmbeddingProvider = {
      dimensions: 8,
      // 只回填第一个文本的向量（模拟服务端缺口）
      async embed(texts: readonly string[]) {
        return texts.slice(0, 1).map((_, i) => {
          const v = new Array(8).fill(0)
          v[i] = 1
          return v
        })
      },
    }
    const llm = new FakeLlm([extraction(7, '候选甲', '候选乙')])
    const pipeline = new WritePipeline({ llm, embedding: gappy, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written.length).toBe(1)
    expect(outcome.dropped).toBe(1)
    expect(store.records.size).toBe(1)
  })

  it('signal 中止后单候选错误原样上抛（不被吞成 dropped）', async () => {
    const store = new FakeStore()
    const controller = new AbortController()
    const abortingEmbed: EmbeddingProvider = {
      dimensions: 8,
      async embed(texts: readonly string[]) {
        controller.abort() // 嵌入阶段触发中止
        return texts.map(() => new Array<number>(8).fill(0))
      },
    }
    const llm = new FakeLlm([extraction(7, '候选甲', '候选乙')])
    const pipeline = new WritePipeline({ llm, embedding: abortingEmbed, store, config })
    await expect(pipeline.processTurn('s1', 1, MESSAGES, controller.signal)).rejects.toThrow()
    expect(store.records.size).toBe(0)
  })

  it('同轮先写入的候选对后续候选的矛盾判定可见（经 store.similar 查已入库记录）', async () => {
    const store = new FakeStore()
    // 按关键词聚类的嵌入：两条候选含同一关键词 → 向量相同 → cos=1
    const clustered: EmbeddingProvider = {
      dimensions: 8,
      async embed(texts: readonly string[]) {
        return texts.map((text) => {
          const v = new Array<number>(8).fill(0)
          v[text.includes('Postgres') ? 0 : 1] = 1
          return v
        })
      },
    }
    const llm = new FakeLlm([
      extraction(7, '用户使用 Postgres', '用户使用 Postgres 作为主数据库'),
      '{"index":0,"verdict":"duplicate"}', // 乙对甲（同轮先入库）判定为重复
    ])
    const pipeline = new WritePipeline({ llm, embedding: clustered, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written.length).toBe(1)
    expect(llm.completions).toHaveLength(2)
    expect(outcome.dropped).toBe(1)
    expect(store.records.size).toBe(1)
  })
})

describe('WritePipeline.processTurn 矛盾判定完整版（§2.5，P2）', () => {
  it('contradicts + temporal=disjoint：两条都真（不同时期），不软失效、不建链、照常入库', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'old-1', text: '用户 2024 年默认数据库是 MySQL' })
    store.nextNeighbors = [{ id: 'old-1', cos: 0.93, record: existing }]
    const llm = new FakeLlm([
      extraction(7, '用户现在默认数据库是 PostgreSQL'),
      '{"index":0,"verdict":"contradicts","temporal":"disjoint"}',
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config, now: () => 2000 })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)

    expect(store.softInvalidations).toEqual([])
    expect(store.nodeInvalidations).toEqual([])
    expect(outcome.superseded).toEqual([])
    expect(outcome.written.length).toBe(1)
    expect(outcome.written[0]!.links).toEqual([]) // 不建链
  })

  it('contradicts + temporal 缺省：按 overlapping 处理（P0 语义保持），软失效旧记录', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'old-1', text: '用户默认数据库是 MySQL' })
    store.records.set(existing.id, existing)
    store.nextNeighbors = [{ id: 'old-1', cos: 0.93, record: existing }]
    const llm = new FakeLlm([
      extraction(7, '用户把默认数据库换成了 PostgreSQL'),
      '{"index":0,"verdict":"contradicts"}', // 无 temporal 字段
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(store.softInvalidations).toEqual([{ id: 'old-1', by: outcome.written[0]!.id }])
  })

  it('contradicts 指向语义节点 gist：节点软失效、新记录建 supersedes 链', async () => {
    const store = new FakeStore()
    const node = makeNode({ id: 'node-1', gist: '用户偏好用 PostgreSQL 作为生产数据库' })
    store.nodes.set('node-1', node)
    store.nextNodeNeighbors = [{ id: 'node-1', cos: 0.95, node }]
    const llm = new FakeLlm([
      extraction(8, '用户已把生产数据库迁移到 MySQL'),
      '{"index":0,"verdict":"contradicts","temporal":"overlapping"}',
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config, now: () => 3000 })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)

    expect(store.nodeInvalidations).toEqual([{ id: 'node-1', by: outcome.written[0]!.id }])
    expect(store.softInvalidations).toEqual([]) // 记录侧不动
    expect(outcome.superseded).toEqual([{ id: 'node-1', by: outcome.written[0]!.id }])
    expect(outcome.written[0]!.links).toEqual([{ kind: 'supersedes', target: 'node-1' }])
    expect(store.nodes.get('node-1')!.time_meta.invalid_at).toBe(3000)
  })

  it('近邻送判顺序：记录在前、节点在后（index 跨表寻址确定性）', async () => {
    const store = new FakeStore()
    const existing = makeRecord({ id: 'rec-1', text: '用户在维护数据库迁移工具' })
    const node = makeNode({ id: 'node-1', gist: '用户重视数据完整性' })
    store.nextNeighbors = [{ id: 'rec-1', cos: 0.9, record: existing }]
    store.nextNodeNeighbors = [{ id: 'node-1', cos: 0.95, node }]
    const llm = new FakeLlm([
      extraction(6, '用户为迁移工具补了数据校验'),
      '{"index":1,"verdict":"complements"}', // index=1 → 第二项 = 节点
    ])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    const listing = llm.completions[1]!.user
    expect(listing.split('EXISTING memories:')[1]!.startsWith('\n0. 用户在维护数据库迁移工具')).toBe(true)
    expect(listing).toContain('1. 用户重视数据完整性')
    // P3-2：主判定目标建 complements 边；另一近邻 rec-1（cos 0.9 ≥ synonymCos 0.8）顺带建同义 related 边
    expect(outcome.written[0]!.links).toEqual([
      { kind: 'complements', target: 'node-1' },
      { kind: 'related', target: 'rec-1' },
    ])
  })

  it('节点 gist 低于 contradictionMinCos 不送判（安全网阈值对节点同样生效）', async () => {
    const store = new FakeStore()
    const node = makeNode({ id: 'node-1', gist: '无关节点' })
    store.nextNodeNeighbors = [{ id: 'node-1', cos: 0.5, node }]
    store.nextNeighbors = []
    const llm = new FakeLlm([extraction(6, '候选')])
    const pipeline = new WritePipeline({ llm, embedding, store, config })
    const outcome = await pipeline.processTurn('s1', 1, MESSAGES)
    expect(outcome.written.length).toBe(1)
    expect(llm.completions.length).toBe(1)
  })
})
