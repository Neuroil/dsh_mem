/**
 * 写入路径（设计 §5.1 + §2.5 完整版）：turn/end 批量抽取并判分，或
 * memory_add / memory_update 提供陈述、单独判分。共用嵌入 → ANN 近邻
 * （有效记录含已压缩者 + 有效语义节点）→ 矛盾判定（时间重叠才软失效；
 * 目标可以是语义节点）→ S 初始化为 imp → 落库并刷新 r_m / red 邻域统计。
 */
import type { Config } from './config.js'
import { addRelatedCapped } from './graph.js'
import {
  epiLexical,
  extractCandidates,
  judgeContradiction,
  judgeImportance,
  type TurnMessage,
} from './judges.js'
import { redactSecrets } from './tokens.js'
import type {
  EmbeddingProvider, ImportanceVerdict, InternalLlm, MemoryOrigin, MemoryRecord, MemoryTier, SemanticNode,
} from './types.js'

type Replacement = { id: string; layer: 'episodic' | 'semantic' }

/** 存储层最小依赖（由 MemoryStore 结构满足；窄接口保持可测）。 */
export interface MemoryStoreLike {
  get(id: string): MemoryRecord | undefined
  getNode(id: string): SemanticNode | undefined
  validMemories(): readonly MemoryRecord[]
  validNodes(): readonly SemanticNode[]
  /** 同步签名：底层 VectorIndex 是同步精确 kNN（与 MemoryStore.similar 一致）。 */
  similar(vector: readonly number[], k: number): readonly { id: string; cos: number; record: MemoryRecord }[]
  /** 有效语义节点近邻（支柱五完整版：gist 也可被新记忆推翻）。 */
  similarNodes(vector: readonly number[], k: number): readonly { id: string; cos: number; node: SemanticNode }[]
  commitRecord(record: MemoryRecord, supersedes?: Replacement): Promise<void>
  refreshNeighborhood(id: string, k: number): Promise<{ r_m: number; red: number }>
}

export interface WriteOutcome {
  readonly turn: number
  readonly written: readonly MemoryRecord[]
  readonly superseded: readonly { id: string; by: string }[]
  /** 低分 + 重复(NOOP) + 单条失败的总数。 */
  readonly dropped: number
  /**
   * 本轮对话的整体情绪估计（P3-1：抽取调用顺带产出，缺失/非法时无此字段）。
   * 情绪白名单工作区由 runtime 并入 mood 状态；判分与抽取提示词对当前
   * mood 无感知（写入侧无偏）。
   */
  readonly turnMood?: { readonly valence: number; readonly arousal: number }
}

/** §2.1 分层：S ≥ hot → hot；S < cold → cold；否则 warm。 */
export function tierOf(S: number, tier: Config['tier']): MemoryTier {
  if (S >= tier.hotThreshold) return 'hot'
  if (S < tier.coldThreshold) return 'cold'
  return 'warm'
}

export interface WritePipelineDeps {
  readonly llm: InternalLlm
  readonly embedding: EmbeddingProvider
  readonly store: MemoryStoreLike
  readonly config: Config
  readonly now?: () => number
  readonly log?: (msg: string) => void
}

export class WritePipeline {
  private readonly deps: WritePipelineDeps
  private tail: Promise<void> = Promise.resolve()

  constructor(deps: WritePipelineDeps) {
    this.deps = deps
  }

  /** 判重、判定和提交是一次读改写；失败只影响当前调用，不能阻塞后续写入。 */
  private serialize<T>(write: () => Promise<T>): Promise<T> {
    const result = this.tail.then(write)
    this.tail = result.then(() => undefined, () => undefined)
    return result
  }

  /** 模型已选定要保存的事实：不再抽取或按自动抽取阈值丢弃，M5 仍决定初始分层。 */
  add(text: string, origin?: MemoryOrigin, signal?: AbortSignal): Promise<{ added: boolean; id: string }> {
    return this.serialize(async () => {
      const result = await this.saveExplicit(text.trim(), origin, signal)
      return 'duplicateId' in result
        ? { added: false, id: result.duplicateId }
        : { added: true, id: result.record.id }
    })
  }

  /** 显式修订总是新建一条，保留旧版本的历史视图；不得连带替换其他近邻。 */
  update(
    id: string,
    text: string,
    origin?: MemoryOrigin,
    signal?: AbortSignal,
  ): Promise<{ updated: boolean; id?: string; error?: string }> {
    return this.serialize(async () => {
      signal?.throwIfAborted()
      const { store } = this.deps
      const record = store.get(id)
      const node = record ? undefined : store.getNode(id)
      if (record
        ? record.time_meta.invalid_at !== undefined || record.flags?.forgotten || record.flags?.compressed_into !== undefined
        : !node || node.time_meta.invalid_at !== undefined || node.forgotten) {
        return { updated: false, error: 'Memory not found or no longer current' }
      }
      const target: Replacement = { id, layer: record ? 'episodic' : 'semantic' }
      try {
        const result = await this.saveExplicit(text.trim(), origin, signal, target)
        if ('duplicateId' in result) {
          return { updated: false, id: result.duplicateId, error: 'Memory already exists' }
        }
        return { updated: true, id: result.record.id }
      } catch (err) {
        if (signal?.aborted) throw err
        return { updated: false, error: 'Could not update memory' }
      }
    })
  }

  private async saveExplicit(text: string, origin?: MemoryOrigin, signal?: AbortSignal, target?: Replacement) {
    signal?.throwIfAborted()
    if (!text || redactSecrets(text) !== text || text.includes('[REDACTED]')) {
      throw new Error('A non-empty memory without sensitive content is required')
    }
    const { store, embedding, llm } = this.deps
    const existing = store.validMemories().find((record) => record.text === text)
      ?? store.validNodes().find((node) => node.gist === text)
    if (existing) return { duplicateId: existing.id }

    const [vector] = await embedding.embed([text], signal)
    if (!vector) throw new Error('Embedding provider returned no vector')
    const verdict = await judgeImportance(llm, text, signal)
    const source = target ? 'update' : 'add'
    return this.writeCandidate(text, vector, verdict, origin && { ...origin, source }, signal, target)
  }

  processTurn(
    sessionId: string,
    turn: number,
    messages: readonly TurnMessage[],
    signal?: AbortSignal,
    alreadyHandled: readonly string[] = [],
    omitted: readonly string[] = [],
  ): Promise<WriteOutcome> {
    return this.serialize(() => this.writeTurn(sessionId, turn, messages, signal, alreadyHandled, omitted))
  }

  private async writeTurn(
    sessionId: string,
    turn: number,
    messages: readonly TurnMessage[],
    signal: AbortSignal | undefined,
    alreadyHandled: readonly string[],
    omitted: readonly string[],
  ): Promise<WriteOutcome> {
    const { config } = this.deps
    const written: MemoryRecord[] = []
    const superseded: { id: string; by: string }[] = []
    let dropped = 0

    signal?.throwIfAborted()
    const extraction = await extractCandidates(this.deps.llm, messages, config.write, signal, alreadyHandled, omitted)
    const existing = new Set<string>()
    if (extraction.candidates.length) {
      for (const record of this.deps.store.validMemories()) existing.add(record.text)
      for (const node of this.deps.store.validNodes()) existing.add(node.gist)
    }
    const fresh = extraction.candidates.filter(({ text, importance }) => {
      if (existing.has(text)) return false
      if (importance >= config.write.minImportance) return true
      dropped++
      return false
    })
    if (fresh.length === 0) {
      return { turn, written, superseded, dropped, ...(extraction.turnMood !== undefined ? { turnMood: extraction.turnMood } : {}) }
    }

    // 嵌入一次批量完成（§5.4 写入成本行）
    const vectors = await this.deps.embedding.embed(fresh.map(({ text }) => text), signal)

    for (const [i, candidate] of fresh.entries()) {
      signal?.throwIfAborted()
      const vector = vectors[i]
      if (!vector) {
        dropped++
        continue
      }
      try {
        const origin: MemoryOrigin = { session_id: sessionId, turn, seq: i, source: 'turn' }
        const result = await this.writeCandidate(candidate.text, vector, candidate, origin, signal)
        if ('duplicateId' in result) {
          dropped++
          continue
        }
        written.push(result.record)
        if (result.supersededId !== undefined) {
          superseded.push({ id: result.supersededId, by: result.record.id })
        }
      } catch (err) {
        // 单条失败不中断整轮（§5.1）；signal 中止则原样上抛
        if (signal?.aborted) throw err
        dropped++
        this.deps.log?.(`write-path: 候选 #${i} 写入失败`)
      }
    }

    return { turn, written, superseded, dropped, ...(extraction.turnMood !== undefined ? { turnMood: extraction.turnMood } : {}) }
  }

  private async writeCandidate(
    text: string,
    vector: readonly number[],
    verdict: ImportanceVerdict,
    origin: MemoryOrigin | undefined,
    signal?: AbortSignal,
    target?: Replacement,
  ): Promise<{ record: MemoryRecord; supersededId?: string } | { duplicateId: string }> {
    const { config, store, llm, now = Date.now } = this.deps
    // 记录（含已压缩归档者）在前、语义节点在后，确定性有序。
    // 修订时，旧版本不参与判重，也不占用其他近邻的名额。
    const k = config.write.contradictionTopK
    const neighborRecords = store.similar(vector, target?.layer === 'episodic' ? k + 1 : k)
      .filter((n) => n.id !== target?.id && n.cos >= config.write.contradictionMinCos).slice(0, k)
    const neighborNodes = store.similarNodes(vector, target?.layer === 'semantic' ? k + 1 : k)
      .filter((n) => n.id !== target?.id && n.cos >= config.write.contradictionMinCos).slice(0, k)
    const neighbors = [
      ...neighborRecords.map((n) => ({ id: n.id, text: n.record.text })),
      ...neighborNodes.map((n) => ({ id: n.id, text: n.node.gist })),
    ]
    const judgment = await judgeContradiction(llm, text, neighbors, signal)
    signal?.throwIfAborted()
    if (judgment?.verdict === 'duplicate') return { duplicateId: judgment.againstId }

    const id = crypto.randomUUID()
    const createdAt = now()
    const record: MemoryRecord = {
      id,
      text,
      embedding: vector,
      imp: verdict.importance,
      valence: verdict.valence,
      arousal: verdict.arousal,
      epi: epiLexical(text),
      red: 0,
      r_m: 0,
      tier: tierOf(verdict.importance, config.tier),
      con_route: { kind: 'pending' },
      links: [],
      S: verdict.importance,
      counters: { used_count: 0, suppressed_count: 0 },
      time_meta: { created_at: createdAt, valid_at: createdAt },
      flags: {},
      ...(origin !== undefined ? { origin } : {}),
    }

    // 显式目标优先；自动判定仅在有效时间重叠时替换。
    let supersedes = target
    if (!supersedes && judgment?.verdict === 'contradicts' && judgment.temporal !== 'disjoint') {
      supersedes = {
        id: judgment.againstId,
        layer: neighborNodes.some((n) => n.id === judgment.againstId) ? 'semantic' : 'episodic',
      }
    }
    if (supersedes) {
      record.links.push({ kind: 'supersedes', target: supersedes.id })
    } else if (judgment?.verdict === 'complements') {
      record.links.push({ kind: 'complements', target: judgment.againstId })
    }

    // 判定标注的主题相关近邻 + 高余弦同义边，排除主判定目标。
    const relatedTargets = [
      ...(judgment?.relatedIds ?? []),
      ...[...neighborRecords, ...neighborNodes]
        .filter((n) => n.cos >= config.graph.synonymCos && n.id !== judgment?.againstId)
        .map((n) => n.id),
    ]
    record.links = addRelatedCapped(record.links, relatedTargets, config.graph.maxDegree)
    await store.commitRecord(record, supersedes)
    try {
      await store.refreshNeighborhood(id, config.retrieval.cslsK)
    } catch {
      // 记忆已提交，派生统计刷新失败不能误报为写入失败。
      this.deps.log?.('write-path: 写入后邻域刷新失败')
    }
    return { record, supersededId: supersedes?.id }
  }
}
