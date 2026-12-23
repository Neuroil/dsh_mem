/**
 * 写入路径（设计 §5.1 + §2.5 完整版）：turn/end 批量抽取候选，或 memory_add
 * 直接提供一条陈述。两者共用嵌入 → M5 判分 → ANN 近邻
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
import type {
  EmbeddingProvider, ImportanceVerdict, InternalLlm, MemoryOrigin, MemoryRecord, MemoryTier, SemanticNode,
} from './types.js'

/** 存储层最小依赖（由 MemoryStore 结构满足；窄接口保持可测）。 */
export interface MemoryStoreLike {
  validMemories(): readonly MemoryRecord[]
  /** 同步签名：底层 VectorIndex 是同步精确 kNN（与 MemoryStore.similar 一致）。 */
  similar(vector: readonly number[], k: number): readonly { id: string; cos: number; record: MemoryRecord }[]
  /** 有效语义节点近邻（支柱五完整版：gist 也可被新记忆推翻）。 */
  similarNodes(vector: readonly number[], k: number): readonly { id: string; cos: number; node: SemanticNode }[]
  putRecord(record: MemoryRecord): Promise<void>
  softInvalidate(id: string, supersededBy: string, at: number): Promise<void>
  /** 语义节点软失效（幂等，§2.5 完整版）。 */
  softInvalidateNode(id: string, supersededBy: string, at: number): Promise<void>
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

  constructor(deps: WritePipelineDeps) {
    this.deps = deps
  }

  /** 模型已选定要保存的事实：不再抽取或按自动抽取阈值丢弃，M5 仍决定初始分层。 */
  async add(text: string, origin?: MemoryOrigin, signal?: AbortSignal): Promise<{ added: boolean; id: string }> {
    const existing = this.deps.store.validMemories().find((record) => record.text === text)
    if (existing) return { added: false, id: existing.id }

    const [vector] = await this.deps.embedding.embed([text], signal)
    if (!vector) throw new Error('memory_add: embedding provider returned no vector')
    const verdict = await judgeImportance(this.deps.llm, text, signal)
    const result = await this.writeCandidate(text, vector, verdict, origin, signal)
    return 'duplicateId' in result
      ? { added: false, id: result.duplicateId }
      : { added: true, id: result.record.id }
  }

  async processTurn(
    sessionId: string,
    turn: number,
    messages: readonly TurnMessage[],
    signal?: AbortSignal,
  ): Promise<WriteOutcome> {
    const { config } = this.deps
    const written: MemoryRecord[] = []
    const superseded: { id: string; by: string }[] = []
    let dropped = 0

    const window = messages.slice(-config.write.messageWindow)
    const extraction = await extractCandidates(this.deps.llm, window, config.write, signal)

    // 与库中已有记忆文本完全相同的候选走 NOOP（§2.5 重复→合并）；候选内去重
    const existingTexts = new Set(this.deps.store.validMemories().map((record) => record.text))
    const seen = new Set<string>()
    const fresh = extraction.candidates.filter((text) => {
      if (existingTexts.has(text) || seen.has(text)) return false
      seen.add(text)
      return true
    })
    if (fresh.length === 0) {
      return { turn, written, superseded, dropped, ...(extraction.turnMood !== undefined ? { turnMood: extraction.turnMood } : {}) }
    }

    // 嵌入一次批量完成（§5.4 写入成本行）
    const vectors = await this.deps.embedding.embed(fresh, signal)

    for (const [i, text] of fresh.entries()) {
      const vector = vectors[i]
      if (!vector) {
        dropped++
        continue
      }
      try {
        const verdict = await judgeImportance(this.deps.llm, text, signal)
        if (verdict.importance < config.write.minImportance) {
          dropped++
          continue
        }

        const origin = { session_id: sessionId, turn, seq: i }
        const result = await this.writeCandidate(text, vector, verdict, origin, signal)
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
        this.deps.log?.(`write-path: 候选写入失败（${text.slice(0, 40)}…）：${String(err)}`)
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
  ): Promise<{ record: MemoryRecord; supersededId?: string } | { duplicateId: string }> {
    const { config, store, llm, now = Date.now } = this.deps
    // 记录（含已压缩归档者）在前、语义节点在后，确定性有序。
    const neighborRecords = store.similar(vector, config.write.contradictionTopK)
      .filter((n) => n.cos >= config.write.contradictionMinCos)
    const neighborNodes = store.similarNodes(vector, config.write.contradictionTopK)
      .filter((n) => n.cos >= config.write.contradictionMinCos)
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

    // 不同时期的陈述都可为真：只有时间重叠的矛盾才软失效旧记忆。
    let supersededId: string | undefined
    if (judgment?.verdict === 'contradicts' && judgment.temporal !== 'disjoint') {
      supersededId = judgment.againstId
      if (neighborNodes.some((n) => n.id === supersededId)) {
        await store.softInvalidateNode(supersededId, id, createdAt)
      } else {
        await store.softInvalidate(supersededId, id, createdAt)
      }
      record.links.push({ kind: 'supersedes', target: supersededId })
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
    await store.putRecord(record)
    await store.refreshNeighborhood(id, config.retrieval.cslsK)
    return { record, supersededId }
  }
}
