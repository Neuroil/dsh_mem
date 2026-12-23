/**
 * 离线巩固周期（"睡眠"，设计 §2.3 / §5.3）：
 *
 *   1. 聚类：pairwise 余弦 ≥ clusterCos 的有效未压缩记忆构成连通分量，
 *      簇大小 ≥ clusterMinSize 且簇内平均 pairwise 余弦 ≥ clusterCos（§3.3 压缩触发）
 *   2. gist 抽取：LLM 对簇摘要抽象
 *   3. QA 闸门：从簇生成 QA 对、仅以 gist 作答，平均 token 级 F1 ≥ qaF1Threshold
 *      才通过；不通过 → 保留原簇并标记"不可压缩"
 *   4. M4 路由（§3.4）：con = gist 对语义网络峰值余弦的 z 分数，
 *      挂入已有节点（+LLM 兼容性复核）或建新节点（imp 门控）；其余留情景层
 *   5. M6 评估（§3.6）：gist 的完整 epi（z 词法特征 − z(G 探针相关度)），
 *      低于 epiThreshold 才迁移；epi 下降量 = "细节遗忘量"的量化
 *   6. 迁移：建/挂 SemanticNode，成员 flags.compressed_into 指向节点并退出检索
 *   7. 刷新 r_m / red / con 统计（检索宇宙 = 有效未压缩记录 + 有效语义节点）
 *
 * 触发由 runtime 的 turn/end 信号门控（§5.3，minNewMemories 计数）；本模块
 * 只做批处理本身。全部依赖注入（InternalLlm / EmbeddingProvider / 窄存储接口），
 * 不依赖宿主框架，可离线单测。
 */
import type { Config } from './config.js'
import { addRelatedCapped } from './graph.js'
import {
  answerFromGist,
  extractGist,
  generateQaPairs,
  judgeNodeCompatibility,
  lexicalDensities,
} from './judges.js'
import { cosine, mean, qaF1, sigmoid, zScore } from './metrics.js'
import { applyDecay, applyNodeDecay } from './scoring.js'
import { estimateTokens, redactSecrets } from './tokens.js'
import type {
  EmbeddingProvider,
  InternalLlm,
  MemoryRecord,
  SemanticNode,
  SleepClusterOutcome,
  SleepOutcome,
} from './types.js'

/** 存储层最小依赖（由 MemoryStore 结构满足；窄接口保持可测）。 */
export interface SleepStoreLike {
  validMemories(): readonly MemoryRecord[]
  validNodes(): readonly SemanticNode[]
  updateRecord(id: string, fn: (r: MemoryRecord) => MemoryRecord): Promise<MemoryRecord>
  putNode(node: SemanticNode): Promise<void>
  refreshNeighborhood(id: string, k: number): Promise<{ r_m: number; red: number }>
  /** 刷新语义节点 r_m（第 7 步），返回新值。 */
  refreshNodeNeighborhood(id: string, k: number): Promise<number>
}

/**
 * §3.6 G(m) 的预置多样化探针集（|P| = 20，设计固定 20 条）。与 epiLexical 的
 * 词表同属度量工具的固定常量，非可调超参：语义记忆对多样问题都有中等相关
 * （gist 通用），情景记忆只对少数特定查询尖峰相关。
 */
export const M6_PROBES: readonly string[] = [
  'What does the user prefer in general?',
  'What is the user\u2019s job or team?',
  'What tools or software does the user use?',
  'What decisions have been made?',
  'What problems keep recurring?',
  'What is the user working on these days?',
  'What does the user like to do in free time?',
  'What should I know about the user\u2019s health?',
  'Who does the user work or live with?',
  'What are the user\u2019s long-term goals?',
  'What did we discuss about databases?',
  'What did we discuss about deployment or infrastructure?',
  'What coding habits does the user have?',
  'What meetings or plans were scheduled?',
  'What did the user buy or plan to buy?',
  'Where does the user live or travel?',
  'What opinions does the user hold?',
  'What is currently broken or being fixed?',
  'What did we discuss about the team or company?',
  'What general lessons came out of past incidents?',
]

// ---- 聚类（§2.3 第 1 步） ----

/** 一个压缩候选簇：成员（按 id 序）与簇内平均 pairwise 余弦。 */
export interface Cluster {
  readonly members: readonly MemoryRecord[]
  readonly meanPairwiseCos: number
}

/** id 字典序，平局时的确定性决胜。 */
function compareId(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0
}

/**
 * 连通分量聚类：pairwise 余弦 ≥ clusterCos 的记忆连边；分量需同时满足
 * 簇大小 ≥ clusterMinSize、簇内平均 pairwise 余弦 ≥ clusterCos（链式传导被
 * 平均值闸门拦截），且至少一名成员未标"不可压缩"（全簇已标 = 上一轮闸门
 * 拒收，需新成员加入才值得重试，§2.3 第 3 步）。
 */
export function buildClusters(pool: readonly MemoryRecord[], config: Config['sleep']): readonly Cluster[] {
  const records = new Map(pool.map((r) => [r.id, r]))
  return scanClusters(records, new Set([...records.keys()].sort()), config, records.size)
}

/**
 * 从待处理记录沿相似边扩展，旧记录也能成为邻居；每轮至多展开 batchSize 个顶点，
 * 每顶点线性扫池一次。仅消费探完的分量：余量不足留到下轮，单簇大于整批则跳过，
 * 绝不拿截断的成员列表做摘要、标记或归档。
 */
function scanClusters(
  pool: ReadonlyMap<string, MemoryRecord>,
  pending: Set<string>,
  config: Config['sleep'],
  batchSize: number,
  priority?: string,
): Cluster[] {
  const visited = new Set<string>()
  const clusters: Cluster[] = []
  while (pending.size > 0 && visited.size < batchSize) {
    const id = priority ?? pending.values().next().value!
    priority = undefined
    const members = [pool.get(id)!]
    visited.add(id)
    let overflow = false
    for (let i = 0; i < members.length && !overflow; i++) {
      const vector = members[i]!.embedding
      for (const other of pool.values()) {
        if (visited.has(other.id) || cosine(vector, other.embedding) < config.clusterCos) continue
        if (visited.size === batchSize) {
          overflow = true
          break
        }
        members.push(other)
        visited.add(other.id)
      }
    }
    if (overflow && members.length < batchSize) break
    for (const member of members) pending.delete(member.id)
    if (overflow || members.length < config.clusterMinSize || members.every((m) => m.flags.incompressible)) continue
    members.sort((a, b) => compareId(a.id, b.id))
    // 平均 pairwise 余弦取分量内全部 C(n,2) 对（含低于边阈值的对，链式传导由此拦截）
    let sum = 0
    let pairs = 0
    for (let i = 0; i < members.length; i++) {
      for (let j = i + 1; j < members.length; j++) {
        sum += cosine(members[i]!.embedding, members[j]!.embedding)
        pairs++
      }
    }
    const meanPairwiseCos = sum / pairs
    if (meanPairwiseCos < config.clusterCos) continue
    clusters.push({ members, meanPairwiseCos })
  }
  return clusters
}

// ---- M4 con（§3.4） ----

/** 对语义网络的峰值余弦；平局取 id 字典序最小者（确定性）。 */
function maxNodeCos(vector: readonly number[], nodes: readonly SemanticNode[]): { cos: number; node: SemanticNode } {
  let best = nodes[0]!
  let bestCos = cosine(vector, best.embedding)
  for (let i = 1; i < nodes.length; i++) {
    const node = nodes[i]!
    const cos = cosine(vector, node.embedding)
    if (cos > bestCos || (cos === bestCos && compareId(node.id, best.id) < 0)) {
      bestCos = cos
      best = node
    }
  }
  return { cos: bestCos, node: best }
}

export interface ConResult {
  /** z 分数；语义网络为空时由调用方走引导路径，不会调到这里。 */
  readonly con: number
  /** 峰值余弦对应的节点（挂入候选）。 */
  readonly attachTo: SemanticNode
}

/**
 * con = z( gist 对语义网络的峰值余弦 )，基线 = 最近 conWindow 条有效未压缩
 * 情景记忆各自对网络的峰值余弦分布（§3.4"相对近期记忆总体的滚动分布"）。
 * σ 加下限防 0 除；基线为空时 con = 0（中性 → 留情景层）。
 */
export function conAgainstBaseline(
  gistVector: readonly number[],
  nodes: readonly SemanticNode[],
  baselinePool: readonly MemoryRecord[],
  conWindow: number,
): ConResult {
  const gistMax = maxNodeCos(gistVector, nodes)
  const window = [...baselinePool]
    .sort((a, b) => b.time_meta.created_at - a.time_meta.created_at || compareId(a.id, b.id))
    .slice(0, conWindow)
  const values = window.map((record) => maxNodeCos(record.embedding, nodes).cos)
  return { con: zScore(gistMax.cos, values), attachTo: gistMax.node }
}

// ---- M6 完整 epi（§3.6） ----

/** 平均探针相关度 G（§3.6，仅簇代表/基线分布上算）。 */
function probeAffinity(vector: readonly number[], probeVectors: readonly (readonly number[])[]): number {
  return mean(probeVectors.map((probe) => cosine(vector, probe)))
}

/**
 * gist 的完整 M6 epi = σ( z(实体密度) + z(时间表达密度) − z(G) )，a=b=c=1
 * （设计固定系数）。三个特征都相对"当前有效未压缩情景记忆"的分布做 z 标准化
 * ——G 也 z 化：裸余弦绝对值跨模型不稳定（§3.4 同理），z 化后 epiThreshold
 * 才有尺度不变的含义。z 标准化的合成依据 §3.6"特征先 z 标准化再合成"。
 */
export function gistEpiScore(
  gist: string,
  gistVector: readonly number[],
  pool: readonly MemoryRecord[],
  probeVectors: readonly (readonly number[])[],
): number {
  const poolTime: number[] = []
  const poolEntity: number[] = []
  const poolG: number[] = []
  for (const record of pool) {
    const densities = lexicalDensities(record.text)
    poolTime.push(densities.time)
    poolEntity.push(densities.entity)
    poolG.push(probeAffinity(record.embedding, probeVectors))
  }
  const gistDensities = lexicalDensities(gist)
  const logit =
    zScore(gistDensities.entity, poolEntity) +
    zScore(gistDensities.time, poolTime) -
    zScore(probeAffinity(gistVector, probeVectors), poolG)
  return sigmoid(logit)
}

// ---- 周期编排 ----

export interface SleepDeps {
  readonly llm: InternalLlm
  readonly embedding: EmbeddingProvider
  readonly store: SleepStoreLike
  readonly config: Config
  readonly now?: () => number
  /** 节点 id 生成器（默认 crypto.randomUUID；测试注入确定性序号）。 */
  readonly newId?: () => string
  readonly log?: (msg: string) => void
}

class BudgetExhausted extends Error {}

/** 在 completeJson 的重试循环内逐次结算，包括无效 JSON 和调用失败时已发出的输入。 */
class SleepBudget implements InternalLlm {
  constructor(private readonly llm: InternalLlm, public remaining: number) {}

  async complete(system: string, user: string, signal?: AbortSignal): Promise<string> {
    const input = estimateTokens(system) + estimateTokens(user)
    if (input >= this.remaining) throw new BudgetExhausted()
    this.remaining -= input
    const reply = await this.llm.complete(system, user, signal, this.remaining)
    this.remaining -= estimateTokens(reply)
    if (this.remaining < 0) throw new BudgetExhausted()
    return reply
  }
}

/** FIFO 的队尾永远在尚未轮到的旧项之后；不依赖数组偏移，删除和连续追加都不跳项。 */
function rotate(queue: Set<string>, count: number): string[] {
  const batch: string[] = []
  for (const id of queue) {
    if (batch.length >= count) break
    batch.push(id)
  }
  for (const id of batch) {
    queue.delete(id)
    queue.add(id)
  }
  return batch
}

export class SleepCycle {
  private readonly deps: SleepDeps
  private readonly pending = new Set<string>()
  private readonly records = new Set<string>()
  private readonly nodes = new Set<string>()
  private preferFresh = true
  private probes?: readonly (readonly number[])[]

  constructor(deps: SleepDeps) {
    this.deps = deps
  }

  /** 同一工作区复用实例。队列仅保留 id；重启从当前有效池按批重建。 */
  async run(signal?: AbortSignal): Promise<SleepOutcome> {
    signal?.throwIfAborted()
    const { config, store } = this.deps
    const batchSize = config.sleep.batchSize ?? 128
    const budget = new SleepBudget(this.deps.llm, config.sleep.maxTokens ?? 8192)
    const pool = new Map<string, MemoryRecord>()
    for (const r of store.validMemories()) {
      if (r.flags?.compressed_into === undefined) pool.set(r.id, r)
    }
    for (const id of this.records) {
      if (!pool.has(id)) {
        this.records.delete(id)
        this.pending.delete(id)
      }
    }

    // 新写入无需等整个历史池处理完；有积压时隔轮让 FIFO 队首先行，避免饥饿。
    const backlog = this.pending.size > 0
    let fresh: string | undefined
    for (const id of pool.keys()) {
      if (this.records.has(id)) continue
      this.records.add(id)
      this.pending.add(id)
      fresh ??= id
    }
    const priority = backlog && this.preferFresh ? fresh : undefined
    this.preferFresh = priority === undefined
    const clusters = scanClusters(pool, this.pending, config.sleep, batchSize, priority)
    if (!backlog) clusters.sort((a, b) => compareId(a.members[0]!.id, b.members[0]!.id))
    const outcomes: SleepClusterOutcome[] = []
    if (clusters.length > 0) {
      // M4 / M6 共享本轮最近一批的基线，避免每簇重复扫描整个历史池。
      const baseline = [...pool.values()]
      if (baseline.length > batchSize) {
        baseline.sort((a, b) => b.time_meta.created_at - a.time_meta.created_at || compareId(a.id, b.id))
        baseline.length = batchSize
      }
      // 先入队再处理：中止不遗失后续簇；有消耗但中途失败的簇排到未获预算者之后。
      for (const cluster of clusters) this.pending.add(cluster.members[0]!.id)
      for (const cluster of clusters) {
        if (budget.remaining <= 0) break
        const id = cluster.members[0]!.id
        const before = budget.remaining
        try {
          const result = await this.processCluster(cluster, baseline, budget, signal)
          outcomes.push(result)
          this.pending.delete(id)
          if (result.nodeId !== undefined) {
            for (const member of result.members) this.records.delete(member)
          }
        } catch (err) {
          if (signal?.aborted) throw err
          if (before !== budget.remaining) {
            this.pending.delete(id)
            this.pending.add(id)
          }
          if (!(err instanceof BudgetExhausted)) {
            this.deps.log?.(`sleep-cycle: 簇处理失败（${redactSecrets(id)} 等 ${cluster.members.length} 条）`)
          }
        }
      }
    }

    // 统计刷新和衰减共用同一批。两层各保留半批，空余名额可给另一层。
    const nodes = new Map<string, SemanticNode>()
    for (const node of store.validNodes()) nodes.set(node.id, node)
    for (const id of this.nodes) if (!nodes.has(id)) this.nodes.delete(id)
    for (const id of nodes.keys()) this.nodes.add(id)
    const now = this.deps.now ?? Date.now
    const remaining = rotate(this.records, Math.max(Math.ceil(batchSize / 2), batchSize - nodes.size))
    const refreshedNodes = rotate(this.nodes, batchSize - remaining.length)
    for (const id of remaining) {
      signal?.throwIfAborted()
      await store.updateRecord(id, (r) => applyDecay(r, now(), config))
      await store.refreshNeighborhood(id, config.retrieval.cslsK)
    }
    for (const id of refreshedNodes) {
      signal?.throwIfAborted()
      await store.putNode(applyNodeDecay(nodes.get(id)!, now(), config))
      await store.refreshNodeNeighborhood(id, config.retrieval.cslsK)
    }

    return {
      clusters: outcomes,
      refreshedRecords: remaining.length,
      refreshedNodes,
      decayedRecords: remaining.length,
      decayedNodes: refreshedNodes.length,
    }
  }

  /**
   * 单簇七步（M6 闸门前置于 M4：两闸独立，纯计算的 M6 先行可省一次
   * LLM 兼容性复核调用，语义等价——两闸都过才迁移）。
   */
  private async processCluster(
    cluster: Cluster,
    pool: readonly MemoryRecord[],
    llm: InternalLlm,
    signal?: AbortSignal,
  ): Promise<SleepClusterOutcome> {
    const { config } = this.deps
    const cfg = config.sleep
    const now = this.deps.now ?? Date.now
    const members = cluster.members
    const memberIds = members.map((m) => m.id)
    const memberMeanEpi = mean(members.map((m) => m.epi))
    const memberMeanImp = mean(members.map((m) => m.imp))

    // 第 2 步：gist 抽取
    const texts = members.map((m) => redactSecrets(m.text))
    const gist = redactSecrets(await extractGist(llm, texts, signal))
    this.probes ??= await this.deps.embedding.embed(M6_PROBES, signal)
    const gistVectors = await this.deps.embedding.embed([gist], signal)
    const gistVector = gistVectors[0]
    if (gistVector === undefined) {
      throw new Error(`gist 嵌入缺口（簇 ${members[0]!.id}）`)
    }

    // M6 epi（纯计算，先算好供所有分支报告）：gist 的语义化进度，§3.6
    const gistEpi = gistEpiScore(gist, gistVector, pool, this.probes)

    // 第 3 步：QA 闸门 —— 从簇生成 QA 对，仅以 gist 作答，平均 F1 达标才放行
    const pairs = await generateQaPairs(llm, texts, cfg.qaPairCount, signal)
    const f1s: number[] = []
    for (const pair of pairs) {
      const answer = await answerFromGist(llm, gist, pair.question, signal)
      f1s.push(qaF1(pair.answer, answer))
    }
    const qaMean = f1s.length === 0 ? 0 : mean(f1s)
    if (pairs.length === 0 || qaMean < cfg.qaF1Threshold) {
      await this.markIncompressible(memberIds)
      return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'qa_failed' }
    }

    // 第 5 步（M6）：gist epi 够低才迁移；否则视为不可压缩（摘要未去情景化）
    if (gistEpi >= cfg.epiThreshold) {
      await this.markIncompressible(memberIds)
      return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'epi_failed' }
    }

    // 第 4 步（M4 路由）+ 第 6 步（迁移）
    const nodes = this.deps.store.validNodes()
    if (nodes.length === 0) {
      // 空网络引导：无条件建首节点，否则语义层永不为空（P1 政策，设计未定义空网情形）
      const nodeId = await this.createNode(gist, gistVector, gistEpi, memberIds, memberMeanImp, now())
      await this.compressMembers(memberIds, nodeId, 'new_node', now())
      return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'new_node', nodeId }
    }
    const { con, attachTo } = conAgainstBaseline(gistVector, nodes, pool, cfg.conWindow)
    if (con > cfg.conAttachSigma) {
      // 挂入需 LLM 兼容性复核（§3.4 表第 1 行）；不兼容 → 留情景层等下轮
      const compatible = await judgeNodeCompatibility(llm, gist, attachTo.gist, signal)
      if (compatible) {
        await this.deps.store.putNode({
          ...attachTo,
          member_refs: [...attachTo.member_refs, ...memberIds],
          S: attachTo.S + cfg.attachGain, // §2.1 α 沿用的强化增益；使用/抑制/衰减动态见 scoring.ts
        })
        await this.compressMembers(memberIds, attachTo.id, 'attached', now())
        return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'attached', nodeId: attachTo.id }
      }
      return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'stayed' }
    }
    if (con < cfg.conNewNodeSigma && memberMeanImp >= cfg.conNewNodeMinImp) {
      const nodeId = await this.createNode(gist, gistVector, gistEpi, memberIds, memberMeanImp, now())
      await this.compressMembers(memberIds, nodeId, 'new_node', now())
      return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'new_node', nodeId }
    }
    // 其余：留情景层，等下个巩固周期（§3.4 表第 3 行）
    return { members: memberIds, gist, qaF1: qaMean, gistEpi, memberMeanEpi, route: 'stayed' }
  }

  /** §2.3 第 3 步：闸门拒收 → 全簇标记不可压缩（记录保留、永不删除）。 */
  private async markIncompressible(memberIds: readonly string[]): Promise<void> {
    for (const id of memberIds) {
      await this.deps.store.updateRecord(id, (r) => ({
        ...r,
        flags: { ...r.flags, incompressible: true },
      }))
    }
  }

  /** §2.3 第 6 步：建新语义节点（S = 簇均 imp，与记录"S 初始化为 imp"一致）。 */
  private async createNode(
    gist: string,
    gistVector: readonly number[],
    epi: number,
    memberIds: readonly string[],
    memberMeanImp: number,
    at: number,
  ): Promise<string> {
    // 注意不能写 (this.deps.newId ?? crypto.randomUUID)：摘出方法裸调用会丢 this（Node 下 ERR_INVALID_THIS）
    const id = this.deps.newId !== undefined ? this.deps.newId() : crypto.randomUUID()
    await this.deps.store.putNode({
      id,
      gist,
      embedding: gistVector,
      epi,
      links: [],
      member_refs: memberIds,
      time_meta: { created_at: at, valid_at: at },
      S: memberMeanImp,
      r_m: 0, // 第 7 步统一刷新
    })
    return id
  }

  /** §2.3 第 6 步：成员压缩归档 —— 指向 gist、记录归档时点（时间旅行视图消费）、退出检索，仅保留回溯索引。
   *  P3-2：同簇成员顺带互连 related 边（pairwise 余弦已由聚类算得——同簇即语义近邻，边免费；
   *  度数上限内、按 id 序确定性消费额度）。成员↔节点的边由 member_refs 承载，不另建。 */
  private async compressMembers(
    memberIds: readonly string[],
    nodeId: string,
    routeKind: 'new_node' | 'attached',
    at: number,
  ): Promise<void> {
    const sorted = [...memberIds].sort()
    for (const id of sorted) {
      await this.deps.store.updateRecord(id, (r) => ({
        ...r,
        links: addRelatedCapped(r.links, sorted.filter((mate) => mate !== id), this.deps.config.graph.maxDegree),
        time_meta: { ...r.time_meta, compressed_at: at },
        flags: { ...r.flags, compressed_into: nodeId, qa_passed: true },
        con_route:
          routeKind === 'new_node'
            ? { kind: 'new_node', nodeId }
            : { kind: 'attached', nodeIds: [nodeId] },
      }))
    }
  }
}
