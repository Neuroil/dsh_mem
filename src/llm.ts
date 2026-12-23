/**
 * 内部 LLM 调用（设计 §5.0）：M5 判分 / 矛盾判定 / 候选抽取一律经 ctx.llm
 * 的提供方无关流服务（compaction-basic 是先例），模型经 Config 选择。
 */
import type { Context, Logger } from '@deepseek-ai/cordis'
import { BlockAssembler, createUserMessage, ReasoningEffortId, type TokenUsage } from '@deepseek-ai/dsh-llm'
import { redactSecrets } from './tokens.js'
import type { InternalLlm } from './types.js'
import type { JudgeLlmConfig } from './config.js'

/** dsh-llm 的 inputTokens 不含缓存读写；未上报用量的调用单列，不用估算值填补。 */
export interface LlmUsage {
  calls: number
  missingUsage: number
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  reasoningTokens: number
}

export class CordisLlm implements InternalLlm {
  private readonly ctx: Context
  private readonly config: JudgeLlmConfig
  private readonly logger?: Logger
  private readonly usage: LlmUsage = {
    calls: 0, missingUsage: 0, inputTokens: 0, outputTokens: 0,
    cacheReadTokens: 0, cacheWriteTokens: 0, reasoningTokens: 0,
  }

  constructor(ctx: Context, config: JudgeLlmConfig) {
    this.ctx = ctx
    this.config = config
    if (typeof ctx.logger === 'function') this.logger = ctx.logger('dsh-mem')
  }

  getUsage(): LlmUsage {
    return { ...this.usage }
  }

  private recordUsage(usage: TokenUsage | undefined): void {
    this.usage.calls++
    if (usage) {
      this.usage.inputTokens += usage.inputTokens
      this.usage.outputTokens += usage.outputTokens
      this.usage.cacheReadTokens += usage.cacheReadTokens ?? 0
      this.usage.cacheWriteTokens += usage.cacheWriteTokens ?? 0
      this.usage.reasoningTokens += usage.reasoningTokens ?? 0
    } else {
      this.usage.missingUsage++
    }
    this.logger?.debug?.('内部 LLM 累计用量：%o', this.getUsage())
  }

  async complete(system: string, user: string, signal?: AbortSignal, maxOutputTokens?: number): Promise<string> {
    const message = createUserMessage({
      content: [{ type: 'text', text: redactSecrets(user) }],
      source: { kind: 'user' },
    })
    const assembler = new BlockAssembler()
    const effort = this.config.reasoningEffort ?? 'off'
    try {
      for await (const chunk of this.ctx.llm.stream({
        provider: this.config.provider,
        model: this.config.model,
        messages: [message],
        system: redactSecrets(system),
        temperature: this.config.temperature,
        maxTokens: Math.min(this.config.maxTokens, maxOutputTokens ?? this.config.maxTokens),
        ...(effort === 'provider' ? {} : { reasoningEffort: ReasoningEffortId(effort) }),
        ...(signal ? { signal } : {}),
      })) {
        assembler.push(chunk)
      }
    } finally {
      // 只读最后一份 usage（流中可能多次报告累计值）；异常、中止和空回复也记账。
      this.recordUsage(assembler.usage)
    }
    // dsh-llm 契约：适配器/提供方失败被规范化为终态 error/aborted finish 块，
    // 迭代本身不抛错——必须经 assembler.finish 读取，否则真实失败被误报为"空回复"。
    const finish = assembler.finish
    if (finish.kind === 'error' || finish.kind === 'aborted') {
      const failure = finish.failure
      const status = failure.status !== undefined ? ` status=${failure.status}` : ''
      throw new Error(
        `ctx.llm 调用失败（provider=${this.config.provider} model=${this.config.model} code=${failure.code}${status}）`,
      )
    }
    const text = assembler
      .blocks()
      .filter((block): block is Extract<typeof block, { type: 'text' }> => block.type === 'text')
      .map((block) => block.text)
      .join('')
      .trim()
    if (!text) throw new Error(`ctx.llm 空回复（provider=${this.config.provider} model=${this.config.model}）`)
    return text
  }
}
