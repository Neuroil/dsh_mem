import type { Context } from '@deepseek-ai/cordis'
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'
import { describe, expect, it, vi } from 'vitest'
import type { JudgeLlmConfig } from '../src/config.js'
import { CordisLlm } from '../src/llm.js'

const config: JudgeLlmConfig = {
  provider: 'test', model: 'judge', temperature: 0, maxTokens: 256, reasoningEffort: 'off',
}
const reply: StreamChunk = { type: 'text-delta', index: 0, text: ' answer ' }
const stop: StreamChunk = { type: 'finish', reason: { kind: 'stop' } }

describe('CordisLlm', () => {
  it('旧配置默认关闭思考；按调用收紧输出上限，外发前过滤两种提示词', async () => {
    const stream = vi.fn(async function* (_options: GenerateOptions) { yield reply; yield stop })
    const ctx = { llm: { stream } } as unknown as Context
    const { reasoningEffort: _, ...legacy } = config
    const llm = new CordisLlm(ctx, legacy as JudgeLlmConfig)
    const signal = new AbortController().signal
    await llm.complete('password=private', 'sk-abcdefghijklmnop', signal, 16)
    expect(stream.mock.calls[0]![0]).toMatchObject({
      reasoningEffort: 'off', signal, maxTokens: 16, system: 'password=[REDACTED]',
      messages: [{ content: [{ type: 'text', text: '[REDACTED]' }] }],
    })
    await llm.complete('s', 'u', undefined, 512)
    expect(stream.mock.calls[1]![0].maxTokens).toBe(256)
  })

  it.each(['low', 'high', 'max', 'provider'] as const)('思考选项 %s 透传，provider 表示省略', async (reasoningEffort) => {
    const stream = vi.fn(async function* (_options: GenerateOptions) { yield reply; yield stop })
    const ctx = { llm: { stream } } as unknown as Context
    await new CordisLlm(ctx, { ...config, reasoningEffort }).complete('s', 'u')
    const options = stream.mock.calls[0]![0]
    if (reasoningEffort === 'provider') expect(options).not.toHaveProperty('reasoningEffort')
    else expect(options.reasoningEffort).toBe(reasoningEffort)
  })

  it('只累计各流末次上报的实际用量，失败和遗漏各自记账，日志不含原文', async () => {
    const debug = vi.fn()
    const stream = async function* (options: GenerateOptions): AsyncGenerator<StreamChunk> {
      if (options.system === 'throw') throw new Error('transport')
      if (options.system === 'empty') return
      yield { type: 'usage', usage: { inputTokens: 3, outputTokens: 2 } }
      if (options.system === 'fail') {
        yield { type: 'finish', reason: { kind: 'error', failure: { code: 'FAILED', message: 'echoed prompt' } } }
        return
      }
      yield reply
      yield { type: 'usage', usage: {
        inputTokens: 7, outputTokens: 4, cacheReadTokens: 12, cacheWriteTokens: 6, reasoningTokens: 1,
      } }
      yield stop
    }
    const ctx = { llm: { stream }, logger: () => ({ debug }) } as unknown as Context
    const llm = new CordisLlm(ctx, config)
    expect(await llm.complete('ok', 'original prompt')).toBe('answer')
    const snapshot = llm.getUsage()
    await expect(llm.complete('fail', 'u')).rejects.toThrow(/code=FAILED）$/)
    await expect(llm.complete('throw', 'u')).rejects.toThrow('transport')
    await expect(llm.complete('empty', 'u')).rejects.toThrow('空回复')
    expect(snapshot.calls).toBe(1)
    expect(llm.getUsage()).toEqual({
      calls: 4, missingUsage: 2, inputTokens: 10, outputTokens: 6,
      cacheReadTokens: 12, cacheWriteTokens: 6, reasoningTokens: 1,
    })
    expect(debug).toHaveBeenCalledTimes(4)
    expect(JSON.stringify(debug.mock.calls)).not.toMatch(/prompt|answer/)
  })
})
