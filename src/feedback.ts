import type { Context } from '@deepseek-ai/cordis'
import type { MessageFeedbackRating } from '@deepseek-ai/dsh-message-feedback'
import type { SessionEvent, SessionHeader } from '@deepseek-ai/dsh-session'
import { feedbackWeight, type ScoredUse } from './scoring.js'
import type { ScoredCandidate } from './types.js'

// Keep only in-process attribution, never messages, feedback notes or embeddings.
const MAX_TURNS = 64
const MAX_OUTPUTS = 512
const MAX_USES = 128

type Rating = MessageFeedbackRating | undefined
type Receipts = Promise<readonly ScoredUse[]>
type ApplyFeedback = (scopeKey: string | undefined, uses: readonly ScoredUse[], rating: Rating) => Promise<void>

interface Turn {
  scopeKey: string | undefined
  automatic: Map<string, Promise<ScoredUse | undefined>>
  prompt: Promise<ScoredUse | undefined>[]
  tools: Receipts[]
}

interface Output {
  scopeKey: string | undefined
  createdAt: number
  seq: number
  uses: Receipts
  lastSeq: number
  rating?: MessageFeedbackRating
}

/** Join live exposures to append-origin messages, then to live or cold feedback. */
export class FeedbackObserver {
  private readonly turns = new Map<string, Turn>()
  private readonly outputs = new Map<string, Output>()
  private readonly votes = new WeakMap<ScoredUse, number>()

  constructor(
    private readonly apply: ApplyFeedback,
    private readonly log: (message: string, error: unknown) => void,
  ) {}

  install(ctx: Context): void {
    ctx.on('session/event', (session, event) => {
      switch (event.type) {
        case 'assistant/message':
          this.associate(session.header, event)
          break
        case 'turn/end':
          this.turns.delete(session.id)
          break
        case 'feedback/message-put':
        case 'feedback/message-delete':
          return this.commit(session.header, event)
      }
    })
    ctx.on('session/disposed', (session) => { this.turns.delete(session.id) })
    // Only cold mutations emit this event. The canonical log is borrowed; do
    // not copy it, retain it, or replay feedback from the preceding prefix.
    ctx.on('feedback/committed', ({ meta, events }) => {
      const last = events.at(-1)
      if (last?.type === 'feedback/message-put' || last?.type === 'feedback/message-delete') {
        return this.commit(meta, last, events)
      }
    })
  }

  /** Called synchronously on display, before the queued score writes have necessarily run.
   * `prompt` is the current automatic section BEFORE per-turn dedup; absent for tools. */
  expose(sessionId: string | undefined, scopeKey: string | undefined, scored: Receipts, prompt?: readonly ScoredCandidate[]): void {
    const uses = scored.catch((error) => {
      this.log('memory usage scoring failed', error)
      return []
    })
    if (sessionId === undefined) return
    let turn = this.turns.get(sessionId)
    if (!turn || turn.scopeKey !== scopeKey) {
      turn = { scopeKey, automatic: new Map(), prompt: [], tools: [] }
      this.turns.set(sessionId, turn)
      if (this.turns.size > MAX_TURNS) this.turns.delete(this.turns.keys().next().value!)
    }
    if (prompt === undefined) {
      turn.tools.push(uses)
      if (turn.tools.length > MAX_USES) turn.tools.shift()
      return
    }
    turn.prompt = []
    for (const { id } of prompt) {
      let receipt = turn.automatic.get(id)
      if (!receipt) {
        receipt = uses.then((batch) => batch.find((use) => use.id === id))
        turn.automatic.set(id, receipt)
        if (turn.automatic.size > MAX_USES) turn.automatic.delete(turn.automatic.keys().next().value!)
      }
      turn.prompt.push(receipt)
    }
  }

  private associate(header: SessionHeader, event: SessionEvent<'assistant/message'>): void {
    const turn = this.turns.get(header.id)
    if (!turn || event.surfaceOp !== 'append' || !event.data.message.content.length) return
    if (!turn.tools.length && !turn.prompt.length) return
    // Tool results remain in this turn's history; each step renders a fresh
    // automatic section. Snapshot now so later searches cannot affect this reply.
    const uses = Promise.all([...turn.tools, ...turn.prompt]).then((batches) =>
      [...new Set(batches.flat().filter((use): use is ScoredUse => use !== undefined))].slice(-MAX_USES))
    turn.prompt = []
    this.outputs.set(JSON.stringify([header.id, event.data.message.id]), {
      scopeKey: turn.scopeKey, createdAt: header.createdAt, seq: event.seq, uses, lastSeq: event.seq,
    })
    if (this.outputs.size > MAX_OUTPUTS) this.outputs.delete(this.outputs.keys().next().value!)
  }

  private commit(
    header: SessionHeader,
    event: SessionEvent<'feedback/message-put' | 'feedback/message-delete'>,
    prefix?: readonly SessionEvent[],
  ): Promise<void> | undefined {
    if (event.data.sessionId !== header.id) return
    const messageId = event.type === 'feedback/message-put' ? event.data.item.messageId : event.data.messageId
    const target = this.outputs.get(JSON.stringify([header.id, messageId]))
    if (!target || header.createdAt !== target.createdAt || event.seq <= target.lastSeq) return
    if (prefix) {
      const output = prefix[target.seq]
      if (output?.type !== 'assistant/message' || output.seq !== target.seq || output.data.message.id !== messageId) return
    }
    target.lastSeq = event.seq
    const rating = event.type === 'feedback/message-put' ? event.data.item.rating : undefined
    if (rating === target.rating) return
    const delta = feedbackWeight(rating) - feedbackWeight(target.rating)
    target.rating = rating
    return this.correct(target, delta).catch((error) => this.log('memory feedback failed', error))
  }

  private async correct(target: Output, delta: number): Promise<void> {
    // Several assistant outputs may share one usage receipt. Count one vote per
    // output, but cap the total correction at one gain in either direction.
    const groups = new Map<Rating, ScoredUse[]>()
    for (const use of await target.uses) {
      const votes = (this.votes.get(use) ?? 0) + delta
      this.votes.set(use, votes)
      const rating = votes > 0 ? 'positive' : votes < 0 ? 'negative' : undefined
      const group = groups.get(rating)
      if (group) group.push(use)
      else groups.set(rating, [use])
    }
    await Promise.all(Array.from(groups, ([rating, uses]) => this.apply(target.scopeKey, uses, rating)))
  }
}
