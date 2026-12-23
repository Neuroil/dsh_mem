/**
 * 无模型分词器时的保守预算，不作计费依据：3 个 ASCII 字符或 1 个非 ASCII
 * UTF-16 码元约算 1 Token。用整数累计，避免逐字符舍入。
 */
export function estimateTokens(text: string): number {
  let units = text.length
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) > 0x7f) units += 2
  }
  return Math.ceil(units / 3)
}

/** 取预算内的最长前缀；不拆开代理对，也不扫描被截掉的长尾。 */
export function truncateTokens(text: string, maxTokens: number): string {
  let remaining = Math.floor(maxTokens) * 3
  if (!(remaining > 0)) return ''
  for (let i = 0; i < text.length;) {
    const code = text.codePointAt(i)!
    remaining -= code <= 0x7f ? 1 : code <= 0xffff ? 3 : 6
    if (remaining < 0) return text.slice(0, i)
    i += code <= 0xffff ? 1 : 2
  }
  return text
}

const masked = '[REDACTED]'
// 未闭合的私钥块（例如被截断的会话）也不能向外发送。
const privateKey = /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|$)/gi
const urlCredentials = /(\b[a-z][\w+.-]{0,31}:\/\/)[^\s/:@]*:[^\s/@]+@/gi
const authorization = /\bBearer\s+[a-z\d._~+/-]+=*/gi
// 常见厂商的独立密钥、访问密钥 ID 及 JWT（不依赖前面的字段名）。
const token = /\b(?:(?:sk[-_]|gh[pousr]_|github_pat_|glpat-|xox[baprs]-|npm_|pypi-)[\w-]{8,}|(?:AKIA|ASIA)[A-Z\d]{16}|AIza[\w-]{30,}|eyJ[\w-]+\.[\w-]+\.[\w-]+)/g
// 支持环境变量、JSON、命令行与中文赋值。引号内可能包含空格或转义字符。
const assignment = /((?:(?<![a-z\d])(?:api[ _-]?key|access[ _-]?key(?:[ _-]?id)?|(?:api|auth|access|refresh|bearer)?[ _-]?token|(?:client[ _-]?)?secret|(?:secret|private)[ _-]?key|password|passwd|passphrase|pwd|authorization)|密钥|密码|口令|令牌)["']?\s*(?:[:：=]|是|\bis\b)\s*)("(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'|`[^`\r\n]*`|(?:(?:Basic|Token)\s+)?[^\s，；。]+)/gi

/** 在截断、落盘和发送给模型之前过滤常见凭据；普通文本原样保留。 */
export function redactSecrets(text: string): string {
  return text
    .replace(privateKey, masked)
    .replace(urlCredentials, `$1${masked}@`)
    .replace(authorization, masked)
    .replace(token, masked)
    .replace(assignment, (_, prefix: string, value: string) => {
      const quote = value[0]!
      const quoted = quote === '"' || quote === "'" || quote === '`'
      return prefix + (quoted ? quote + masked + quote : masked)
    })
}
