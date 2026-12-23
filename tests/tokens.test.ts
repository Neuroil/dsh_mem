import { describe, expect, it } from 'vitest'
import { estimateTokens, redactSecrets, truncateTokens } from '../src/tokens.js'

describe('Token 预算', () => {
  it('混合文本只在累计后向上取整', () => {
    expect(estimateTokens('')).toBe(0)
    expect(estimateTokens('abcdefg')).toBe(3)
    expect(estimateTokens('a汉bc')).toBe(2)
    expect(estimateTokens('汉字\u{20000}')).toBe(4)
  })

  it('取满足预算的最长前缀，不截断代理对', () => {
    const text = 'abc\u{20000}中de'
    expect(truncateTokens(text, 0)).toBe('')
    expect(truncateTokens(text, 2)).toBe('abc')
    expect(truncateTokens(text, 3)).toBe('abc\u{20000}')
    expect(truncateTokens(text, 5)).toBe(text)
    for (let budget = 0; budget <= 5; budget++) {
      const prefix = truncateTokens(text, budget)
      expect(estimateTokens(prefix)).toBeLessThanOrEqual(budget)
      const next = text.codePointAt(prefix.length)
      if (next !== undefined) expect(estimateTokens(prefix + String.fromCodePoint(next))).toBeGreaterThan(budget)
    }
  })
})

describe('常见凭据脱敏', () => {
  it.each([
    'sk-proj-abcdefghijklmnop', 'github_pat_abcdefghijk', 'ghp_abcdefghijklmno',
    'xoxb-12345678-abcd', 'AKIA1234567890ABCDEF', 'eyJhbGciOiJ.eyJzdWIiOiIxMjM.signature',
    'Bearer opaqueToken',
  ])('遮盖独立凭据 %s', (credential) => {
    expect(redactSecrets(`前 ${credential} 后`)).toBe('前 [REDACTED] 后')
  })

  it('识别环境变量、JSON、授权头、中文赋值和 URL，不泄露带空格的密码', () => {
    const text = [
      'OPENAI_API_KEY=confidential', 'AWS_SECRET_ACCESS_KEY=confidential',
      'Authorization: Basic YWxpY2U6YWJj', '密码是confidential，保留这句',
      'https://alice:confidential@example.org', '{"password":"two words", "accessToken":"confidential"}',
    ].join('\n')
    const safe = redactSecrets(text)
    expect(safe).not.toMatch(/confidential|alice|YWxpY2U6YWJj|two|words/)
    expect(safe).toContain('保留这句')
    expect(safe).toContain('https://[REDACTED]@example.org')
    expect(safe).toContain('{"password":"[REDACTED]", "accessToken":"[REDACTED]"}')
    expect(redactSecrets(safe)).toBe(safe)
  })

  it('完整和截断的 PEM 私钥均整段删除', () => {
    const key = '-----BEGIN RSA PRIVATE KEY-----\nconfidential\n'
    expect(redactSecrets(key)).toBe('[REDACTED]')
    expect(redactSecrets(key + '-----END RSA PRIVATE KEY-----\n后文')).toBe('[REDACTED]\n后文')
  })

  it('普通文本和安全术语不改写', () => {
    const safe = 'Use an API key from the password manager; 减少 token 开销。'
    expect(redactSecrets(safe)).toBe(safe)
  })
})
