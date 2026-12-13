import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { readQueryParamFromWindow, stripQueryParamFromWindow } from '../src/api/inviteUrl.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

function createMockWindow({ pathname = '/', search = '', hash = '', historyState = null } = {}) {
  const replaceCalls = []
  const win = {
    location: { pathname, search, hash },
    history: {
      state: historyState,
      replaceState(state, title, url) {
        replaceCalls.push({ state, title, url })
        const parsed = new URL(url, 'https://care.example.org')
        win.location.pathname = parsed.pathname
        win.location.search = parsed.search
        win.location.hash = parsed.hash
        win.history.state = state
      },
    },
    _replaceCalls: replaceCalls,
  }
  return win
}

// 1. Captures token and immediately strips ONLY companion_invite, preserving pathname, params, hash, and history state
{
  const initialHistoryState = { source: 'deep-link', idx: 3 }
  const win = createMockWindow({
    pathname: '/care/portal',
    search: '?foo=bar&companion_invite=tok_secret_123&tab=2',
    hash: '#invite-section',
    historyState: initialHistoryState,
  })

  const captured = readQueryParamFromWindow(win, 'companion_invite')
  assert.equal(captured, 'tok_secret_123')

  const strippedFirst = stripQueryParamFromWindow(win, 'companion_invite')
  assert.equal(strippedFirst, true)
  assert.equal(win._replaceCalls.length, 1)
  assert.equal(win._replaceCalls[0].url, '/care/portal?foo=bar&tab=2#invite-section')
  assert.deepEqual(win._replaceCalls[0].state, initialHistoryState)
  assert.equal(win.location.search, '?foo=bar&tab=2')
  assert.equal(win.location.hash, '#invite-section')
  assert.equal(captured, 'tok_secret_123')

  // 2. Simulates React 18 StrictMode double-effect invocation: second strip is a safe no-op
  const strippedSecond = stripQueryParamFromWindow(win, 'companion_invite')
  assert.equal(strippedSecond, false)
  assert.equal(win._replaceCalls.length, 1)
  assert.equal(captured, 'tok_secret_123')
}

// 3. Single companion_invite param removes '?' cleanly while keeping pathname & hash
{
  const win = createMockWindow({
    pathname: '/',
    search: '?companion_invite=tok_only_123',
    hash: '#top',
  })
  const captured = readQueryParamFromWindow(win, 'companion_invite')
  assert.equal(captured, 'tok_only_123')
  assert.equal(stripQueryParamFromWindow(win, 'companion_invite'), true)
  assert.equal(win._replaceCalls[0].url, '/#top')
  assert.equal(win.location.search, '')
  assert.equal(win.location.hash, '#top')
}

// 4. Absence of companion_invite -> normal startup, no replaceState call
{
  const win = createMockWindow({
    pathname: '/',
    search: '?view=caregiver',
    hash: '#main',
  })
  assert.equal(readQueryParamFromWindow(win, 'companion_invite'), null)
  assert.equal(stripQueryParamFromWindow(win, 'companion_invite'), false)
  assert.equal(win._replaceCalls.length, 0)
  assert.equal(win.location.search, '?view=caregiver')
}

// 5. Verify App.jsx wiring & absence of raw token logging
{
  const appSource = fs.readFileSync(path.join(__dirname, '../src/App.jsx'), 'utf8')
  assert.match(appSource, /readQueryParamFromWindow\([\s\S]*'companion_invite'\)/)
  assert.match(appSource, /useEffect\(\(\)\s*=>\s*\{[\s\S]*stripQueryParamFromWindow\(window,\s*'companion_invite'\)/)
  assert.doesNotMatch(appSource, /console\.\w+\([^)]*companionInviteToken/)
}

console.log('test_invite_url_cleanup: ALL PASSED')
