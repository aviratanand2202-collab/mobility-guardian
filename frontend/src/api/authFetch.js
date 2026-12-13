/**
 * In-memory access token store + automatic Bearer injection & single-flight refresh wrapper.
 * Access tokens never touch localStorage or sessionStorage; HTTP-only refresh cookies stay
 * browser-managed via `credentials: 'include'`.
 */
let _accessToken = null
let _refreshPromise = null
let _wrapperInstalled = false
let _rawFetch = null
let _onAuthLost = null

export function setAccessToken(token) {
  _accessToken = token || null
}

export function getAccessToken() {
  return _accessToken
}

async function performSingleFlightRefresh(fetchFn) {
  if (!_refreshPromise) {
    _refreshPromise = (async () => {
      const res = await fetchFn('/api/auth/refresh', {
        method: 'POST',
        credentials: 'include',
      })
      if (!res.ok) {
        _accessToken = null
        return null
      }
      const data = await res.json().catch(() => null)
      if (!data?.access_token) {
        _accessToken = null
        return null
      }
      _accessToken = data.access_token
      return data
    })().finally(() => {
      _refreshPromise = null
    })
  }
  return _refreshPromise
}

export async function refreshAuthSession() {
  if (typeof window === 'undefined') return null
  const fetchFn = _rawFetch || window.fetch.bind(window)
  return performSingleFlightRefresh(fetchFn)
}

export function installAuthFetchWrapper(onAuthLost) {
  _onAuthLost = typeof onAuthLost === 'function' ? onAuthLost : null
  if (_wrapperInstalled || typeof window === 'undefined' || typeof window.fetch !== 'function') {
    return
  }
  _rawFetch = window.fetch.bind(window)
  _wrapperInstalled = true

  window.fetch = async (input, init = {}) => {
    const urlStr = typeof input === 'string' ? input : input?.url || ''
    const isRelativeApi = urlStr.startsWith('/api/')
    if (!isRelativeApi) {
      return _rawFetch(input, init)
    }

    const isAuthRoute = urlStr.startsWith('/api/auth/')
    const isGuestCompanionRoute =
      urlStr.startsWith('/api/companion/invite/') ||
      urlStr === '/api/companion/invite/inspect' ||
      urlStr === '/api/companion/invite/consent' ||
      urlStr.includes('/stop-sharing') ||
      (urlStr.startsWith('/api/companion/sessions/') && urlStr.endsWith('/location'))

    const nextInit = { ...init }
    if (isAuthRoute) {
      nextInit.credentials = nextInit.credentials || 'include'
    }

    const headers = new Headers(nextInit.headers || (input instanceof Request ? input.headers : undefined) || {})
    if (!isGuestCompanionRoute && _accessToken && !headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${_accessToken}`)
    }
    nextInit.headers = headers

    const res = await _rawFetch(input, nextInit)
    if (res.status === 401 && !isAuthRoute && !isGuestCompanionRoute && _accessToken) {
      const refreshed = await performSingleFlightRefresh(_rawFetch)
      if (refreshed?.access_token) {
        const retryHeaders = new Headers(nextInit.headers)
        retryHeaders.set('Authorization', `Bearer ${refreshed.access_token}`)
        return _rawFetch(input, { ...nextInit, headers: retryHeaders })
      }
      if (_onAuthLost) {
        _onAuthLost()
      }
    }
    return res
  }
}
