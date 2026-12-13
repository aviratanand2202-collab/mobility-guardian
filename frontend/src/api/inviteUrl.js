/**
 * Pure URL query-parameter helpers for capturing and immediately scrubbing
 * single-use invitation tokens from the browser address bar without
 * discarding pathname, unrelated query parameters, hash, or history state.
 */

export function readQueryParamFromWindow(win, paramName) {
  if (!win || !win.location || !win.location.search || !paramName) {
    return null
  }
  const value = new URLSearchParams(win.location.search).get(paramName)
  return value || null
}

export function stripQueryParamFromWindow(win, paramName) {
  if (!win || !win.location || !win.location.search || !paramName) {
    return false
  }
  const params = new URLSearchParams(win.location.search)
  if (!params.has(paramName)) {
    return false
  }
  params.delete(paramName)
  const nextSearch = params.toString()
  const pathname = win.location.pathname || '/'
  const hash = win.location.hash || ''
  const nextUrl = `${pathname}${nextSearch ? `?${nextSearch}` : ''}${hash}`
  win.history?.replaceState?.(win.history.state ?? null, '', nextUrl)
  return true
}
