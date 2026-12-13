import React, { useState } from 'react'

export default function LoginView({ onAuthenticated, publicRegistrationEnabled = true }) {
  const [mode, setMode] = useState('login') // 'login' | 'register'
  const effectiveMode = publicRegistrationEnabled ? mode : 'login'
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [patientUserId, setPatientUserId] = useState('')
  const [errorMsg, setErrorMsg] = useState(null)
  const [isSubmitting, setIsSubmitting] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setErrorMsg(null)
    if (!email.trim() || !password) {
      setErrorMsg('Email and password are required.')
      return
    }
    if (effectiveMode === 'register' && password.length < 10) {
      setErrorMsg('Password must be at least 10 characters.')
      return
    }

    setIsSubmitting(true)
    try {
      const endpoint = effectiveMode === 'login' ? '/api/auth/login' : '/api/auth/register'
      const body =
        effectiveMode === 'login'
          ? { email: email.trim(), password }
          : {
              email: email.trim(),
              password,
              role: 'patient',
              ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
              ...(patientUserId.trim() ? { user_id: patientUserId.trim() } : {}),
            }

      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify(body),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `Authentication failed (${res.status})`)
      }
      if (onAuthenticated) {
        onAuthenticated(data)
      }
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div
      className="auth-login-shell"
      style={{
        maxWidth: '420px',
        margin: '64px auto',
        padding: '28px',
        borderRadius: '14px',
        background: '#ffffff',
        border: '1px solid #e2e8f0',
        boxShadow: '0 10px 28px rgba(15, 23, 42, 0.08)',
      }}
    >
      <div style={{ marginBottom: '18px' }}>
        <h2 style={{ margin: '0 0 6px 0', fontSize: '20px', color: '#0f172a' }}>
          🛡️ Mobility Guardian {effectiveMode === 'login' ? 'Sign In' : 'Patient Registration'}
        </h2>
        <p style={{ margin: 0, fontSize: '13px', color: '#475569' }}>
          {effectiveMode === 'login'
            ? publicRegistrationEnabled
              ? 'Authenticate to access assigned safety monitoring and patient controls.'
              : 'Authenticate to access assigned safety monitoring. Accounts are provisioned by an administrator.'
            : 'Create a patient self-monitoring account. Caregiver and technical accounts are provisioned by administrators.'}
        </p>
      </div>

      {errorMsg && (
        <div
          role="alert"
          style={{
            marginBottom: '14px',
            padding: '10px 12px',
            borderRadius: '8px',
            background: '#fef2f2',
            color: '#b91c1c',
            border: '1px solid #fecaca',
            fontSize: '13px',
          }}
        >
          {errorMsg}
        </div>
      )}

      <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div>
          <label htmlFor="auth-email-input" style={{ display: 'block', fontSize: '13px', fontWeight: 600, marginBottom: '4px' }}>
            Email
          </label>
          <input
            id="auth-email-input"
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="name@example.org"
            style={{ width: '100%', padding: '9px 11px', borderRadius: '8px', border: '1px solid #cbd5e1', boxSizing: 'border-box' }}
            disabled={isSubmitting}
          />
        </div>

        <div>
          <label htmlFor="auth-password-input" style={{ display: 'block', fontSize: '13px', fontWeight: 600, marginBottom: '4px' }}>
            Password
          </label>
          <input
            id="auth-password-input"
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder={effectiveMode === 'register' ? 'Minimum 10 characters' : 'Enter your password'}
            style={{ width: '100%', padding: '9px 11px', borderRadius: '8px', border: '1px solid #cbd5e1', boxSizing: 'border-box' }}
            disabled={isSubmitting}
          />
        </div>

        {effectiveMode === 'register' && (
          <>
            <div>
              <label htmlFor="auth-display-name" style={{ display: 'block', fontSize: '13px', fontWeight: 600, marginBottom: '4px' }}>
                Display Name (optional)
              </label>
              <input
                id="auth-display-name"
                type="text"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Patient name"
                style={{ width: '100%', padding: '9px 11px', borderRadius: '8px', border: '1px solid #cbd5e1', boxSizing: 'border-box' }}
                disabled={isSubmitting}
              />
            </div>
            <div>
              <label htmlFor="auth-patient-id" style={{ display: 'block', fontSize: '13px', fontWeight: 600, marginBottom: '4px' }}>
                Patient Identifier (optional)
              </label>
              <input
                id="auth-patient-id"
                type="text"
                value={patientUserId}
                onChange={(e) => setPatientUserId(e.target.value)}
                placeholder="Auto-generated if blank"
                style={{ width: '100%', padding: '9px 11px', borderRadius: '8px', border: '1px solid #cbd5e1', boxSizing: 'border-box' }}
                disabled={isSubmitting}
              />
            </div>
          </>
        )}

        <button
          type="submit"
          disabled={isSubmitting}
          style={{
            marginTop: '4px',
            padding: '10px 14px',
            borderRadius: '8px',
            border: 'none',
            background: '#1e40af',
            color: '#ffffff',
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          {isSubmitting ? 'Submitting...' : effectiveMode === 'login' ? 'Sign In' : 'Create Patient Account'}
        </button>
      </form>

      {publicRegistrationEnabled && (
        <div style={{ marginTop: '14px', fontSize: '13px', textAlign: 'center', color: '#475569' }}>
          {effectiveMode === 'login' ? (
            <button
              type="button"
              onClick={() => {
                setMode('register')
                setErrorMsg(null)
              }}
              style={{ background: 'none', border: 'none', color: '#1d4ed8', cursor: 'pointer', textDecoration: 'underline' }}
            >
              New patient? Register a patient account
            </button>
          ) : (
            <button
              type="button"
              onClick={() => {
                setMode('login')
                setErrorMsg(null)
              }}
              style={{ background: 'none', border: 'none', color: '#1d4ed8', cursor: 'pointer', textDecoration: 'underline' }}
            >
              Already registered? Sign in
            </button>
          )}
        </div>
      )}
    </div>
  )
}
