import { useCallback, useRef } from 'react'
import { useApp } from '../AppContext'
import { sendMessage } from '../api'

export default function ChatInput() {
  const { state, dispatch, showToast } = useApp()
  const { activeProduct, sessions, loading, products } = state
  const inputRef = useRef(null)
  const homeInputRef = useRef(null)
  const fileInputRef = useRef(null)

  const messages = activeProduct ? (sessions[activeProduct]?.messages ?? []) : []
  const sessionId = activeProduct ? (sessions[activeProduct]?.sessionId ?? '') : ''

  const hasExchanged =
    messages.some((m) => m.role === 'user') &&
    messages.some((m) => m.role === 'assistant')

  const lastAssistantMsg = [...messages].reverse().find((m) => m.role === 'assistant')
  const awaitingUpload = lastAssistantMsg?.message_type === 'upload_prompt'

  // All hooks declared unconditionally before any early return
  const handleEndChat = useCallback(() => {
    if (!activeProduct) return
    const activeProductObj = products.find((p) => p.product_name === activeProduct)
    const chatData = {
      product_name: activeProduct,
      display_name: activeProductObj?.display_name ?? activeProduct,
      session_id: sessionId,
      ended_at: new Date().toISOString(),
      messages: messages.map((m) => ({
        role: m.role,
        content: m.content,
        timestamp: m.timestamp ?? new Date().toISOString(),
      })),
    }

    const blob = new Blob([JSON.stringify(chatData, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `chat_${activeProduct}_${Date.now()}.json`
    anchor.click()
    URL.revokeObjectURL(url)

    dispatch({ type: 'END_SESSION', productName: activeProduct })
    if (inputRef.current) inputRef.current.value = ''
  }, [activeProduct, products, sessionId, messages, dispatch])

  const handleSend = useCallback(async () => {
    if (!activeProduct) return
    const text = inputRef.current?.value.trim()
    if (!text || loading) return

    if (text.toLowerCase() === 'end chat') {
      handleEndChat()
      return
    }

    const session = sessions[activeProduct] || { sessionId: crypto.randomUUID(), messages: [] }

    dispatch({ type: 'ADD_MESSAGE', productName: activeProduct, message: { role: 'user', content: text } })
    inputRef.current.value = ''
    inputRef.current.style.height = 'auto'
    dispatch({ type: 'SET_LOADING', value: true })

    try {
      const data = await sendMessage(session.sessionId, text, activeProduct)
      dispatch({
        type: 'ADD_MESSAGE',
        productName: activeProduct,
        message: {
          role: 'assistant',
          content: data.answer,
          sources: data.sources_used,
          message_type: data.message_type || 'text',
          data: data.data,
        },
      })
    } catch (err) {
      dispatch({
        type: 'ADD_MESSAGE',
        productName: activeProduct,
        message: { role: 'assistant', content: `Sorry, something went wrong: ${err.message}` },
      })
    } finally {
      dispatch({ type: 'SET_LOADING', value: false })
    }
  }, [activeProduct, sessions, loading, dispatch, handleEndChat])

  const handleKeyDown = useCallback(
    (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleSend()
      }
    },
    [handleSend]
  )

  const handleUploadClick = useCallback(() => {
    if (loading) return
    fileInputRef.current?.click()
  }, [loading])

  const handleFileSelected = useCallback(
    async (e) => {
      if (!activeProduct) return
      const file = e.target.files?.[0]
      if (!file) return
      e.target.value = ''

      const session = sessions[activeProduct] || { sessionId: crypto.randomUUID(), messages: [] }

      dispatch({ type: 'ADD_MESSAGE', productName: activeProduct, message: { role: 'user', content: `📎 ${file.name}` } })
      dispatch({ type: 'ADD_MESSAGE', productName: activeProduct, message: { role: 'assistant', content: 'Please wait while we verify the details.' } })
      dispatch({ type: 'SET_LOADING', value: true })

      await new Promise((resolve) => setTimeout(resolve, 2000))

      try {
        const data = await sendMessage(session.sessionId, '__proof_submitted__', activeProduct)
        dispatch({
          type: 'ADD_MESSAGE',
          productName: activeProduct,
          message: {
            role: 'assistant',
            content: data.answer,
            sources: data.sources_used,
            message_type: data.message_type || 'text',
            data: data.data,
          },
        })
      } catch (err) {
        dispatch({
          type: 'ADD_MESSAGE',
          productName: activeProduct,
          message: { role: 'assistant', content: `Sorry, something went wrong: ${err.message}` },
        })
      } finally {
        dispatch({ type: 'SET_LOADING', value: false })
      }
    },
    [activeProduct, sessions, loading, dispatch]
  )

  const QUIRKY_FALLBACK = "That's outside my lane! 🚕 I handle ride payments and driver stuff — want to rephrase?"

  const handleHomeSearch = useCallback(async () => {
    const text = homeInputRef.current?.value.trim()
    if (!text || loading) return
    homeInputRef.current.value = ''
    homeInputRef.current.style.height = 'auto'

    dispatch({ type: 'ADD_HOME_MESSAGE', message: { role: 'user', content: text } })
    dispatch({ type: 'SET_LOADING', value: true })

    const sessionId = crypto.randomUUID()
    try {
      const data = await sendMessage(sessionId, text, null)
      const productName = data.sources_used?.[0]
      if (!productName) {
        dispatch({ type: 'ADD_HOME_MESSAGE', message: { role: 'assistant', content: QUIRKY_FALLBACK } })
        return
      }
      dispatch({
        type: 'START_ROUTED_SESSION',
        productName,
        sessionId,
        assistantMessage: {
          role: 'assistant',
          content: data.answer,
          sources: data.sources_used,
          message_type: data.message_type || 'text',
          data: data.data,
        },
      })
    } catch (err) {
      dispatch({ type: 'ADD_HOME_MESSAGE', message: { role: 'assistant', content: "Something went wrong on our end. Please try again!" } })
    } finally {
      dispatch({ type: 'SET_LOADING', value: false })
    }
  }, [loading, dispatch])

  const handleHomeKeyDown = useCallback(
    (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleHomeSearch()
      }
    },
    [handleHomeSearch]
  )

  // ── Home screen input (no product selected) ──────────────────────────
  if (!activeProduct) {
    return (
      <div className="flex items-end gap-2 px-4 py-3 border-t border-gray-200 bg-white shrink-0">
        <textarea
          ref={homeInputRef}
          rows={1}
          disabled={loading}
          onKeyDown={handleHomeKeyDown}
          placeholder="Please type here…"
          className="flex-1 resize-none rounded-2xl border border-gray-300 px-4 py-2.5 text-sm focus:outline-none focus:border-green-500 disabled:bg-gray-50 disabled:text-gray-400 max-h-28 overflow-y-auto scrollbar-hide"
          style={{ lineHeight: '1.4' }}
          onInput={(e) => {
            e.target.style.height = 'auto'
            e.target.style.height = Math.min(e.target.scrollHeight, 112) + 'px'
          }}
        />
        <button
          onClick={handleHomeSearch}
          disabled={loading}
          className="shrink-0 w-10 h-10 rounded-full bg-green-600 hover:bg-green-700 disabled:bg-gray-300 flex items-center justify-center transition-colors"
          aria-label="Send"
        >
          <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M6 12L3.269 3.126A59.768 59.768 0 0121.485 12 59.77 59.77 0 013.27 20.876L5.999 12zm0 0h7.5" />
          </svg>
        </button>
      </div>
    )
  }

  // ── Upload prompt ────────────────────────────────────────────────────
  if (awaitingUpload) {
    return (
      <div className="px-4 py-3 border-t border-gray-200 bg-white shrink-0">
        <input ref={fileInputRef} type="file" className="hidden" accept="image/*,.pdf" onChange={handleFileSelected} />
        <button
          onClick={handleUploadClick}
          disabled={loading}
          className="w-full py-3 rounded-2xl bg-green-600 hover:bg-green-700 disabled:bg-gray-300 text-white text-sm font-medium flex items-center justify-center gap-2 transition-colors"
        >
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
          </svg>
          Upload Proof of Payment
        </button>
      </div>
    )
  }

  // ── Text input ───────────────────────────────────────────────────────
  const placeholder = hasExchanged ? "Type 'end chat' to close this chat" : 'Enter your query…'

  return (
    <div className="flex items-end gap-2 px-4 py-3 border-t border-gray-200 bg-white shrink-0">
      <textarea
        ref={inputRef}
        rows={1}
        disabled={loading}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className="flex-1 resize-none rounded-2xl border border-gray-300 px-4 py-2.5 text-sm focus:outline-none focus:border-green-500 disabled:bg-gray-50 disabled:text-gray-400 max-h-28 overflow-y-auto scrollbar-hide"
        style={{ lineHeight: '1.4' }}
        onInput={(e) => {
          e.target.style.height = 'auto'
          e.target.style.height = Math.min(e.target.scrollHeight, 112) + 'px'
        }}
      />
      <button
        onClick={handleSend}
        disabled={loading}
        className="shrink-0 w-10 h-10 rounded-full bg-green-600 hover:bg-green-700 disabled:bg-gray-300 flex items-center justify-center transition-colors"
        aria-label="Send"
      >
        <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M6 12L3.269 3.126A59.768 59.768 0 0121.485 12 59.77 59.77 0 013.27 20.876L5.999 12zm0 0h7.5" />
        </svg>
      </button>
    </div>
  )
}
