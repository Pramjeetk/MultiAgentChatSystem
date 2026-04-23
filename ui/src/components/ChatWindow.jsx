import { useCallback, useEffect, useRef } from 'react'
import { useApp } from '../AppContext'
import { sendMessage } from '../api'
import MessageBubble from './MessageBubble'
import TypingIndicator from './TypingIndicator'

export default function ChatWindow() {
  const { state, dispatch } = useApp()
  const { sessions, activeProduct, loading, homeMessages } = state
  const bottomRef = useRef(null)

  const session = activeProduct ? sessions[activeProduct] : null
  const messages = session?.messages ?? []
  const visibleMessages = activeProduct ? messages : homeMessages

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [visibleMessages, loading])

  // Called when user clicks "Select this ride" in a ride card
  const handleSelectRide = useCallback(
    async (rideId) => {
      if (!activeProduct || loading) return
      const sess = sessions[activeProduct]
      if (!sess) return

      const userMsg = `I'm reporting an issue with ride ${rideId}`
      dispatch({
        type: 'ADD_MESSAGE',
        productName: activeProduct,
        message: { role: 'user', content: userMsg },
      })
      dispatch({ type: 'SET_LOADING', value: true })

      try {
        const data = await sendMessage(sess.sessionId, rideId, activeProduct)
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
          message: {
            role: 'assistant',
            content: `Sorry, something went wrong: ${err.message}`,
          },
        })
      } finally {
        dispatch({ type: 'SET_LOADING', value: false })
      }
    },
    [activeProduct, sessions, loading, dispatch]
  )

  return (
    <div className="flex flex-col flex-1 overflow-y-auto px-4 py-4 scrollbar-hide">
      {/* Greeting (shown only when no messages at all) */}
      {visibleMessages.length === 0 && (
        <div className="flex justify-start mb-2">
          <div className="max-w-[80%] px-4 py-2.5 rounded-2xl rounded-bl-sm text-sm leading-relaxed bg-white border border-gray-200 text-gray-800 shadow-sm">
            Hola from Ola! 👋 Choose the issue you're facing to get started.
          </div>
        </div>
      )}

      {visibleMessages.map((msg, i) => (
        <MessageBubble key={i} message={msg} onSelectRide={handleSelectRide} />
      ))}

      {loading && <TypingIndicator />}
      <div ref={bottomRef} />
    </div>
  )
}
