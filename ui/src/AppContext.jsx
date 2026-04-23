import { createContext, useCallback, useContext, useEffect, useReducer } from 'react'
import { getProducts } from './api'

const AppContext = createContext(null)

const initialState = {
  products: [],
  // sessions: { [product_name]: { sessionId, messages: [] } }
  sessions: {},
  activeProduct: null,
  activeTab: 'chat',
  loading: false,
  toast: null, // { message, type: 'success' | 'error' }
  homeMessages: [], // messages shown on home screen before a product is selected
}

function reducer(state, action) {
  switch (action.type) {
    case 'SET_PRODUCTS':
      return { ...state, products: action.products }

    case 'ADD_PRODUCT': {
      const p = action.product
      return {
        ...state,
        products: [...state.products, p],
        activeProduct: p.product_name,
        activeTab: 'chat',
      }
    }

    case 'SET_ACTIVE_PRODUCT': {
      const name = action.name
      const sessions = state.sessions[name]
        ? state.sessions
        : {
            ...state.sessions,
            [name]: { sessionId: crypto.randomUUID(), messages: [] },
          }
      return { ...state, activeProduct: name, sessions }
    }

    case 'SET_ACTIVE_TAB':
      return { ...state, activeTab: action.tab }

    case 'ADD_MESSAGE': {
      const { productName, message } = action
      const existing = state.sessions[productName] || {
        sessionId: crypto.randomUUID(),
        messages: [],
      }
      return {
        ...state,
        sessions: {
          ...state.sessions,
          [productName]: {
            ...existing,
            messages: [
              ...existing.messages,
              { ...message, timestamp: new Date().toISOString() },
            ],
          },
        },
      }
    }

    case 'ADD_HOME_MESSAGE':
      return {
        ...state,
        homeMessages: [
          ...state.homeMessages,
          { ...action.message, timestamp: new Date().toISOString() },
        ],
      }

    case 'START_ROUTED_SESSION': {
      const { productName, sessionId, assistantMessage } = action
      // Move the home messages into the product session, append the assistant reply
      const existingHome = state.homeMessages
      return {
        ...state,
        activeProduct: productName,
        homeMessages: [],
        sessions: {
          ...state.sessions,
          [productName]: {
            sessionId,
            messages: [
              ...existingHome,
              { ...assistantMessage, timestamp: new Date().toISOString() },
            ],
          },
        },
      }
    }

    case 'END_SESSION': {
      const { productName } = action
      return {
        ...state,
        activeProduct: null,
        homeMessages: [],
        // Remove the ended session so a fresh chat starts next time
        sessions: Object.fromEntries(
          Object.entries(state.sessions).filter(([k]) => k !== productName)
        ),
      }
    }

    case 'SET_LOADING':
      return { ...state, loading: action.value }

    case 'SHOW_TOAST':
      return { ...state, toast: { message: action.message, toastType: action.toastType } }

    case 'CLEAR_TOAST':
      return { ...state, toast: null }

    default:
      return state
  }
}

export function AppProvider({ children }) {
  const [state, dispatch] = useReducer(reducer, initialState)

  // Load products on mount
  useEffect(() => {
    getProducts()
      .then((products) => dispatch({ type: 'SET_PRODUCTS', products }))
      .catch((err) =>
        dispatch({ type: 'SHOW_TOAST', message: err.message, toastType: 'error' })
      )
  }, [])

  const showToast = useCallback((message, toastType = 'success') => {
    dispatch({ type: 'SHOW_TOAST', message, toastType })
    setTimeout(() => dispatch({ type: 'CLEAR_TOAST' }), 3500)
  }, [])

  return (
    <AppContext.Provider value={{ state, dispatch, showToast }}>
      {children}
    </AppContext.Provider>
  )
}

export function useApp() {
  return useContext(AppContext)
}
