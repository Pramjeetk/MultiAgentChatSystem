import { useApp } from '../AppContext'

export default function ProductChips() {
  const { state, dispatch } = useApp()
  const { products, loading } = state

  if (products.length === 0) {
    return (
      <div className="px-4 py-2 text-xs text-gray-400 border-t border-gray-100">
        No products available. Add one in the + tab.
      </div>
    )
  }

  const handleSelect = (name) => {
    dispatch({ type: 'SET_ACTIVE_PRODUCT', name })
    dispatch({
      type: 'ADD_MESSAGE',
      productName: name,
      message: { role: 'assistant', content: 'Please enter your query.' },
    })
  }

  return (
    <div className="flex flex-col gap-1.5 px-4 py-3 border-t border-gray-100 bg-white shrink-0">
      {products.map((p) => (
        <button
          key={p.product_name}
          onClick={() => handleSelect(p.product_name)}
          disabled={loading}
          className="w-full text-left px-4 py-2.5 rounded-xl text-sm font-medium border transition-colors bg-white text-green-700 border-green-300 hover:border-green-500 hover:bg-green-50 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {p.display_name}
        </button>
      ))}
    </div>
  )
}
