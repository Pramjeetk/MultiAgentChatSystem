import { useApp } from '../AppContext'
import ProductChips from './ProductChips'
import ChatWindow from './ChatWindow'
import ChatInput from './ChatInput'

export default function ChatView() {
  const { state } = useApp()
  const { activeProduct, products } = state
  const activeProductObj = products.find((p) => p.product_name === activeProduct)

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Selected product badge — shown at top once a chip is picked */}
      {activeProduct && activeProductObj && (
        <div className="shrink-0 px-4 py-2.5 bg-green-50 border-b border-green-100 flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-green-500 inline-block" />
          <span className="text-sm font-medium text-green-800">
            {activeProductObj.display_name}
          </span>
        </div>
      )}

      {/* Chat messages */}
      <ChatWindow />

      {/* Home screen: chips above, divider, then text input */}
      {!activeProduct && <ProductChips />}
      {!activeProduct && (
        <div className="px-4 pt-1 shrink-0 flex items-center gap-3">
          <div className="flex-1 h-px bg-gray-200" />
          <span className="text-xs text-gray-400 shrink-0">or describe your issue</span>
          <div className="flex-1 h-px bg-gray-200" />
        </div>
      )}
      <ChatInput />
    </div>
  )
}
