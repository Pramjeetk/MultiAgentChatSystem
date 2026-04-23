import { useApp } from '../AppContext'

export default function Toast() {
  const { state } = useApp()
  const { toast } = state

  if (!toast) return null

  const isError = toast.toastType === 'error'

  return (
    <div
      className={`absolute bottom-4 left-1/2 -translate-x-1/2 z-50 px-4 py-2.5 rounded-xl shadow-lg text-sm font-medium text-white max-w-[90%] text-center transition-all ${
        isError ? 'bg-red-500' : 'bg-green-600'
      }`}
    >
      {toast.message}
    </div>
  )
}
