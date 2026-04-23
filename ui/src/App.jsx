import { AppProvider } from './AppContext'
import TabsContainer from './components/TabsContainer'
import Toast from './components/Toast'

export default function App() {
  return (
    <AppProvider>
      {/* Mobile-centered container */}
      <div className="bg-green-50 flex items-center justify-center" style={{ minHeight: '100dvh' }}>
        <div className="relative w-full max-w-sm flex flex-col bg-white shadow-xl overflow-hidden" style={{ height: '100dvh' }}>
          {/* Header */}
          <div className="shrink-0 bg-white border-b border-gray-200 px-4 py-3 flex items-center gap-3">
            <img
              src="/ola-logo.svg"
              alt="Ola"
              className="h-8 w-auto"
            />
            <div className="w-px h-6 bg-gray-200" />
            <div>
              <h1 className="text-gray-900 font-semibold text-sm leading-tight tracking-wide">OlaCare Support</h1>
              <p className="text-gray-400 text-xs">We're here to help</p>
            </div>
          </div>

          {/* Tabs + content */}
          <TabsContainer />

          {/* Toast overlay */}
          <Toast />
        </div>
      </div>
    </AppProvider>
  )
}
