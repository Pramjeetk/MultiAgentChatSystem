import { useRef, useState } from 'react'
import { useApp } from '../AppContext'
import { addProduct } from '../api'

export default function AddProductForm() {
  const { dispatch, showToast } = useApp()
  const [submitting, setSubmitting] = useState(false)
  const [fileName, setFileName] = useState('')
  const formRef = useRef(null)

  async function handleSubmit(e) {
    e.preventDefault()
    if (submitting) return

    const form = formRef.current
    const formData = new FormData(form)

    setSubmitting(true)
    try {
      const product = await addProduct(formData)
      dispatch({ type: 'ADD_PRODUCT', product })
      showToast(`"${product.display_name}" added successfully!`, 'success')
      form.reset()
      setFileName('')
    } catch (err) {
      showToast(err.message, 'error')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="flex flex-col flex-1 overflow-y-auto px-4 py-6 scrollbar-hide">
      <h2 className="text-base font-semibold text-gray-800 mb-1">Add a Product</h2>
      <p className="text-xs text-gray-500 mb-5">
        Upload a Markdown file to create a new RAG agent.
      </p>

      <form ref={formRef} onSubmit={handleSubmit} className="flex flex-col gap-4">
        {/* Display title */}
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1" htmlFor="title">
            Product Title
          </label>
          <input
            id="title"
            name="title"
            type="text"
            required
            placeholder="e.g. PayZapp Wallet"
            className="w-full rounded-xl border border-gray-300 px-3 py-2.5 text-sm focus:outline-none focus:border-green-500"
          />
        </div>

        {/* Product ID */}
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1" htmlFor="product_id">
            Product ID <span className="text-gray-400">(slug)</span>
          </label>
          <input
            id="product_id"
            name="product_id"
            type="text"
            required
            pattern="^[a-z0-9][a-z0-9_-]*$"
            placeholder="e.g. payzapp"
            className="w-full rounded-xl border border-gray-300 px-3 py-2.5 text-sm focus:outline-none focus:border-green-500"
          />
          <p className="mt-1 text-xs text-gray-400">Lowercase letters, numbers, hyphens only.</p>
        </div>

        {/* Description */}
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1" htmlFor="description">
            Description
          </label>
          <textarea
            id="description"
            name="description"
            required
            rows={2}
            placeholder="One sentence about this product…"
            className="w-full rounded-xl border border-gray-300 px-3 py-2.5 text-sm resize-none focus:outline-none focus:border-green-500"
          />
        </div>

        {/* File upload */}
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1">
            Markdown File (.md)
          </label>
          <label
            htmlFor="file"
            className="flex flex-col items-center justify-center w-full h-24 rounded-xl border-2 border-dashed border-green-300 bg-green-50 cursor-pointer hover:border-green-500 transition-colors"
          >
            {fileName ? (
              <span className="text-xs text-green-700 font-medium px-2 text-center break-all">
                {fileName}
              </span>
            ) : (
              <>
                <svg
                  className="w-6 h-6 text-green-500 mb-1"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={1.5}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
                  />
                </svg>
                <span className="text-xs text-gray-500">Click to upload .md file</span>
              </>
            )}
            <input
              id="file"
              name="file"
              type="file"
              accept=".md"
              required
              className="hidden"
              onChange={(e) => setFileName(e.target.files[0]?.name || '')}
            />
          </label>
        </div>

        <button
          type="submit"
          disabled={submitting}
          className="w-full py-3 rounded-xl bg-green-600 hover:bg-green-700 disabled:bg-gray-300 text-white text-sm font-medium transition-colors"
        >
          {submitting ? 'Creating agent…' : 'Add Product'}
        </button>
      </form>
    </div>
  )
}
