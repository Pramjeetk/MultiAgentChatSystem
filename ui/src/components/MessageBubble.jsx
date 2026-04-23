export default function MessageBubble({ message, onSelectRide }) {
  const isUser = message.role === 'user'
  const messageType = message.message_type || 'text'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-2`}>
      <div
        className={`max-w-[85%] px-4 py-2.5 rounded-2xl text-sm leading-relaxed ${
          isUser
            ? 'bg-green-600 text-white rounded-br-sm'
            : 'bg-white border border-gray-200 text-gray-800 rounded-bl-sm shadow-sm'
        }`}
      >
        {/* Text content always shown */}
        <p className="whitespace-pre-line">{message.content}</p>

        {/* Ride list cards */}
        {messageType === 'ride_list' && message.data?.rides && (
          <div className="mt-3 flex flex-col gap-2">
            {message.data.rides.map((ride) => (
              <RideCard key={ride.ride_id} ride={ride} onSelect={onSelectRide} />
            ))}
          </div>
        )}

        {/* Refund success banner */}
        {messageType === 'refund_success' && (
          <div className="mt-2 flex items-center gap-1.5 text-green-700 font-medium text-xs bg-green-50 border border-green-200 rounded-lg px-3 py-2">
            <span className="text-base">✅</span> Refund initiated successfully
          </div>
        )}

        {/* Refund failure banner */}
        {messageType === 'refund_failure' && (
          <div className="mt-2 flex items-center gap-1.5 text-red-700 font-medium text-xs bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            <span className="text-base">❌</span> Refund not processed
          </div>
        )}

        {/* Complaint registered card */}
        {messageType === 'complaint_registered' && message.data?.complaint_id && (
          <div className="mt-3 bg-green-50 border border-green-200 rounded-xl p-3">
            <div className="flex items-center gap-1.5 text-green-700 font-semibold text-xs mb-2">
              <span className="text-base">✅</span> Complaint Registered
            </div>
            <div className="bg-white border border-green-100 rounded-lg px-3 py-2 text-center">
              <p className="text-[10px] text-gray-400 uppercase tracking-wider mb-0.5">Complaint ID</p>
              <p className="text-base font-bold text-gray-900 tracking-widest">{message.data.complaint_id}</p>
            </div>
          </div>
        )}

      </div>
    </div>
  )
}

function RideCard({ ride, onSelect }) {
  return (
    <div className="border border-gray-200 rounded-xl bg-gray-50 p-3 text-xs text-gray-700">
      <div className="flex items-start justify-between gap-2 mb-2">
        <div>
          <p className="font-semibold text-gray-900 text-sm">
            {ride.source} → {ride.destination}
          </p>
          <p className="text-gray-500 mt-0.5">Driver: {ride.driver_name}</p>
        </div>
        <span
          className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase tracking-wide ${
            ride.payment_mode === 'cash'
              ? 'bg-amber-100 text-amber-700'
              : 'bg-blue-100 text-blue-700'
          }`}
        >
          {ride.payment_mode}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-x-3 gap-y-1 mb-3 text-gray-600">
        <span>🚗 {ride.cab_license_plate}</span>
        <span>⏱ {ride.total_ride_time}</span>
        <span>💰 {ride.currency}{ride.payment_amount}</span>
      </div>

      {onSelect && (
        <button
          onClick={() => onSelect(ride.ride_id)}
          className="w-full py-1.5 rounded-lg bg-green-600 hover:bg-green-700 text-white text-xs font-medium transition-colors"
        >
          Select this ride
        </button>
      )}
    </div>
  )
}
