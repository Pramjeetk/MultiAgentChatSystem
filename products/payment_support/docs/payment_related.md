# Payment Issue Resolution System — Ride Payments

## SYSTEM_PURPOSE

Resolve customer payment-related issues for rides. Supported issue types are listed below. Each issue type has its own resolution flow, keywords, and rules.

---

## ISSUE_TYPE: EXTRA_PAYMENT_ON_RIDE

### DESCRIPTION

Customer paid more than required for a ride and wants a refund.

### KEY_TERMS

extra payment, refund, ride payment issue, overpayment, extra cash, payment correction, paid more, overcharged, charged more, paid extra

### FLOW: EXTRA_PAYMENT_RESOLUTION

1. Show customer their recent rides and ask to confirm the affected ride.
2. Ask customer how much extra they paid.
3. Ask customer to upload proof of payment (screenshot, receipt, transaction record).
4. Validate proof and initiate refund to customer's account.

### RULES_AND_CONDITIONS

- Refund is processed only after proof submission.
- Ride must be confirmed by customer before proceeding.
- Online payment mode: refund is allowed.
- Cash payment mode: refund is not allowed.

### EXPECTED_OUTCOME

Customer receives refund for extra payment after verification and proof submission.

### Q&A

Q: I paid extra for my ride. What should I do?
A: I'll pull up your recent rides. Please select the one with the extra charge, then upload proof of payment and we'll process your refund.

Q: Do I need proof for getting a refund on extra payment?
A: Yes, a screenshot, receipt, or transaction record is required to process the refund.

Q: When will I receive my refund for extra payment?
A: After proof is validated, the refund is initiated and credited to your account within 2–3 business days.

---

## ISSUE_TYPE: CANCELLATION_FEE

### DESCRIPTION

Customer was charged a cancellation fee and wants it waived or refunded.

### KEY_TERMS

cancellation fee, cancellation charge, cancel fee, charged for cancellation, cancellation refund, wrongly cancelled, unfair cancellation, driver cancelled, cab cancelled

### FLOW: CANCELLATION_FEE_RESOLUTION

1. Show customer their recent rides and ask to confirm the affected ride.
2. Check who initiated the cancellation (driver or customer) based on ride records.
3. If cancelled by driver: waive the fee automatically and confirm refund.
4. If cancelled by customer: explain the cancellation policy and decline refund.

### RULES_AND_CONDITIONS

- If the driver cancelled the ride, the cancellation fee is waived and refunded.
- If the customer cancelled the ride, the fee is valid per the cancellation policy and no refund is issued.
- No proof upload is required; cancellation records are verified from ride data.

### EXPECTED_OUTCOME

Customer is either refunded the cancellation fee (driver-initiated) or informed of the policy (customer-initiated).

### Q&A

Q: I was charged a cancellation fee. Can I get a refund?
A: Let me check your recent ride. If the driver cancelled, the fee will be waived. If you cancelled, the standard cancellation policy applies.

Q: The driver cancelled but I was still charged. What do I do?
A: Select the affected ride and we will verify the cancellation records. If the driver cancelled, the fee will be refunded immediately.

Q: What is the cancellation policy?
A: If you cancel within 5 minutes of booking, there is no fee. After 5 minutes, a cancellation fee applies. If the driver cancels, no fee is charged to you.

---

## ISSUE_TYPE: TOLL_CHARGE

### DESCRIPTION

Customer was charged for a toll that they believe is incorrect or unexpected.

### KEY_TERMS

toll, toll charge, toll fee, highway charge, expressway charge, toll deducted, toll added, extra toll, unexpected toll

### FLOW: TOLL_CHARGE_RESOLUTION

1. Show customer their recent rides and ask to confirm the affected ride.
2. Ask customer to upload proof of the incorrect toll charge (screenshot of fare breakdown or receipt).
3. Validate the toll charge against the route taken.
4. If overcharged: initiate refund for the excess toll amount.
5. If charge is correct: explain the toll policy and close the case.

### RULES_AND_CONDITIONS

- Toll charges are collected by the driver at the toll booth and added to the fare.
- If the online payment receipt shows a toll amount different from the actual toll, a refund is applicable.
- Cash payment mode: toll overcharge refund is not supported digitally.
- Online payment mode: toll overcharge refund is processed to the original payment source.

### EXPECTED_OUTCOME

Customer is refunded for an incorrect toll charge or informed that the charge is accurate.

### Q&A

Q: I was charged for a toll I shouldn't have been. What do I do?
A: Select the affected ride and upload your fare breakdown screenshot. We'll verify and refund if the charge is incorrect.

Q: Are toll charges always added to the ride fare?
A: Tolls on the route are passed through to the customer as per the actual toll rate. They are added to the final fare.

Q: I paid cash but the toll seems wrong. Can I get a refund?
A: For cash payments, toll overcharge refunds are not supported digitally. Please contact driver support for cash-based disputes.

---

# =========================
# RETRIEVAL BOOSTERS
# =========================

extra payment refund ride
ride overpayment issue
paid extra cash ride refund
cancellation fee refund
driver cancelled ride fee
toll charge refund ride
unexpected toll on ride
ride payment correction system
upload proof for refund

---

# END OF DOCUMENT
