# Sahulat Data Pack - FemHack 2026 (synthetic data)

All records are synthetic and generated for the hackathon. No real people.

## clean/
| File | Rows | Use |
|---|---|---|
| customers.csv | 1200 | Customer profiles (Karachi areas) |
| services.csv | 17 | Service catalogue with PKR price ranges |
| providers.csv / providers.json | 180 | Service providers, areas served, ratings |
| bookings.csv | 8073 | Bookings Jan 2025 - Nov 2026 (seasonal peaks) |
| payments.csv | 5088 | Payments; is_flagged_fraud label (~1.2%) |
| reviews.csv | 2274 | Ratings + English/Roman Urdu comments |
| provider_availability.csv | 3166 | Slots 6-12 Dec 2026 for booking agents |
| customer_requests.xlsx | 40 | Support requests (Agentic Basic) |
| bookings_lookup.xlsx | ~60 | Booking lookup for order verification (Agentic Basic) |
| sahulat_policies_faq.md | - | Policy text for grounded answers (Agentic, AI&DS) |

## messy/
customers_messy.csv, bookings_messy.csv, payments_messy.csv contain planted issues:
duplicates, inconsistent area/city spelling and spacing, missing emails and prices,
mixed date formats, negative and extreme prices, lowercase statuses, orphan customer IDs,
'jazz cash' spelling, amounts stored as text ('1500 PKR').
Judges: the planted issues are listed here so you can check what was found.

## Keys
customers.customer_id -> bookings.customer_id; providers.provider_id -> bookings.provider_id;
services.service_id -> bookings.service_id, providers.service_id; bookings.booking_id -> payments.booking_id, reviews.booking_id.
