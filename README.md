# Price Prophet

![CI](https://github.com/kamletanushka-cloud/price-prophet/actions/workflows/ci.yml/badge.svg)

**Live:** https://price-prophet-mocha.vercel.app

What should this flat rent for? Pick a city, describe the flat, and Price Prophet prints an itemised rent estimate — like a receipt — with the total, a likely range, how each detail contributes, what would change the price, and the closest flats in the training set.

## Honest data note

The training dataset is **synthetic and labelled as such** throughout the site. It is generated in code, not scraped or collected from real listings, and estimates are not real market data.

## How it works

- Ridge regression implemented from scratch in `lib/ml.ts` — no ML libraries, no API keys, no env vars. The model trains in the browser.
- Live prediction from city, area, BHK, bathrooms, floor, building age, furnishing, metro distance, locality score and parking.
- Contribution breakdown, what-if deltas, and nearest synthetic flats.
- Saved estimates with notes, kept on your device and shown in Saved history.

## Design

Paper-white split hero, a dusk panel with an oversized drifting wordmark, an orange pill call to action, and the predictor set as a printed receipt: monospace, dashed rules, torn edges and a barcode. Motion is a short staggered rise and a receipt print-in, disabled for `prefers-reduced-motion`.

## Run locally

```bash
npm install
npm run dev
```

## Tests

```bash
npm test
```
## Cities

25 cities with a searchable selector: Mumbai, Delhi, Bengaluru, Hyderabad, Chennai, Pune, Kolkata, Ahmedabad, Jaipur, Lucknow, Indore, Bhopal, Nagpur, Surat, Kochi, Coimbatore, Chandigarh, Goa, Patna, Vadodara, Visakhapatnam, Mysuru, Guwahati, Bhubaneswar, and Dubai. Each city carries a synthetic premium in the same model; Dubai estimates are shown in AED at an assumed ₹24.5 = AED 1, clearly labelled as a synthetic conversion, not a live exchange rate.
