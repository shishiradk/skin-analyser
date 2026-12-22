# App promotion

The owner confirmed store links will be provided later. Current public state: **Coming soon**. No real store badges, QR download codes, release dates, published-app claims, waitlist collection or invented app/dashboard capabilities are included.

Placements:

- Home: a dedicated section after the scan-process explanation and before the privacy section. It links to app details and keeps the web scanner available.
- Scan: a small secondary prompt below completed results, not before consent or capture. App details open in a new tab so the current result is preserved.
- Footer: App / Coming soon on every client-facing page, linking to `/app`.
- `/app`: honest availability information, an explicitly labeled layout concept and a working browser-scan action.

When the owner supplies approved store listings, verify the destinations and publication status, update `APP_PROMO`/`APP` in `serve/pages.py`, update the footer/results status, and use the stores' approved badge assets according to their current brand rules. Add QR codes only once they can point to a real, verified destination. Do not claim saved history or dashboard functionality before it exists.

The local preview serves current working source; the earlier production image must be rebuilt before deployment.
