# Client-facing website

The public site is now separate from the analysis workspace:

| Route | Purpose |
| --- | --- |
| `/` | Product introduction, dimensional editorial portrait, supported features, scan process and privacy story |
| `/scan` | Guided camera/upload, consent, queue progress and results |
| `/how-it-works` | Capture preparation, live guidance, analysis flow and appropriate interpretation |
| `/faq` | Practical answers about capture, results, processing, privacy and the current release |
| `/privacy` | Factual processing information; operator/hosting details remain awaiting the owner |
| `/terms` | Preview service terms and a separate privacy link |
| `/app` | Coming-soon status until official app store links are supplied |
| `/dashboard` | Optional customer account, saved score summaries, comparisons and privacy controls |
| `/admin` | Restricted aggregate service dashboard; server-granted admin role required |

Design direction confirmed by the owner in December 2026: the website looks like the phone app, with the same logo, green, light gray background, rounded cards and buttons. This replaces the earlier ivory and charcoal look. The colours are variables at the top of `serve/assets/site.css`. The site serves its own copies of Inter and Space Grotesk from `serve/assets/fonts/`, a generated editorial portrait clearly labeled as an illustration, and responsive navigation without a JavaScript menu dependency. No separate Limitations page is provided; necessary accuracy and medical disclosures remain in relevant explanations and results.

Customer and service dashboards are now implemented with session authentication, account-owned records, explicit saving, export and deletion. Legacy unauthenticated subject-history APIs remain disabled. See [dashboard implementation and operations](DASHBOARDS.md). Model-training contribution remains deferred.

The local preview mounts the working source and serves these changes. The earlier production image digest predates both this redesign and the live-camera additions; rebuild from current source before public deployment.

Verification: 118 Python tests and 10 JavaScript camera tests passed, including navigation, unique page structure, the UI-disabled mode, separate Home/Scan behavior, and the absence of a `/limitations` route. Interactive browser verification remains subject to the available browser tooling.
