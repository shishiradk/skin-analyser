# Website launch review — 4 November 2026

This is the initial audit. See [current release status](RELEASE_STATUS.md) for completed follow-up work and the remaining activation requirements.

## Competitive research

Primary product pages reviewed via web search:

| Competitor | Positioning / experience | Our response |
| --- | --- | --- |
| [Perfect Corp.](https://www.perfectcorp.com/business/products/ai-skin-analysis) | Selfie and live-camera analysis; multiple visible concerns and recommendations | Keep upload and camera easy, explain each supported metric; do not imitate unsupported clinical claims |
| [Haut.AI](https://haut.ai/product/ai-skin-analysis) | Guided image capture, skin parameters, personalized product discovery | Add practical capture guidance and prominent quality feedback; avoid invented measures |
| [Skinive Face Scanner](https://skinive.com/face-scanner/) | Cosmetic facial scanning with a separate medical product | Explicitly distinguish cosmetic estimates from medical diagnosis |
| [The Face Report](https://thefacereport.com/tools/skin-analysis) | Visual skin maps and approachable interpretation | Make findings accessible and disclose uncertainty alongside results |

Vendor statements are marketing claims, not independently verified performance evidence. This review does not establish that our model accuracy exceeds theirs.

## Implemented

- Editorial landing page, responsive layout, clear action, capture guidance and FAQ.
- Consent required by the bundled UI before photo transmission; checked again on retries.
- JPEG/PNG allowlist based on decoded content; animation rejection; EXIF orientation correction.
- Bounded read from the parsed upload, preserving the 12 MiB image cap.
- Rate-limit identity ignores raw forwarding headers and arbitrary API keys; configured keys compared in constant time and hashed in log identities.
- Sanitized request IDs, no-store responses, framing protection, restrictive browser capabilities and script-hash CSP.
- Public subject-history creation/read/export/delete disabled by default. Existing trusted integrations must explicitly opt in.
- Browser API-key persistence reduced to tab session storage.
- Fixed score-history readiness ordering and serialized history completion against subject deletion.

## Launch blockers and remaining risks

1. **Deployment target is not established in this task.** Existing VPS compose disables the UI. Set UI_ENABLED=1 deliberately for the website, configure the real domain, HTTPS, exact browser origins, and a suitable anonymous or authenticated access model. Do not embed a privileged key in public JavaScript.
2. **Per-user ownership is absent.** Keep SUBJECT_HISTORY_ENABLED=0 for the public site. Enabling it is only appropriate behind a trusted backend that authenticates users and enforces ownership before forwarding requests. A shared API key is not user authorization.
3. **Edge limits remain necessary.** Multipart parsing occurs before endpoint validation and may buffer uploads to temporary disk. The bounded endpoint read does not replace the existing Caddy 13 MB body limit, request timeouts, and host disk/memory limits. Do not expose the API port directly.
4. **Trusted proxy configuration must match deployment.** Application code uses request.client after the ASGI server resolves trusted proxies. The VPS image trusts all peers and is safe only on the isolated proxy network described in compose; restrict trusted proxy addresses if the network topology changes.
5. **Privacy publication needs operator details.** Supply the controller identity/contact, hosting regions/providers, access-log retention, retention policy and appropriate privacy/terms review. Describe temporary multipart buffering accurately. No claim of legal compliance or clinical certification is made.
6. **Performance and model release validation are outstanding.** Verify all five checkpoints, face detection, representative skin tones and lighting, CPU latency under expected concurrency, memory headroom, graceful overload, monitoring and recovery on the actual host. Current API regression tests use a fake analyzer.
7. **Dependencies are not reproducibly locked.** Runtime requirements and Docker installs use broad ranges. Produce a compatible, scanned release lock and pin model/hub source revisions before public release; do not upgrade ML packages blindly.
8. **Browser visual QA could not run.** The in-app browser failed to attach to the local preview. Desktop/mobile layout and camera permission behavior still require real-browser checks.
9. **Anonymous scan IDs are bearer capabilities.** Keep them private. They are unguessable but not user-bound; temporary results are held in process. Avoid logging them at an external proxy if score-link confidentiality is required.

## Deployment validation

Run `python -m pytest tests/test_api.py tests/test_launch_security.py -q -p no:cacheprovider`, then the full suite. Build the deployment image and verify the homepage, security headers, readiness, model outputs, consent, unsupported images, oversize requests, abuse limits and queue-full recovery over HTTPS. Do not treat the static preview as an inference test.

## Verification result

Full suite: **101 passed**, one expected warning from the unknown crop-regime test. Python/JavaScript syntax and `git diff --check` passed. Browser visual QA and real-checkpoint load/performance checks remain outstanding.
