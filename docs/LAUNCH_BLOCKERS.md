# Public launch blockers

## 3 December 2026

**Local preview verified. Public deployment remains blocked.** The preview at http://127.0.0.1:8765/ loaded the models, detected the face in the bundled portrait, and returned all five metrics. The test used an isolated local database, completed in 128 seconds, and left the queue empty. The old Vercel test endpoint returned HTTP 502. [Local smoke report](../reports/launch-preview-check.json)

- The Python suite passed 180 tests and the camera suite passed 10 tests. The Python dependency audit and separate upstream-version checks for PyTorch and torchvision found no known findings. Bandit passed after the age checkpoint utility was switched to the restricted PyTorch loader. Compose validation and Caddy configuration validation also passed.
- A fresh Trivy scan found 9 high-severity and 0 critical findings in the configured Caddy image. The current upstream Caddy tag returned the same findings. The go-jose v3 advisory still has no published fix. The CPU release job will scan the proxy specified in Compose and run a real, offline scan inside the application image before it can pass. [Proxy scan](../reports/launch-pinned-proxy-audit.json) · [Upstream advisory](https://github.com/advisories/GHSA-mgcc-cww5-fp2q)
- Activation still needs the production domain and host, operator identity and privacy contact, approved privacy text, and acceptance on physical mobile and desktop cameras. Public accounts additionally require a tested backup and restore process.

## 6 November 2026 snapshot

The latest image is running locally at http://127.0.0.1:8765/. Website, process and inference probes pass. This is a verified local release candidate, not approval for a public production launch.

## Security promotion remains blocked

Pinned Trivy 0.76.2 scanned the final application image and updated Caddy image. No finding was suppressed. Application checkpoint tensor files were excluded from dependency discovery after the initial scan exceeded five minutes; OS and Python package manifests remained covered. The completed scan used a 15-minute deadline. This is an advisory audit, not a checkpoint integrity, malware or penetration test.

| Image | Critical | High | Medium | Low | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Application | 0 | 49 | 75 | 62 | 0 |
| HTTPS proxy | 0 | 1 | 2 | 0 | 3 |

These are package/advisory findings, not distinct proven exploitable paths. No patched version was listed by the scanner for the high findings on these installed package lines. The final application Python package scan reported zero findings. Detailed evidence is in `reports/container-audit-final.json`, `reports/proxy-container-audit-updated.json` and `reports/container-security-summary.json`.

The application findings include base utilities, ncurses, SQLite and zlib. The proxy finding concerns its embedded `go-jose/v3` dependency. The CPU release workflow deliberately fails while high/critical findings remain; it does not ignore unfixed findings or publish the images.

Further work requires a verified patched base/backport or a documented advisory-by-advisory reachability review. Do not substitute packages from an incompatible distribution or mark a package fixed by editing its version metadata. Upstream fixes can exist before a stable-distribution package is available: Debian currently lists the two flagged zlib issues as vulnerable in trixie and fixed in unstable, and links an upstream v1.4 fix. See [Debian CVE-2026-76844](https://security-tracker.debian.org/tracker/CVE-2026-76844) and [Debian CVE-2026-85091](https://security-tracker.debian.org/tracker/CVE-2026-85091). One scanner title mismatched the package description, reinforcing the need to check primary advisories instead of treating every displayed title as authoritative.

## Deployment information deferred by the owner

The public hostname, hosting target/access, operator identity and business/privacy contact have not been supplied. DNS, public HTTPS reachability, final policy text, monitoring notifications and host capacity cannot be verified locally. Store links are also deferred and remain honestly marked Coming soon.

## Real-device acceptance remains open

Actual self-hosted browser face detection/WASM passed under production-equivalent security policy with generated fixtures: empty and dark frames were blocked and the portrait face was detected. Physical camera permission flows, device-specific exposure/focus, orientation, capture/reset and representative mobile/desktop cameras still require real-device acceptance. Functional inference is not clinical accuracy or demographic fairness validation.

## Completed evidence

127 Python tests and 10 JavaScript tests passed; static checks have no medium/high findings. All seven public pages and explicit WebP MIME passed in the final image. Offline real inference passed as non-root with a read-only root, no network, all capabilities dropped and a 6 GiB limit; the generated face produced all five metrics in 46.2 seconds under simultaneous image-scan disk contention. Treat this as one operational sample, not a latency guarantee.

Application image: `sha256:eed1b7a9a9584098f4a898411106ffa06603ce7853d31270bfb98ce7d5eda55a`.

Proxy image: `sha256:78bd35025c7ba85961dd149ae670315129954e77abe2383ac47c89106b35ade9`.

The previous local containers are retained stopped; no public deployment occurred. A subsequent authorized dashboard pass adds account-owned history, comparisons and restricted administration in the working source and local preview, with persistent local storage. That source is newer than the image digest above and needs a fresh release build. Training contribution remains disabled. Public account launch additionally needs finalized account/privacy policy, protected backups with tested restoration/deletion handling, and review of the new authentication surface. See `DASHBOARDS.md`.
