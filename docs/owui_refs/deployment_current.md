# Open WebUI and graph API deployment

## Source update pending deployment — 2026-10-29

- Repository source now generates a query-specific UMAP panel, attaches its actual global community summary, preserves the three example panels below, and serves that request image by an expiring token.
- The deployment observations below describe the 2026-10-28 static-map deployment; they do not confirm this new request-specific behavior is live.
- Deploy by restarting the Linux graph API from the updated repository and importing the updated `src/owui_filter.py` into the existing `raxiv_graphrag` Function; verify one image-enabled request before updating this deployment record.

## Current — 2026-10-28

- Open WebUI Function `raxiv_graphrag` remains active, model-specific, and configured for AGE with the community map enabled. Import source: `src/owui_filter.py`.
- The Function's standard API address is `http://192.168.3.122:8780`. The prior listener on that port was stale: its `/agent` schema omitted `include_community_map` and it had no `/community-map.png` route. It was replaced with the current repository API source on port 8780.
- Verified from the Open WebUI Docker container: `GET /health` returned HTTP 200 and `GET /community-map.png` returned HTTP 200, `image/png`, 4,621,966 bytes. Current OpenAPI includes `AgentRequest.include_community_map` and `/community-map.png`.
- Full image-enabled API retrieval passed for the reported query in 320.42 seconds: AGE backend, 20 evidence sections, map available/included, and a nonempty 8,207-character answer. Reka first stopped at 4,096 tokens; the filter's bounded provider retry excluded Reka and DeepInfra completed at 2,269 tokens.
- The browser at `192.168.3.18:8080` currently shows the sign-in page in the available browser session, so Open WebUI chat rendering on that host is still unverified. The API request above was submitted directly to the exact configured graph API endpoint.
- Graph API listener PID is recorded in `.tmp/arxiv_rag_api_owui_current.pid`; startup logs are `.tmp/arxiv_rag_api_owui_current.err.log` and `.tmp/arxiv_rag_api_owui_current.out.log`.

Prior deployment notes are preserved in [deployment history](deployment_2026-10-23.md).
