# Changelog

Auto-generated from commit subjects by [git-cliff](https://git-cliff.org/) on tag
push. Click any commit SHA below to see the full message body (why / how /
validation data) — those live in `git log`, not here. Don't hand-edit; the file
is regenerated on every tag.

**Versioning:** SemVer in `0.x` — treat any minor bump as potentially breaking
until `1.0`. Past CalVer tags (`v2026.05.09`, `v2026.05.10`) are preserved for
history; SemVer takes over from `v0.3.0` onward.

| CalVer tag | SemVer equivalent | Date |
|---|---|---|
| `v2026.05.09` | (≈ v0.1.0) | 2026-05-09 — first tagged release |
| `v2026.05.10` | (≈ v0.2.0) | 2026-05-10 — stack reorg + Gemma 4 INT8 PTH unblock |

---

## v0.13.0 — 2026-12-04


### ✨ Features

- Verify template identity, widen knob readers, fix sweep placement ([edb1295](https://github.com/noonghunna/club-3090/commit/edb1295036f3994ae5889d5aca689f81b3650cd5))
- feat(strata-maya): add the multi4 maya-s24 slug, the missing fourth edition ([a0fa1f1](https://github.com/noonghunna/club-3090/commit/a0fa1f19d8482f9c1063969dfbe4fe1cdd7ba592))
- feat(nanbeige4.3-33b): dual vLLM and SGLang slugs on our AutoRound INT4 ([e0b7b86](https://github.com/noonghunna/club-3090/commit/e0b7b86af910b96d00885c590e88ef6208b90efb))
- feat(strata-maya): DeepSeek dual slug measured on its own boots ([a3a89a0](https://github.com/noonghunna/club-3090/commit/a3a89a022e3d6c2e8ae8afd4b7afc1466c62ca53))
- feat(strata-maya): DeepSeek dual slug on the v1.1.28 image ([9f67cae](https://github.com/noonghunna/club-3090/commit/9f67caeb9859ce7880e3b5cd8733db7c85d5848f))
- feat(strata-maya): DeepSeek-V4.1-Flash dual slug, layer split + DSpark (draft) ([8e50ad6](https://github.com/noonghunna/club-3090/commit/8e50ad655aa623bd902428f4721f61d5aaaa4fa9))
- feat(strata-maya image): build DeepSeek's maya-ds4 beside the GLM engine ([e4def43](https://github.com/noonghunna/club-3090/commit/e4def43be9a0330788bd56c181c4677120cb1f50))
- feat(strata): move onto upstream's official image (Strata 0.2.1) ([f8c45dd](https://github.com/noonghunna/club-3090/commit/f8c45dd83b4713e9714e0bca92bf45dca8e98d8c))
- feat: send an engine's API key with our own requests (Strata 0.2+) ([61b4170](https://github.com/noonghunna/club-3090/commit/61b4170e324c7fd8846538d04b0449713eaf5218))
- feat(qwen3.8-flash-next): stock vLLM v0.31.0 compose for 2x CMP 170HX 64 GB ([52dffb2](https://github.com/noonghunna/club-3090/commit/52dffb2225cdb934ac57f7866ccb704091ab9fdf))
- feat(switch): hide slugs whose cards are too small from --list ([fc9cbcf](https://github.com/noonghunna/club-3090/commit/fc9cbcf28f9d7ef6af392e578e3fa5e04a2c11a2))
- feat(knobs): ENABLE_THINKING on 10 llama.cpp composes, SPEC_N on bucko ([dd8a4a5](https://github.com/noonghunna/club-3090/commit/dd8a4a501611e136feff486357c65f0643c6ff85))
- feat(maya): club-3090's standard launch settings for the Project Maya slugs ([72c01be](https://github.com/noonghunna/club-3090/commit/72c01be0747b3a1a76fc88175cc041887a212146))
- feat(catalog): prune removes what the local layer no longer uses ([172a001](https://github.com/noonghunna/club-3090/commit/172a001adbcbcccced22e5d9223cddb019b5a43d))
- feat(catalog): update edits more fields safely; add catalog.sh list ([668c440](https://github.com/noonghunna/club-3090/commit/668c440b66d64f2ba3fa8ea9582b6692774b4324))
- feat(catalog): update-weights and update-engine edit local profiles ([fc3020f](https://github.com/noonghunna/club-3090/commit/fc3020ff41641b9efbb9a1145c8305996b42b433))
- feat(catalog): unregister-engine removes a local engine ([6b0d604](https://github.com/noonghunna/club-3090/commit/6b0d6041fefc588e94f5a68eead5ea6683be21ec))
- feat(catalog): register-engine registers an engine on its own ([67aea32](https://github.com/noonghunna/club-3090/commit/67aea3265db9542d7a51d606b5aaba7764f8f46c))
- feat(catalog): register attaches a slug to a curated model ([022a248](https://github.com/noonghunna/club-3090/commit/022a2488b0689a3017c47ed7e2a9a3cfb7cdecf0))
- feat(templates): an Export check section, filled by export_pr ([e71374c](https://github.com/noonghunna/club-3090/commit/e71374c3c3cbd1c68e8f8bbe84abf94841db883c))
- feat(export-pr): export slugs on curated models and engines, with a PR body ([f05ac09](https://github.com/noonghunna/club-3090/commit/f05ac0983436d10151edec585f75caef80dc0a02))
- feat(catalog): one rules checker, advisory locally, blocking at export ([88cd134](https://github.com/noonghunna/club-3090/commit/88cd1348a1f48b78c4136ab04bdbad7ddd34f45a))
- feat(engines): classify an engine from its profile's type; add lineage ([4232091](https://github.com/noonghunna/club-3090/commit/423209157757b6d0ddf74bac499b05ad1f606e85))
- feat(qwen3.8-27b): SERVED_NAME renames the served model (#1627) ([#1627](https://github.com/noonghunna/club-3090/pull/1627) by @noonghunna)
- feat(launch-knobs): catalogue the effort-budget knobs for SGLang too ([1435939](https://github.com/noonghunna/club-3090/commit/143593995b9cf1d359b662755a5b1a617a30eecc))
- feat(quality): read the server's budget back, size the thinking cap ([3c4f7f8](https://github.com/noonghunna/club-3090/commit/3c4f7f80e12f18a3a36639f83bed859c91a7a03a))
- feat(quality-line): stamp the server reasoning budget ([338a1e9](https://github.com/noonghunna/club-3090/commit/338a1e9ff230f2625448e88c258fd80e2c4ab900))
- feat(sglang): set effort budgets to 4096 / 16384 / 32768 ([4bed40f](https://github.com/noonghunna/club-3090/commit/4bed40fd54a1cea4aaf9577c664244a3726c5a85))
- feat(sglang): wire effort thinking budgets into 25 Qwen3.8 composes ([c4f6ebb](https://github.com/noonghunna/club-3090/commit/c4f6ebb550eea5f2c9ecf510fc74a20f7d1d24b6))
- feat(sglang): effort thinking-budget hooks (patch C) ([ae30e72](https://github.com/noonghunna/club-3090/commit/ae30e724d29972e99608bb52001e318f46f5a7be))
- feat(probe): live effort-budget probe for vLLM + SGLang ([e47aa73](https://github.com/noonghunna/club-3090/commit/e47aa73e1846e2c722110d9b66edf6ac41277fa5))
- feat(launch-knobs): catalogue the four effort-budget knobs (vLLM) ([25c7fd6](https://github.com/noonghunna/club-3090/commit/25c7fd6b6c890be644e294aa24dd08297b4eff63))
- feat(vllm): wire the effort budget into 39 Qwen3.8/ThinkingCap composes ([83106d2](https://github.com/noonghunna/club-3090/commit/83106d2cedf3ba33191edd7ddf724d8ed53e2cc5))
- feat(vllm): effort-budget hook (B) and thinking-budget floor (D) patches ([6246d63](https://github.com/noonghunna/club-3090/commit/6246d630e9db04e285ddd852e95be540a66f8ca5))
- feat(thinking-budget): engine-neutral effort→budget module ([e9e4c4b](https://github.com/noonghunna/club-3090/commit/e9e4c4bf51e578ed8230fa04c954f8d0d5b867e6))
- feat(quality): default to the server's sampler; --pack-sampling is the baseline (#1594) ([#1594](https://github.com/noonghunna/club-3090/pull/1594) by @noonghunna)
- feat(engine): bump vllm-stable v0.30.0 -> v0.31.0 (maintenance; no patch drops) (#1570) ([#1570](https://github.com/noonghunna/club-3090/pull/1570) by @noonghunna)
- feat(engine): drop PrismML #189; fold the MTP slug onto stock llama-cpp-prism (#1569) ([#1569](https://github.com/noonghunna/club-3090/pull/1569) by @noonghunna)
- feat(engine): pin llama-cpp-local to llama.cpp v0.6.0 (b11429); drop MiMo's template patch (#1567) ([#1567](https://github.com/noonghunna/club-3090/pull/1567) by @noonghunna)
- feat(engine): bump both PrismML engines to prism-b10754-2459f68 (#1566) ([#1566](https://github.com/noonghunna/club-3090/pull/1566) by @noonghunna)
- feat(local): let local slugs attach to a core model (extends.d) (#1562) ([#1562](https://github.com/noonghunna/club-3090/pull/1562) by @noonghunna)
- feat(switch): hint drop_caches when the NVIDIA page pool holds RAM (#1560) ([#1560](https://github.com/noonghunna/club-3090/pull/1560) by @noonghunna)
- feat(exl3): opt-in pinned hugetlb expert arena + report its page state (#1542) (#1558) ([#1558](https://github.com/noonghunna/club-3090/pull/1558) by @noonghunna)
- feat(c3): catalog shows downloaded, runnable slugs by default (#1552) ([#1552](https://github.com/noonghunna/club-3090/pull/1552) by @noonghunna)
- feat(bench): BENCH_GPUS limits capture to the selected cards (#1546) ([#1546](https://github.com/noonghunna/club-3090/pull/1546) by @tjengbudi)
- feat(qwen3.8): add vllm/ and sgl/qwen38-27b-single-fast (auto-sized TP=1) (#1540) ([#1540](https://github.com/noonghunna/club-3090/pull/1540) by @noonghunna)
- feat(hardware): add a community-validated CMP 170HX (64 GB) profile (#1538) ([#1538](https://github.com/noonghunna/club-3090/pull/1538) by @noonghunna)
- feat(dsh-setup): point dsh at the gateway, and document dsh (#1534) ([#1534](https://github.com/noonghunna/club-3090/pull/1534) by @noonghunna)
- feat(quality-test): default the completion budgets and sandbox clocks (#1533) ([#1533](https://github.com/noonghunna/club-3090/pull/1533) by @noonghunna)


### 🎯 New models + serving paths

- compose: name the reference rig in the Strata Flash-Next RAM notes ([f4fc472](https://github.com/noonghunna/club-3090/commit/f4fc472f5ffbb78e8ee89fb8951a44b030fcfbf8))


### 🐛 Bug fixes

- fix(omp-club-live): apply GLM review findings — deferred move at agent_end, tick catch, honest docs ([2363449](https://github.com/noonghunna/club-3090/commit/2363449c877d481f8cae67d5dba535703919fe03))
- fix(probe): resolve the endpoint after the arg loop so --url outranks autodetect ([b1d7ae3](https://github.com/noonghunna/club-3090/commit/b1d7ae3585ef85f6362bd13fab779ee7c3118d45))
- fix(probe): concurrency-probe autodetects the running endpoint like its siblings ([7ab33a8](https://github.com/noonghunna/club-3090/commit/7ab33a85b1c9ce453282302e237bc80119eefba5))
- fix(gateway): never hand a saved key to a server that does not use it ([80ca689](https://github.com/noonghunna/club-3090/commit/80ca689c0b12baf5a3ca4aed6aa20c48ff39f3f9))
- fix(gateway): probe keyed engines with their container's key (#1794) ([02856e1](https://github.com/noonghunna/club-3090/commit/02856e1cf17d38517af27414bf506f39627d7d5e))
- fix(nanbeige4.3-33b): static vLLM sampler; knob coverage for the model ([5143699](https://github.com/noonghunna/club-3090/commit/5143699dffbf587c899227434758e0d4331e8367))
- fix(strata-maya ds4): default the CPU lane to half the CPUs (nproc / 2) ([ed287d9](https://github.com/noonghunna/club-3090/commit/ed287d93ca9b98275f2d205b1c79e28eef2ec50e))
- fix(strata-metrics): read Project Maya's DeepSeek engine (maya-ds4) ([b1ae95c](https://github.com/noonghunna/club-3090/commit/b1ae95c5e29893345c4a438af4681d4bbc29f721))
- fix(engine-config-reads): count a usage synopsis's bracketed options ([5a2a99e](https://github.com/noonghunna/club-3090/commit/5a2a99e2f0011fcde47aa77c04b2f9b6e1663657))
- fix(report): read Project Maya's engine log, not Strata's paths ([b68a5af](https://github.com/noonghunna/club-3090/commit/b68a5af9a54646a934c9e71ed4c8310ffebef041))
- fix(bench): skip empty role chunks when timing TTFT ([1de05c9](https://github.com/noonghunna/club-3090/commit/1de05c9bd661f9263ad642c60c2c861a4c9be8f2))
- fix(maya-image): install setup.py's packages from the release itself ([6bd6f2e](https://github.com/noonghunna/club-3090/commit/6bd6f2eaf61d4b1fb480fd372dcb9fdb5cc61a08))
- fix(flash-next): accept reasoning_effort minimal/max on the moe-cache slugs ([4c4197b](https://github.com/noonghunna/club-3090/commit/4c4197b6f82c5c86a61f26adff254fa25a1df541))
- fix(prism): correct the thinking-off advice in the effort comment ([22d1fb6](https://github.com/noonghunna/club-3090/commit/22d1fb65a21c409338c2b67691480131604e8032))
- fix(llama-cpp): accept reasoning_effort minimal/max on mainline Qwen3.8 ([b1611c5](https://github.com/noonghunna/club-3090/commit/b1611c5767f0ec3a4106f718485a7aac5b6569d6))
- fix(prism): map reasoning_effort high/max to xhigh instead of an HTTP 500 ([4e5186d](https://github.com/noonghunna/club-3090/commit/4e5186d3543c8b16f143b911d9e92d0d09995dcb))
- fix(c3): send the engine's API key; a keyed Strata read as unreachable ([db1cabc](https://github.com/noonghunna/club-3090/commit/db1cabc6da81204aba09270cef7edb0acb019c0d))
- fix: master's red entrypoint-env guard (a parse gap, and dead code) ([7819283](https://github.com/noonghunna/club-3090/commit/7819283cb7ab81d219e3d3315c37bc252c2575f3))
- fix(maya-image): build the engine under v1.1.16's name, maya ([7be55c3](https://github.com/noonghunna/club-3090/commit/7be55c3d9c03ed21e415d9d28d3243887cbe1f80))
- fix(kv-calc,c3): treat a supported_sm miss as incompatible-hw ([801a539](https://github.com/noonghunna/club-3090/commit/801a539cab7a92abbf4f9751e008e6e625411aa9))
- fix(preflight): drop the stale model names from the HF_TOKEN note ([b4ea9e5](https://github.com/noonghunna/club-3090/commit/b4ea9e55efa3d9b0c773b49f02a0d52a308d5717))
- fix(preflight): offer HyperQwen's base, keep shared drafters per model ([88557d9](https://github.com/noonghunna/club-3090/commit/88557d92a0d6982cf4cf6d9f0d47d18f9d25ee1f))
- fix(setup): route a >50 GB file through the download ladder ([a1bd260](https://github.com/noonghunna/club-3090/commit/a1bd2605f775f6fed549df98e6b33db4c2a8bd0d))
- fix(verify-stress): no VRAM-margin advisory on Strata / Project Maya ([84fff41](https://github.com/noonghunna/club-3090/commit/84fff41e52bbc62f2769e6e56cc47ca0e6da9fd0))
- fix(report): redact LAN and private IP addresses ([68c567c](https://github.com/noonghunna/club-3090/commit/68c567c14645a3f3c6936526a882f6be1ed3424f))
- fix(strata): drop the dead MAX_TOKENS setting; correct the settings docs ([7f81522](https://github.com/noonghunna/club-3090/commit/7f81522581951e8e0f27fb190c8b7ee873c312d7))
- fix(switch): stop teardown leaving Docker networks behind ([b1f0e54](https://github.com/noonghunna/club-3090/commit/b1f0e54c4c5e9ffcd372506d48561db799f6cc49))
- fix(profiles): PrismML MTP download list, stale prism/exl3 notes ([8ab5bac](https://github.com/noonghunna/club-3090/commit/8ab5bac0810c4355192ba14f950a91d60f843876))
- fix(catalog): register names a new model's slug with core's prefix ([1fe9b8a](https://github.com/noonghunna/club-3090/commit/1fe9b8a008b2b83f1507ef5503ee6da82437c362))
- fix(catalog): register writes the compose's KV default, and the engine dir ([cf89967](https://github.com/noonghunna/club-3090/commit/cf8996715f09fc88efb51e4e3b6091a12d35ccb2))
- fix(export-pr): refuse mounts into the local layer; record network runs ([beef76f](https://github.com/noonghunna/club-3090/commit/beef76f4c28b6f1119dc5c1bab90755bc8d2ab16))
- fix(catalog): pull-check every image; add the image-pin rule ([ad22204](https://github.com/noonghunna/club-3090/commit/ad222048715b5d9abf7fd415ce519aa8719d4eb6))
- fix(launch): keep a shell-set engine image over the profile pin (#1633) ([#1633](https://github.com/noonghunna/club-3090/pull/1633) by @noonghunna)
- fix(glm): pin unsloth GLM-5.3-Flash GGUFs + mmproj to the glm5next-format commit (#1602) ([#1602](https://github.com/noonghunna/club-3090/pull/1602) by @paulp83)
- fix(verify-stress): print colour codes, not literal \033 text (#1625) ([#1625](https://github.com/noonghunna/club-3090/pull/1625) by @noonghunna)
- fix(p2p-validate): measure bandwidth on the --gpus pair, not GPU0/GPU1 (#1624) ([#1624](https://github.com/noonghunna/club-3090/pull/1624) by @noonghunna)
- fix(gpu-select): keep newlines between UUIDs in the placement check (#1623) ([#1623](https://github.com/noonghunna/club-3090/pull/1623) by @noonghunna)
- fix(p2p-state): read CNS from the topo -p2p matrix, not its legend ([ae0cedb](https://github.com/noonghunna/club-3090/commit/ae0cedb7285e613c9dff62e47ab35391963ab04e))
- fix: stop grep -q SIGPIPE from turning found matches into misses ([b5576c1](https://github.com/noonghunna/club-3090/commit/b5576c14d93f027e203cad70a4a3f02d1f156436))
- fix(quality-test): read a llama.cpp server's reasoning budget back too (#1621) ([#1621](https://github.com/noonghunna/club-3090/pull/1621) by @noonghunna)
- fix(qwen3.8 llama.cpp): default reasoning budget 32768; it's overridable ([e312366](https://github.com/noonghunna/club-3090/commit/e312366699a0dc2d5f5453ac5ff369b3359708dc))
- fix(generate-compose): strip only an omitted template's own wiring (#1614) ([#1614](https://github.com/noonghunna/club-3090/pull/1614) by @noonghunna)
- fix(patches): list the 18 GLM composes glm53's template is wired into (#1613) ([#1613](https://github.com/noonghunna/club-3090/pull/1613) by @noonghunna)
- fix(patch-attribution): chat templates reach only composes that run them (#1612) ([#1612](https://github.com/noonghunna/club-3090/pull/1612) by @noonghunna)
- fix(patch-attribution): reaches() no longer says "wired" for unwired patches (#1610) ([#1610](https://github.com/noonghunna/club-3090/pull/1610) by @noonghunna)
- fix(qwen3.8): initialise LM_ONLY_ARGS before the vision case (#1608) ([#1608](https://github.com/noonghunna/club-3090/pull/1608) by @noonghunna)
- fix(vllm): no default budget for sampled top-k-off rows (vllm#58231) ([f9a7eee](https://github.com/noonghunna/club-3090/commit/f9a7eeecf4ceaed3fa6e0ceb3365b9fe66517d89))
- fix(thinking-budget): SGLang budget via strict thinking + custom_params ([0e10dea](https://github.com/noonghunna/club-3090/commit/0e10dea5f504e2fdbb91e347ea6019b834ac5381))
- fix(thinking-budget): readback-budget --effort none reports no budget ([9812d8c](https://github.com/noonghunna/club-3090/commit/9812d8cca00372eebd5232fc3746ccee0ef86de3))
- fix(preflight): URL= no longer ends quality-test.sh silently (#1596) ([#1596](https://github.com/noonghunna/club-3090/pull/1596) by @noonghunna)
- fix(report,spec-sweep): pick the container that serves URL (#1593) ([#1593](https://github.com/noonghunna/club-3090/pull/1593) by @noonghunna)
- fix(concurrency-probe): don't put this rig's GPUs on a remote endpoint's card (#1592) ([#1592](https://github.com/noonghunna/club-3090/pull/1592) by @noonghunna)
- fix(quality): stamp the thinking sampler benchlocal recorded (#1589) ([#1589](https://github.com/noonghunna/club-3090/pull/1589) by @noonghunna)
- fix(concurrency-probe): pick the container that serves the URL (#1588) ([#1588](https://github.com/noonghunna/club-3090/pull/1588) by @noonghunna)
- fix(preflight): autodetect binds only the container that serves the endpoint (#1587) ([#1587](https://github.com/noonghunna/club-3090/pull/1587) by @noonghunna)
- fix(tests): trust-pipeline reads only schema-1 .pull-captures (#1586) ([#1586](https://github.com/noonghunna/club-3090/pull/1586) by @noonghunna)
- fix(quality): stamp the sampler on every Quality: line (#1583) ([#1583](https://github.com/noonghunna/club-3090/pull/1583) by @noonghunna)
- fix(tests): stop stub servers leaking past their tests (#1582) ([#1582](https://github.com/noonghunna/club-3090/pull/1582) by @noonghunna)
- fix(quality-test): say why hermes can't reach the endpoint (#1581) ([#1581](https://github.com/noonghunna/club-3090/pull/1581) by @noonghunna)
- fix(rebench): read SGLang slots over --url; flag N=1-only runs (#1580) ([#1580](https://github.com/noonghunna/club-3090/pull/1580) by @noonghunna)
- fix(quality-test): read vLLM's boot log when the parser isn't in the container argv (#1573) ([#1573](https://github.com/noonghunna/club-3090/pull/1573) by @noonghunna)
- fix(report): attribute each GPU's VRAM to the process that holds it (#1537) (#1571) ([#1571](https://github.com/noonghunna/club-3090/pull/1571) by @noonghunna)
- fix(test): check folded `command:` strings in test-compose-flags-accepted (#1568) ([#1568](https://github.com/noonghunna/club-3090/pull/1568) by @noonghunna)
- fix(test): stub nvidia-smi in the spec-toggle gate so it is hermetic (#1565) ([#1565](https://github.com/noonghunna/club-3090/pull/1565) by @noonghunna)
- fix(catalog): register --dry-run no longer writes the engine profile (#1564) ([#1564](https://github.com/noonghunna/club-3090/pull/1564) by @noonghunna)
- fix(preflight): defaulted MODEL_DIR volumes and commented paths (#1563) ([#1563](https://github.com/noonghunna/club-3090/pull/1563) by @noonghunna)
- fix(concurrency-probe): served context from the engine, not a flag grep (#1537) (#1557) ([#1557](https://github.com/noonghunna/club-3090/pull/1557) by @noonghunna)
- fix(concurrency-probe): card's KV pool, slot source and SGLang knob names (#1537) (#1556) ([#1556](https://github.com/noonghunna/club-3090/pull/1556) by @noonghunna)
- fix(concurrency-probe): card names the right container, GPUs and drafter (#1537) (#1555) ([#1555](https://github.com/noonghunna/club-3090/pull/1555) by @noonghunna)
- fix(c3): hide needs-more-GPUs slugs from the first second, not after ~20 s (#1553) ([#1553](https://github.com/noonghunna/club-3090/pull/1553) by @noonghunna)
- fix(report): compare the recipe as the launcher starts it on this host (#1550) ([#1550](https://github.com/noonghunna/club-3090/pull/1550) by @noonghunna)
- fix(bench): pool lines below verbosity 4 are not "0 pools" (#1549) ([#1549](https://github.com/noonghunna/club-3090/pull/1549) by @noonghunna)
- fix(switch): honour CLUB3090_GPU on every single-card slug, --force too (#1541) ([#1541](https://github.com/noonghunna/club-3090/pull/1541) by @noonghunna)
- fix(gateway): name tabbyAPI routes from the loaded model, not the model directory (#1524) ([#1524](https://github.com/noonghunna/club-3090/pull/1524) by @paulp83)
- fix(omp-setup): make omp's thinking "off" reach the engine; document sampling (#1532) ([#1532](https://github.com/noonghunna/club-3090/pull/1532) by @noonghunna)
- fix(report): stop reporting clean (code 0) exits as failed boots (#1530) ([#1530](https://github.com/noonghunna/club-3090/pull/1530) by @noonghunna)
- fix(switch): sync the gateway once the server answers when switch.sh didn't wait (#1522) (#1528) ([#1528](https://github.com/noonghunna/club-3090/pull/1528) by @noonghunna)
- fix(gateway): bridge Responses calls to chat completions on engines without /v1/responses (#1520) (#1521) ([#1521](https://github.com/noonghunna/club-3090/pull/1521) by @paulp83)
- fix(launch): lower the memory fraction only for unified-memory cards (#1516) (#1519) ([#1519](https://github.com/noonghunna/club-3090/pull/1519) by @noonghunna)
- fix(switch): split the comma-joined config_files label on teardown (#1515) (#1518) ([#1518](https://github.com/noonghunna/club-3090/pull/1518) by @noonghunna)
- fix(scripts): detect a git checkout with -e .git, not -d (worktrees) (#1517) ([#1517](https://github.com/noonghunna/club-3090/pull/1517) by @noonghunna)
- fix(report): strip terminal colour codes from the report (#1427) (#1514) ([#1514](https://github.com/noonghunna/club-3090/pull/1514) by @noonghunna)
- fix(c3): download progress counts each artifact's own files, once (#1508) (#1512) ([#1512](https://github.com/noonghunna/club-3090/pull/1512) by @noonghunna)
- fix(p2p-validate): time the peer copy with both GPUs awake (#1507) (#1511) ([#1511](https://github.com/noonghunna/club-3090/pull/1511) by @noonghunna)
- fix(concurrency-probe): sweep survives a skipped cell; VRAM per container (#1502) (#1510) ([#1510](https://github.com/noonghunna/club-3090/pull/1510) by @noonghunna)
- fix(kv-offload): refuse a vLLM RAM tier the host /dev/shm can't hold (#1503) (#1509) ([#1509](https://github.com/noonghunna/club-3090/pull/1509) by @noonghunna)


### 📊 Benchmarks + cross-rig data

- bench: count decode at depth only at the forced length ([171d777](https://github.com/noonghunna/club-3090/commit/171d77734bd75444d6d947d3723efb47bde8efce))
- bench: report bf16 KV for QEngine's Inkling engine ([e7792ee](https://github.com/noonghunna/club-3090/commit/e7792eeb60dcc7a9c768a69ff8320a03f9bd96b5))
- bench: read maya-hy4's CPU-lane line as CPU offload ([056ea57](https://github.com/noonghunna/club-3090/commit/056ea573be10d133bcbc03e2c574b013518e26e5))
- bench: measure the serving process's cards when BENCH_GPUS is unset ([ada8398](https://github.com/noonghunna/club-3090/commit/ada83986b80aedde108fc849bc0dedbe3755918d))
- bench: an error chunk in the stream fails the run; a 422 is not a context overflow ([61f6a78](https://github.com/noonghunna/club-3090/commit/61f6a7800cd3550a44de45a5c69959580b7cfaa3))
- bench: drop ignore_eos for the run when the server refuses it ([34f65bb](https://github.com/noonghunna/club-3090/commit/34f65bbffdc14fd06cbf3c81e5bf07e152be87d3))
- bench: count QEngine's host-backed experts once per card (#1942) ([9211242](https://github.com/noonghunna/club-3090/commit/9211242fceb78f3eb0c8ecf36d18aac95a5cb7f2))
- bench: adopt a host process only if it owns URL's port ([4effce9](https://github.com/noonghunna/club-3090/commit/4effce9f58d9ca7da46b748babcd980c8fac4dfd))
- bench: cross-check decode per shape over the same requests ([8156370](https://github.com/noonghunna/club-3090/commit/81563700235a32dc994421c3fa411407ef93f6e2))
- bench: judge the swap check by swap-ins during the run ([34dc893](https://github.com/noonghunna/club-3090/commit/34dc893445f4d984d2872740867b739605f323c1))


### 📝 Documentation

- docs(vllm): point the quick recipe at the README's Quick start ([d707748](https://github.com/noonghunna/club-3090/commit/d707748e3bedac475de953113a271b0f89e05994))
- docs: tidy three cleanup rewordings ([79c3d58](https://github.com/noonghunna/club-3090/commit/79c3d585cb1285bb6febe2d436d407a22ab08967))
- docs: refresh stale comments in composes, scripts and guides ([5a6939a](https://github.com/noonghunna/club-3090/commit/5a6939a00711630f2238d0a2eb69c2e5210dc87a))
- docs: fix the 14 BENCHMARKS rows the row linter rejects ([87d3951](https://github.com/noonghunna/club-3090/commit/87d39517d7f121e37d26fd5b5cee804272bee5da))
- docs: say what each onboarding gate's check actually enforces ([f0d40ed](https://github.com/noonghunna/club-3090/commit/f0d40ed9c14477de1b4224970c3ef730d0663513))
- docs: qualify the vLLM flag gate by snapshot mode, link the checks ([f4238fa](https://github.com/noonghunna/club-3090/commit/f4238fa8d8775581faf099b3eb322e86b6a1a5ee))
- docs: drop the per-model CHANGELOG requirement for new models ([68823bf](https://github.com/noonghunna/club-3090/commit/68823bf1be60e147060dccedf279be27e091f1f4))
- docs: add per-engine onboarding gate tables to ADDING_MODELS ([3f1ed1d](https://github.com/noonghunna/club-3090/commit/3f1ed1d91ce3030b1558c0a120193ed5c318e14c))
- docs: replace KERNEL_MATRIX with a symptom-driven tuning playbook ([cfcf28f](https://github.com/noonghunna/club-3090/commit/cfcf28fdf78e1c51592b7c6a28924d4f75bf950a))
- docs: send future bump notes to docs/engines/changelogs ([49fd2e7](https://github.com/noonghunna/club-3090/commit/49fd2e74c63e36ba4465760d3007add1d2ad5e5f))
- docs: move QEngine and Maya release notes to engines/changelogs ([bece0a8](https://github.com/noonghunna/club-3090/commit/bece0a863bf660554e3ce76d6e1eee93bc235b10))
- docs: document drift_guard.probe and needs_gpu in PATCH_POLICY ([5d1a43c](https://github.com/noonghunna/club-3090/commit/5d1a43c0fea149bcbbc8aa57cf2451360b75727e))
- docs: ADDING_ENGINES says guards pick composes by engine kind ([ad1e66d](https://github.com/noonghunna/club-3090/commit/ad1e66dafc84e3c4e6bdb72e1773a0745a865efe))
- docs: say which composes take the pin and that check 5 needs no jinja2 ([3de8753](https://github.com/noonghunna/club-3090/commit/3de8753ab4e5cf52979f4312e2c101411a765f1b))
- docs: CI's per-job lists; the rig runs the network and rig tiers ([aaf2fc1](https://github.com/noonghunna/club-3090/commit/aaf2fc13b7fc083954df1bdf4a235003db84615e))
- docs: what CI runs, and the rig-side test lane it can't cover ([6a8a7bb](https://github.com/noonghunna/club-3090/commit/6a8a7bb5d8e91e4dd023fcd6ee2b2f61b98c0c4d))
- docs: describe engine warning surfacing and the disk-only list ([045436e](https://github.com/noonghunna/club-3090/commit/045436e09647721936cf636104bee52c86eaa0e4))
- docs: keep the native-KV-offload row live; fix four references ([16cf38e](https://github.com/noonghunna/club-3090/commit/16cf38ec22fb994cc6d0b040e311d84cbe357209))
- docs: list INCIDENTS.md in the docs index ([59b1ca2](https://github.com/noonghunna/club-3090/commit/59b1ca28aced818addf38d6aad7555eb835e9573))
- docs: move AGENTS.md's test-script reference to QUALITY_TEST.md ([5bc4663](https://github.com/noonghunna/club-3090/commit/5bc4663b1f260de297702505f540c9b34b610bab))
- docs: move test-running detail to CONTRIBUTING.md; add INCIDENTS.md ([f721683](https://github.com/noonghunna/club-3090/commit/f721683f18cf424fad0658633cde02e6acd360d3))
- docs: move AGENTS.md's compose reference to ADDING_MODELS.md ([e46b085](https://github.com/noonghunna/club-3090/commit/e46b08599a148aab5ccc02e0989945fcfc303757))
- docs: move AGENTS.md's engine-pinning detail to ADDING_ENGINES.md ([e29a602](https://github.com/noonghunna/club-3090/commit/e29a602e2548796c1c95b4493221b09fe10919b0))
- docs: drop AGENTS.md's dead "flakes under GPU load" link ([0d2d2fd](https://github.com/noonghunna/club-3090/commit/0d2d2fdc50324c343335a8badeb62f98def4a661))
- docs: repoint AGENTS.md at ADDING_MODELS' compose contract ([64935a2](https://github.com/noonghunna/club-3090/commit/64935a26207797103cc7c81efc228240b1e97d29))
- docs: move 38 closed UPSTREAM.md rows to UPSTREAM_ARCHIVE.md ([c655989](https://github.com/noonghunna/club-3090/commit/c655989f5ab58bd833f0507ead53049dd8266ed2))
- docs: point the remaining test-loop mentions at run-tests.sh ([cb3f35b](https://github.com/noonghunna/club-3090/commit/cb3f35b0a27d927678f3733e20af999ef9a6c036))
- docs: say Tier 0 skips docs-only diffs, as --changed does ([61f9863](https://github.com/noonghunna/club-3090/commit/61f98639b27b9c08adfba42f0567d5e77bb479a5))
- docs: point Tier 0 and the c3 suite at run-tests.sh ([72971db](https://github.com/noonghunna/club-3090/commit/72971db284b9ae1dfcc129d396cba0c51dc87213))
- docs: PCIE_P2P.md states the rig's opt-out the same way ([df6f2e4](https://github.com/noonghunna/club-3090/commit/df6f2e44015cf1819fc6ea87a44f05709b708c80))
- docs: say the rig's all-reduce opt-out is the maintainer's choice ([0a557a8](https://github.com/noonghunna/club-3090/commit/0a557a8e842bfef07836d210997a3c7a840b225a))
- docs: bring the user-facing NVLink lines in line with detect_nvlink.sh ([6523476](https://github.com/noonghunna/club-3090/commit/6523476469932b7387fe27b0e5b25c0020a3daa1))
- docs: say the boot decides custom all-reduce, not the compose ([83f745f](https://github.com/noonghunna/club-3090/commit/83f745fa0e4a6dbe0f6ed5d5c292dfc0de7f2be7))
- docs: drop the runbook's engine-pin-bump.sh stopgap ([0e609be](https://github.com/noonghunna/club-3090/commit/0e609be26762d21df6acb858e049ec5a0a14caec))
- docs: point runbook steps 0 and 7 at commands that list real pins ([22ed215](https://github.com/noonghunna/club-3090/commit/22ed2150adcda18d95199c4e25c2f1965270d01e))
- docs: keep the vllm-inkling bump to one slug, --help intact ([462e8e5](https://github.com/noonghunna/club-3090/commit/462e8e50236603d843ece1cde4ccc28a0b9ea7cf))
- docs: fix HYPERQWEN.md's pin and ADDING_MODELS' Caveats rule ([a978a9d](https://github.com/noonghunna/club-3090/commit/a978a9d5d0c89c3fbca74569b99c19c726724f5a))
- docs: finish moving pin-bump instructions to the one-slug rule ([511af7a](https://github.com/noonghunna/club-3090/commit/511af7a2a4fc4e51afd18f0cc2152b2815141bb7))
- docs: add 🐣 Incubating to the PR template's Status enum ([dcbbfac](https://github.com/noonghunna/club-3090/commit/dcbbfac650cc77d797df2588dd94caa40492d88a))
- docs: carry the one-slug bump rule to the engine pages ([6c36fbc](https://github.com/noonghunna/club-3090/commit/6c36fbc3e59722a0305f5d6bf9840f710f820cac))
- docs: point CONTRIBUTING's new-model line at ADDING_MODELS.md ([792b9cb](https://github.com/noonghunna/club-3090/commit/792b9cb8d9a2017cf0561588900d6ac8de15c80e))
- docs: write the one-slug pin-bump rule into the runbook ([8ef1bb8](https://github.com/noonghunna/club-3090/commit/8ef1bb8ff23d3be99a1e57e28d0ed433e6bb5424))
- docs: describe the tracked compose lifecycle and the full Status enum ([3409daf](https://github.com/noonghunna/club-3090/commit/3409daf0ea1a9038e93e4500303c85e24eeafca1))
- docs: correct the effort layer table and scope the clamp claims ([f49d4d2](https://github.com/noonghunna/club-3090/commit/f49d4d25e60103af672636d91375bffc8ba975b7))
- Document how reasoning effort is decided on the wire ([4f9360c](https://github.com/noonghunna/club-3090/commit/4f9360c5a9ccaac2e669f1a695bd41839723f739))
- Document vllm-inkling and add the Inkling-2-Mini bench rows ([b9376b3](https://github.com/noonghunna/club-3090/commit/b9376b308dcb40250718e572d3131029413b24d4))
- STRATA_MAYA.md: the Hy4-Flash section; scope GLM-only claims to GLM ([daca2b7](https://github.com/noonghunna/club-3090/commit/daca2b78f7a8706763879f3cf0b2a48f28460980))
- QENGINE.md: the 4-bit KV ladder misses are five draws, not a ceiling ([f81b069](https://github.com/noonghunna/club-3090/commit/f81b069f4a24c3417e02ddc6b90417b9362fa00a))
- docs: vLLM v0.34.0 — humming W4A8, KV sizing flag, arch rows ([5e28f6a](https://github.com/noonghunna/club-3090/commit/5e28f6a6a7aeff88bca3d556360948ae0ad41855))
- docs(upstream): track bpx03/QEngine#28 — the archive huge-page knobs (QE_ARCHIVE_THP, FLASH_ARCHIVE_THP) are undocumented while FLASH_PIN_THP is ([d196e27](https://github.com/noonghunna/club-3090/commit/d196e27cd489a717297a686c6a0d257562b38e0c))
- docs: regenerate ENGINE_FLAGS.md against current pins (2026-11-16) ([a7b0510](https://github.com/noonghunna/club-3090/commit/a7b0510e282a99845bc891ff5784d2e2a1d11d00))
- QENGINE.md: 4-bit KV costs the far end of a long window ([acc6e03](https://github.com/noonghunna/club-3090/commit/acc6e03afe7482ffb55c68397546b51a80d43d18))
- docs(strata-maya): correct DeepSeek context and pass-through lines ([708e59c](https://github.com/noonghunna/club-3090/commit/708e59c696f950bbded28c5fff0dfcc6aae58461))
- docs: take out the #1966 QEngine 1.3.5 results, withdrawn by their author ([e19bdae](https://github.com/noonghunna/club-3090/commit/e19bdae1e1c47af4e5c7274dcbdd581fd3d8f8f1))
- docs: re-check Strata's PLE pin-point headers at every Strata bump ([3d6ac59](https://github.com/noonghunna/club-3090/commit/3d6ac59814264b5ab34c8f77f7cb37f9d6ce56e7))
- docs(qengine): QE_P2P row gains the 3090 results and #19 ([ae8efb5](https://github.com/noonghunna/club-3090/commit/ae8efb56a32a13fade9177320ac70bd06927ef15))
- docs: the live alias bullet states what a stale render and a real `live` slug do ([e267ad9](https://github.com/noonghunna/club-3090/commit/e267ad90d7ecc8ddae2c574ef362eb52f27e7a48))
- docs(omp-club-live): enabledModels must allow club-live/* or the role falls back ([8ec0cd6](https://github.com/noonghunna/club-3090/commit/8ec0cd6728a2f5e6a73f694e152c3463c2b87318))
- docs: QENGINE.md, where the 27B's encoder lives, and sm_120 results ([7d5544f](https://github.com/noonghunna/club-3090/commit/7d5544fcf64f331889771b56752b135c0450cfae))
- docs: UPSTREAM device_id row, drop gemma-31b-dual and the v0.25.1 claim ([b91c821](https://github.com/noonghunna/club-3090/commit/b91c82101a94cc13910a0a4eb74a73c65ce28caf))
- docs: PODS.md known incompatibility, add the vllm-gemma4-unified slugs ([7626d4d](https://github.com/noonghunna/club-3090/commit/7626d4db16823a1dfc91c6c4f64b4999796bfb79))
- docs: engines README, QEngine row lists both slugs' statuses ([7603fe9](https://github.com/noonghunna/club-3090/commit/7603fe9b7f9d331a1957ec8c1102245f6c0296fd))
- docs: QENGINE.md header, sm_120 images and the 27B's status ([f8732f6](https://github.com/noonghunna/club-3090/commit/f8732f6961ce10081429c7746a28dc62d49b338e))
- docs: c3 manages several models now (#1939) ([69ca046](https://github.com/noonghunna/club-3090/commit/69ca0469de68ffa145143eb679320d11761c2d0d))
- docs: PODS.md — current examples, pods next to a switch.sh model, c3 caveat ([9965494](https://github.com/noonghunna/club-3090/commit/99654947629dcee7037f8aad99e705d5b3cfe84b))
- docs: SGLang pin notes — glm5_next/qwen4_exp ship since v0.5.20 ([d2cd4cc](https://github.com/noonghunna/club-3090/commit/d2cd4ccc165fb18f644d677a9781d3695a46921c))
- Document the engine-declared output ceiling; test the real probe ([e16b6fe](https://github.com/noonghunna/club-3090/commit/e16b6feae0bc69c00b7f7227c6f728322a28a1be))
- docs(upstream): QEngine#5 idle CPU, QEngine#6 n-gram page cache; #4 accepted ([5768ca6](https://github.com/noonghunna/club-3090/commit/5768ca6f795339609db4a5a88ff9691dc9ab3878))
- docs: eddie's 1.3.3.1 ce + 4-slot Flash-Next row, FLASH_PAR slow-link note ([26e37e9](https://github.com/noonghunna/club-3090/commit/26e37e90b0aad96a290cfc17ce5f1afec3ac70d6))
- STRATA.md: host RAM for IQ3_S is ~93 GB, as the composes say ([eb86a8e](https://github.com/noonghunna/club-3090/commit/eb86a8e20dbd8a65497d78c962e793baab925887))
- docs: a mismatched saved key renders no route, not EMPTY ([e744ea6](https://github.com/noonghunna/club-3090/commit/e744ea6879520d145a096ece5a26b85d22378557))
- docs(upstream): correct Strata#4082 scope, note it persists in v0.2.6 ([5d6010b](https://github.com/noonghunna/club-3090/commit/5d6010b46407a4ef0ff36aba555a20ec6e3c837f))
- docs(upstream): track Niko1221/Strata#4082 (image build misses tools/dsv41) ([ff33d4f](https://github.com/noonghunna/club-3090/commit/ff33d4fb5be0b17376f0cbdaf3486cff7cfffe98))
- docs(benchmarks): bench the Prism MTP slug on prism-b10822-bf8c069 ([4e9865a](https://github.com/noonghunna/club-3090/commit/4e9865afb47f728d95607dd17ca628dfbe8b779b))
- docs(benchmarks): date the 5090 row's b10776 pin label ([88fb45d](https://github.com/noonghunna/club-3090/commit/88fb45db703966d6a46e89784505d5ac7c78ab39))
- docs(benchmarks): bench the Prism MTP slug on prism-b10819-909f0ca ([691b18b](https://github.com/noonghunna/club-3090/commit/691b18b713ed6783ea9f17e575140f5545db0aad))
- docs: one bump rule for Strata and Project Maya, in the runbook ([7eb85ef](https://github.com/noonghunna/club-3090/commit/7eb85ef52d660c0c99406c4f3767c45c6ee4cdca))
- docs(hyperqwen): say which knobs switch.sh --set applies ([565f75b](https://github.com/noonghunna/club-3090/commit/565f75bde035df7eef6310a1c6becfbabc3a5e3d))
- docs(compose): fix stale effort and thinking defaults in Qwen3.8 comments ([d33d61e](https://github.com/noonghunna/club-3090/commit/d33d61ef5b0d8419620da0bd9152a26e9e895732))
- docs(llama-cpp): record the dual-slug results in the template provenance ([87b392d](https://github.com/noonghunna/club-3090/commit/87b392dac8b96394ae9158df5e9ac055a4842770))
- docs: correct stale SGLang patch, upstream-state and knob text ([5b1dcf7](https://github.com/noonghunna/club-3090/commit/5b1dcf7c6bbce5406c1cb76986e480c5eb3a3087))
- docs(maya-image): use the pinned v1.1.16 in the build examples ([0945125](https://github.com/noonghunna/club-3090/commit/094512559472f32d94a3e9a0df5fe728481f01e8))
- docs(hardware): caveat the dual-card TP=2 power-cap anchor ([8aebbb5](https://github.com/noonghunna/club-3090/commit/8aebbb5b1c9c698c60cf51d69340c43b6962c6e6))
- docs(benchmarks): paulp83's second 2x RTX 5090 batch (#1700) ([70a29de](https://github.com/noonghunna/club-3090/commit/70a29de0b75556349889ada3bdcf6e2e0e4fb58e))
- docs(maya): a cold start from a hard disk needs READY_TIMEOUT=1800 ([98ed7a9](https://github.com/noonghunna/club-3090/commit/98ed7a9297d807244e28174832769acf63ba316c))
- docs(knob-conformance): reads_instead is related by name, not proven equal ([e7090a0](https://github.com/noonghunna/club-3090/commit/e7090a0f0094b2d58753f6a5de3929c3bffb76e7))
- Document tuning Maya for a PC, with --no-start ([83366fe](https://github.com/noonghunna/club-3090/commit/83366fe6304a16bbfd2d00813f223a0dd5034436))
- docs: ExLlamaV3 isn't a one-model engine; drop an unchecked image claim ([70fc29d](https://github.com/noonghunna/club-3090/commit/70fc29d4e1846297d9be23a9f471fffd1abf3066))
- docs: PrismML engine page, exl3 and PrismML benchmark rows ([8d42200](https://github.com/noonghunna/club-3090/commit/8d422007153c1d96c2a8f80c737c9f8ce2aab607))
- docs(slug-tables): link the six new engines' slugs to #1700 ([f09aae4](https://github.com/noonghunna/club-3090/commit/f09aae414e7c0cbdf32e79b8dfd3ffc229a78725))
- docs(bucko): vllm#39598 was closed unmerged; reword the streaming caveat ([423e733](https://github.com/noonghunna/club-3090/commit/423e73327eb46c570fd4af811715364fe0ca5f92))
- docs: cover the six new engines in RUN_EVALS, fix stale engine claims ([247df51](https://github.com/noonghunna/club-3090/commit/247df5184985392e20ac26e1545d9fea6c540bc8))
- Document the bucko-vllm engine ([f15ebbc](https://github.com/noonghunna/club-3090/commit/f15ebbcf0ea2455cec305578d485f59a5d903f42))
- docs: drop the removed local/ slug namespace from three docs ([8e6a4ee](https://github.com/noonghunna/club-3090/commit/8e6a4eee2f44804ef909039ca026b446dbaf11cf))
- docs: write the export bundle outside the checkout; c3 exports models only ([eecff0c](https://github.com/noonghunna/club-3090/commit/eecff0c0fb1da317619836477990a3eb81f42917))
- docs: contribute every case from the local layer ([5da9ac4](https://github.com/noonghunna/club-3090/commit/5da9ac46e96c9b88db163fc2afff1bc90091cfe6))
- docs(engines): ADDING_ENGINES.md for the profile-type fallback and lineage ([f65d058](https://github.com/noonghunna/club-3090/commit/f65d0584858a6caa994d499909ae77bc6fdeb591))
- docs: add ADDING_ENGINES.md, proposal forms and engine/slug PR templates ([cc1e32a](https://github.com/noonghunna/club-3090/commit/cc1e32ad5c8fb541c4283c0c957d84b3ae6af460))
- docs(upstream): vllm#57032 method note — off-pin boots via switch.sh now ([f332e58](https://github.com/noonghunna/club-3090/commit/f332e58019b776bf70ba87782ff82e0937a32a97))
- docs(upstream): vllm#57032 row — bf16 KV ruled out (xandrman, #1620) ([6ed3306](https://github.com/noonghunna/club-3090/commit/6ed330674069145914bb5f84692189c8e46ae70e))
- docs(upstream): vllm#57032 row — #48375 control, hit unit, posted links ([82d2c65](https://github.com/noonghunna/club-3090/commit/82d2c654577c3d23cf4ff146d337a52ecb82d451))
- docs(upstream): DFlash2 prefix-cache regression is v0.29.0 -> v0.30.0 (vllm#57032) ([758e82d](https://github.com/noonghunna/club-3090/commit/758e82d576f447b07ca3c2a4f36ee0ba14606781))
- docs(upstream): DFlash2 composes get zero prefix-cache hits on v0.31.0 (vllm#57032, #1620) ([ff6e7ce](https://github.com/noonghunna/club-3090/commit/ff6e7ce8b2c11a0a054399f1157e2dbebb4e262f))
- docs(benchmarks): record why the #1561 boot missed the NVLink bridge (#1631) ([#1631](https://github.com/noonghunna/club-3090/pull/1631) by @noonghunna)
- docs(benchmarks): community NVLink rows for the Qwen3.8 and ThinkingCap duals (#1630) ([#1630](https://github.com/noonghunna/club-3090/pull/1630) by @noonghunna)
- docs(compose): MAMBA_CACHE_MODE=none does not turn mamba align off (#1629) ([#1629](https://github.com/noonghunna/club-3090/pull/1629) by @noonghunna)
- docs: vLLM runs the DFlash2 composes in mamba align already (#1628) ([#1628](https://github.com/noonghunna/club-3090/pull/1628) by @noonghunna)
- docs(qwen3.8 dual-q8kxl): status note says what was validated, not 'never booted' (#1619) ([#1619](https://github.com/noonghunna/club-3090/pull/1619) by @noonghunna)
- docs(quality): benchlocal-cli needs Python 3.11+; uv path for older (#1616) ([#1616](https://github.com/noonghunna/club-3090/pull/1616) by @noonghunna)
- docs(changelog): reasoning budget chosen by effort (Qwen3.8 + ThinkingCap) ([8deb3d7](https://github.com/noonghunna/club-3090/commit/8deb3d70c659236e1de708ca76bf5e97defc769f))
- docs(benchmarks): SGLang strict-thinking and vLLM budget-floor costs ([0f5aee5](https://github.com/noonghunna/club-3090/commit/0f5aee52a8ada71c15805b4216147fee4861b8b0))
- docs(vllm): #58231 is guarded; the floor's decode cost is measured ([aba91f4](https://github.com/noonghunna/club-3090/commit/aba91f439bc7ee835ee1654f3b3bbdcd44d35302))
- docs(sglang): correct three stale claims about W4A8 and the engine ([4991131](https://github.com/noonghunna/club-3090/commit/499113158048a802fdd412d4992eae8f3fab90d0))
- docs(thinking-budget): tie the strict-thinking hint to the wiring ([a7b8597](https://github.com/noonghunna/club-3090/commit/a7b8597f8098a6f4e88ab03693eecdde3c69e93b))
- docs(sglang): headers say which patches the Qwen3.8 composes carry ([0d78943](https://github.com/noonghunna/club-3090/commit/0d789439e393cd864bcfed9fe4cca5fbfc4fc396))
- docs(sglang): register effort thinking-budget patch + upstream rows ([4f7a434](https://github.com/noonghunna/club-3090/commit/4f7a4342bf450510784cf12c8d444ed330a57517))
- docs(upstream): track the effort-budget upstreams (vLLM) ([e98eefd](https://github.com/noonghunna/club-3090/commit/e98eefd3174764b73cc74995b538f9e2ed977944))
- docs(qwen3.8): single-fast full tier measured on a 64 GB CMP 170HX (#1537) (#1554) ([#1554](https://github.com/noonghunna/club-3090/pull/1554) by @noonghunna)
- docs(coding-agents): the pi thinking override is the role router, not pi 1.0.0 ([66650b1](https://github.com/noonghunna/club-3090/commit/66650b1b686c62d1ba31fcaaeb32ea631137d65b))
- docs(benchmarks): record @alexanderjacuna's multi4 runs #1525, #1529 ([3009898](https://github.com/noonghunna/club-3090/commit/30098980b07a2a5613c422d495701287e4955a98))
- docs(benchmarks): record @alexanderjacuna's Qwen3.8 runs #1427, #1431, #1434, #1452 ([2ed821f](https://github.com/noonghunna/club-3090/commit/2ed821fb44e4421ae3e3c0f955b17af4502594c1))
- docs(upstream): llama.cpp v0.5.0 pin — record the IQ4_XS boot and flags check ([bf7ba9d](https://github.com/noonghunna/club-3090/commit/bf7ba9d743d4ea483c6bb2376b1355a54b9e15a8))
- docs(faq): add per-slug settings and the thinking pin to "which value wins" ([39fd0c5](https://github.com/noonghunna/club-3090/commit/39fd0c551e78cba9ac78327dfcbb61419fb4e2f7))
- docs: link the v0.12.0 settings announcement (#1501) ([6b4d449](https://github.com/noonghunna/club-3090/commit/6b4d4493bc015f21c9c8a81c1a133447023ad22a))


### 🔧 Pin bumps + upstream

- tests: select test-patches-on-image on pin bumps; pin its command ([598210c](https://github.com/noonghunna/club-3090/commit/598210cc9e03dbeeb064e172b6e2c032c5348cbe))
- pin bumps: say where MODEL_DIR came from, keep the boot's env keys ([dc6ecff](https://github.com/noonghunna/club-3090/commit/dc6ecff5d29054bd60a3928f4e923b430b6ee8f1))
- pin bumps: refuse a missing MODEL_DIR, require every folder ([c2b7738](https://github.com/noonghunna/club-3090/commit/c2b773825c85b70c77b79fec49332f9f3f6e2b01))
- pin bumps: pick the boot slug from the weights on disk ([b7620e0](https://github.com/noonghunna/club-3090/commit/b7620e01bf46ce5f0ece9f3a483799801d0cbedf))
- Add strata-pin-bump.sh: one-command pin bump for Strata and Maya ([44c9164](https://github.com/noonghunna/club-3090/commit/44c9164a646bcc0382508350d47a5576e71511d0))
- pin(sglang): bump sglang-stable to v0.5.22 ([1abd9d1](https://github.com/noonghunna/club-3090/commit/1abd9d17be2578c57ae547be1345aba62ad18efd))
- Bump vllm-stable to vLLM v0.32.0 ([0933b58](https://github.com/noonghunna/club-3090/commit/0933b5804e56d1661d944c44299e5a01268d28a5))
- pin(sglang): bump sglang-stable to v0.5.21 (#1531) ([#1531](https://github.com/noonghunna/club-3090/pull/1531) by @noonghunna)


### 🛠️ Scripts + tooling

- scripts: capture producers before grep -q, not a pipe ([0ff80a8](https://github.com/noonghunna/club-3090/commit/0ff80a8e924a940ca2192f8c308cdcba9e52e588))
- scripts: say so when a model has no per-model CHANGELOG ([4a554b9](https://github.com/noonghunna/club-3090/commit/4a554b9bad236e76e978c67a6a3b4333bebcba5c))
- scripts: match captured output with here-strings, not echo | grep -q ([e3c0254](https://github.com/noonghunna/club-3090/commit/e3c0254029d0ede7edb7d7c4ef7a65d36b4c0b9a))
- scripts: retire beellama-pin-bump.sh ([f7ddd1f](https://github.com/noonghunna/club-3090/commit/f7ddd1faa940e857d61a57922bccca2a83078ccf))
- scripts: read the shared engine port set in report, soak and catalog ([a905dd5](https://github.com/noonghunna/club-3090/commit/a905dd5d16efd39d19da34a87ff3d2158afa0de0))
- scripts: close false-clean paths in check-patches-on-image.py ([5828521](https://github.com/noonghunna/club-3090/commit/58285212b8a97ec50b84baa746757d362b00cfde))
- scripts: add check-patches-on-image.py for engine pin bumps ([2983800](https://github.com/noonghunna/club-3090/commit/2983800636cf030322db78bb21fac9569904b13b))
- ci: tools-tests venv first on PATH; 60 minutes for the offline suites ([915f6fe](https://github.com/noonghunna/club-3090/commit/915f6fe528f3993b977fa333200160d3b9b85b77))
- ci: list test-litellm-local-config; drop test-pullemit-capture ([e3bb7bd](https://github.com/noonghunna/club-3090/commit/e3bb7bd548189e94d5d03000c97bf625edc6616d))
- preflight: no grep -q at the end of the MODEL_DIR mount check ([ad87803](https://github.com/noonghunna/club-3090/commit/ad87803e2a58664508a9637d7c23e76091bda198))
- ci: a group per master push; assert linter pins; no apt-get ([391909e](https://github.com/noonghunna/club-3090/commit/391909e70e7d1f538787683fbc85a4744a902007))
- ci: catalog-network-check blocks unknown states, checks in parallel ([13d8994](https://github.com/noonghunna/club-3090/commit/13d89942ae62fc4570bf663b058fb1d62113f963))
- ci: lint-changed ignores line shifts, sourced libs' SC2148, symlinks ([6095680](https://github.com/noonghunna/club-3090/commit/60956802b16404e70d0e2563939ba84519f413af))
- ci: per-job expected-failure lists; an unlisted skip fails ([2647d5d](https://github.com/noonghunna/club-3090/commit/2647d5df9e2deeb530097705bce908c650672816))
- ci: cancel superseded runs on pull requests only ([5aec6cb](https://github.com/noonghunna/club-3090/commit/5aec6cb45d045e3107eba093cc081077e6371873))
- ci: GitHub Actions workflow for pull requests and master pushes ([523a7f8](https://github.com/noonghunna/club-3090/commit/523a7f8bc1fe5498ac8de11b0308d84bcb9f114d))
- ci: catalog-network-check on the slugs and engines a PR touches ([5b1b7a2](https://github.com/noonghunna/club-3090/commit/5b1b7a202e682ac77e9a1c8293b89a4cffcf4e84))
- ci: lint-changed, ruff and shellcheck on what a change adds ([680f41c](https://github.com/noonghunna/club-3090/commit/680f41cb63d346c7df1bcbcb545589e409ca2469))
- ci: expected-failures checker for the offline suite on a runner ([5f00a00](https://github.com/noonghunna/club-3090/commit/5f00a009e2abe904414c4cf846158b96872d7847))
- bench.sh: don't call an unread argv llama.cpp's f16 KV default ([26da6fe](https://github.com/noonghunna/club-3090/commit/26da6fef220d9ff9888facf94fdbc365fe47e991))
- verify-full: check maya-hy4's MTP drafts (dspark 0 beside mtp 1) ([aa558e7](https://github.com/noonghunna/club-3090/commit/aa558e765da9b785b8d6a8a4eecd273cc4bf0b35))
- report.sh: say when the report is too long for one GitHub post ([ae29cb2](https://github.com/noonghunna/club-3090/commit/ae29cb2b8cc7773d1ceaa87053f68bdaf51ebf96))
- report.sh: read QEngine's startup dump, env knobs and runtime state ([acf2f1a](https://github.com/noonghunna/club-3090/commit/acf2f1aa966781861c3c211f96f8d2982ab53a91))
- strata.yml: cite the live re-measurement on the rig that made the claim ([b0021bc](https://github.com/noonghunna/club-3090/commit/b0021bc7079c6f7d3a86afaa7a6df128257765c8))
- switch.sh: drop a non-numeric TEMP/TEMPERATURE before compose up (#2059) ([4a19c8d](https://github.com/noonghunna/club-3090/commit/4a19c8dd182635bea801dba011634823c964ee61))
- update.sh: pin the numeric locale; Tier 0 names test-numeric-locale ([dfb5203](https://github.com/noonghunna/club-3090/commit/dfb5203d73002348ab18e586952da0e1ef78551e))
- verify-full: read Maya's drafts from the trigger response's timings ([cf16e48](https://github.com/noonghunna/club-3090/commit/cf16e48337c82ea51aee0c5cbe43efef8800f888))
- update.sh: check the running slug's weights, not qwen3.6-27b's ([43503b9](https://github.com/noonghunna/club-3090/commit/43503b9ac4ddf793ed8d604b66d4570de1f05828))
- ci: label [power-cap] issues bench-contribution and [bug] issues bug ([832cdb1](https://github.com/noonghunna/club-3090/commit/832cdb1cdcb3c52667317426642f860885f84bba))
- ci: label [bench] issues bench-contribution when the template is skipped ([9ba0f26](https://github.com/noonghunna/club-3090/commit/9ba0f265d35156d3235b536706fa2585b42ad067))
- bench.sh: read a host-run Maya's drafts from SERVER_LOG (#1572) ([f130e31](https://github.com/noonghunna/club-3090/commit/f130e316335efd218dfd3615ee75db8ee2e9cf93))
- verify-full: ask a harder second question when [7/10] gets no reasoning ([9e2ae2d](https://github.com/noonghunna/club-3090/commit/9e2ae2d3213a212c25b4baaffae1ce5b16d35160))
- setup.sh: _hf_remote_meta header names the third (git SHA-1) field ([f2bf2fc](https://github.com/noonghunna/club-3090/commit/f2bf2fc9d7cf78870f027842a9ccaa374f5ab924))
- card.sh: parse the worst shape's divergence, as bench.sh records it ([c53538e](https://github.com/noonghunna/club-3090/commit/c53538ef7be29e89a2439f7306b52efeef2980cf))
- preflight: treat a no-device filesystem as an SSD for Strata's table ([19f0c3d](https://github.com/noonghunna/club-3090/commit/19f0c3dcff3d6c3ae14ce7a493b1e1341c5b4fdd))
- preflight: drop Strata's n-gram table from the RAM need on SSD with =0 ([deb2978](https://github.com/noonghunna/club-3090/commit/deb29789b332bfc672c43adb16e29c186aa52630))
- pod.sh: pin the numeric locale before its first awk ([8ecf329](https://github.com/noonghunna/club-3090/commit/8ecf3291af33db82ae34658275fde7b80c561973))
- switch.sh: CLUB3090_GPU pins a multi-card slug, one index per card ([51cedf6](https://github.com/noonghunna/club-3090/commit/51cedf681c406b47e323b4548914e72c1efa00c9))
- switch.sh: GPU preflight checks UUID-selected cards ([5534621](https://github.com/noonghunna/club-3090/commit/5534621cb40681038f337bbc512699c696669614))
- pod.sh create --up: create and boot one pod in one command ([4626161](https://github.com/noonghunna/club-3090/commit/462616181864d61f556d20793a5c790559119f0d))
- bench.sh: PREFILL header names the measured runs' max_tokens ([0643b96](https://github.com/noonghunna/club-3090/commit/0643b964c79aaf018e5f745fa07ba0b46b11d333))
- pod.sh up: stop waiting once the container crash-loops (#1936) ([20dc5e7](https://github.com/noonghunna/club-3090/commit/20dc5e793f46168cd43f501719854a68b2fff7e8))
- pod.sh: header names the real default estate file ([8e74e08](https://github.com/noonghunna/club-3090/commit/8e74e0877bff6bf35130c881466f3a03174854f5))
- bench.sh: a host-run Strata or Project Maya is named and its offload read ([0b6f001](https://github.com/noonghunna/club-3090/commit/0b6f00158d01371fc5c3841a028f9541ce8f4a98))
- probe-effort-budget.sh: a QEngine mode ([ca7a1be](https://github.com/noonghunna/club-3090/commit/ca7a1be31e0bc3c5a33638a7b1ab5cf256786a19))
- preflight: read TabbyAPI's --model-dir / --model-name (the exl3 slugs) ([ced62be](https://github.com/noonghunna/club-3090/commit/ced62beaf0d6bc10ea706672a760d94e92dd32b4))
- verify-full: judge a llama.cpp drafter on a sample, not one token ([2e0ce27](https://github.com/noonghunna/club-3090/commit/2e0ce274f09078fce3afc3bc0e7eb6c0d0639db1))
- switch.sh: save a restarted container's log before tearing it down ([55bb0ed](https://github.com/noonghunna/club-3090/commit/55bb0ed1cc58836554beddff5db0551018859344))
- verify-stress: QEngine skips the absolute VRAM margin, as Strata does ([30ffb6d](https://github.com/noonghunna/club-3090/commit/30ffb6d8e29a001e2694c20a19f269ce095fceb6))
- verify-stress: name failed checks; the VRAM margin is a boundary advisory ([2879b07](https://github.com/noonghunna/club-3090/commit/2879b07e36e4b3a23cb8d1a50d839660edec5bb3))
- verify-stress: N_CTX override; never call a run with skipped checks "sound" ([9e4738d](https://github.com/noonghunna/club-3090/commit/9e4738defdf3fee9f614f370f026e2d96e36e6c8))
- weights.sh: make an unattended remove name its dry run's digest ([ea4305b](https://github.com/noonghunna/club-3090/commit/ea4305bd320bbe3c75b0218acc63fa80aa8fda2c))
- verify-full: check llama.cpp drafters instead of skipping step 9 ([216d9bb](https://github.com/noonghunna/club-3090/commit/216d9bbf05dfa34e97a864e3c816ee7bc7f0f7bc))
- export_pr.py --apply --into: put a bundle into a PR-branch checkout ([72ecfd7](https://github.com/noonghunna/club-3090/commit/72ecfd73dff426713c15b8a8901afa0985f4fc4a))


### 🧹 Maintenance

- Drop two rig-private paths from catalog text ([21e40b7](https://github.com/noonghunna/club-3090/commit/21e40b749782d3fa8f6b47c84a20de1c807736f9))
- Drop the argparse-version check from the hf pattern test ([ba17183](https://github.com/noonghunna/club-3090/commit/ba171833780e16358f8cbb3954229a3f84c47165))
- test: keep gate 4's port-range match on one line and the band ([556f3d4](https://github.com/noonghunna/club-3090/commit/556f3d436a7785dc254db969bae303872313371d))
- test: hold the docs to the curated port band ([3ce28e9](https://github.com/noonghunna/club-3090/commit/3ce28e9c82ad8a3218af2ec64ba7f4462ce37165))
- Drop "stay on disk" from the Bonsai 2 history notes ([1966f82](https://github.com/noonghunna/club-3090/commit/1966f82cfe2313e387e3d85f52331978e6f082aa))
- Drop refused rung from omp ladder, tighten pair-claim and pin checks ([594ea36](https://github.com/noonghunna/club-3090/commit/594ea36f8f4d40103aec96820842571fb1d9e1e4))
- Drop the inert --mamba-cache-mode from 16 vLLM composes ([ec49034](https://github.com/noonghunna/club-3090/commit/ec4903434ccfa0e9130fc95d89fa089c7b78d6cc))
- test: guard the public default key against strata compose defaults ([c1cc513](https://github.com/noonghunna/club-3090/commit/c1cc513f72238d3622bcda5aee8f657aff03bd48))
- test: count the DeepSeek Maya slug in the pin-bump and host-RAM guards ([487cbc2](https://github.com/noonghunna/club-3090/commit/487cbc2481b8c238f64d88c07f7296ff45e4d549))
- test(setup): check the launch line outside the for list ([dc0c9d8](https://github.com/noonghunna/club-3090/commit/dc0c9d8dd7fd83aef1a6e735b96bf2a80bd3e79f))
- chore(strata): retire our Strata image recipe ([66ee111](https://github.com/noonghunna/club-3090/commit/66ee1118c78364b0b93f576ad0a00591cb8cc507))
- test(sglang-effort): stub the method v0.5.22's chat path calls ([7f3aa29](https://github.com/noonghunna/club-3090/commit/7f3aa2923c1abcc31d8f549e85c1287bfe4df904))
- test(env-declared-unused): credit a mounted program with what it reads ([072a5ac](https://github.com/noonghunna/club-3090/commit/072a5acaa6f39fd2e133fb8c219e0f9c73963c67))
- test: gate that every live compose reads the standard knobs that apply ([3676eaa](https://github.com/noonghunna/club-3090/commit/3676eaada74447eaa529fe7a8c8f7c4819c95720))
- test: run the config-reads check in the launchers' own tests ([618f29f](https://github.com/noonghunna/club-3090/commit/618f29f9ebd0d366c35c88bff405310d62afebb3))
- test: gate that the pinned engine reads every key our launchers write ([7dbffc7](https://github.com/noonghunna/club-3090/commit/7dbffc75af3f69acbf07d6e3ff8d58f833fd88e9))
- Remove gpu-mode.sh's dead 27b dflash/turbo helpers ([fa24a0f](https://github.com/noonghunna/club-3090/commit/fa24a0fa9e2c92afd1e7132f15e4315c7d930880))
- test(act-format): read the W4A8 default from ${W4A8:=N} too (#1607) ([#1607](https://github.com/noonghunna/club-3090/pull/1607) by @noonghunna)
- test(weights): build the revision fixture at PROFILE_ROOT's real depth (#1606) ([#1606](https://github.com/noonghunna/club-3090/pull/1606) by @noonghunna)
- test(probe): require an answer after the forced close, not finish=stop ([b16ef1f](https://github.com/noonghunna/club-3090/commit/b16ef1fc45aa2e98db9f0ea71ce2be2c1b6c9333))
- test(probe): check vllm#58231 — top_k off + top_p<1 with a budget ([47db37d](https://github.com/noonghunna/club-3090/commit/47db37df2951eb5473459f33043a7dd36c71a834))
- test(knobs): env-unused guard + c3 form know the effort-budget knobs ([bb9b280](https://github.com/noonghunna/club-3090/commit/bb9b28044403766fae0a88a46ad678740ea98c2f))
- refactor(launch-knobs): the scan knows shell-env reads the knobs ([1a2682c](https://github.com/noonghunna/club-3090/commit/1a2682ceb0b69b96366a245b88b7475c5defe26d))


### 🧹 Other

- Ignore byte-code in test-catalog-cli's curated-catalog hash ([5bc74b8](https://github.com/noonghunna/club-3090/commit/5bc74b808abed57f1282db98eb578182bb67f83e))
- Pass several hf download patterns positionally, not as --include ([bddaecc](https://github.com/noonghunna/club-3090/commit/bddaecc7496bdc5f7e888115b35bf034caa3d488))
- catalog: refresh stale registry status notes and model notes ([ef9e8b5](https://github.com/noonghunna/club-3090/commit/ef9e8b5966f104d095f91e94cc58d1ffb2e6ca85))
- engines: refresh stale statements in engine profiles and docs ([03d2300](https://github.com/noonghunna/club-3090/commit/03d2300afc8bc58c6c4efb3f5c290a87bd5b1cdb))
- Match qengine flash-next-dual max_num_seqs to its compose; guard QEngine ([7f3b52e](https://github.com/noonghunna/club-3090/commit/7f3b52e40a9976bef894ec6e8f13d25edfc3a80d))
- Narrow Inkling-2-Mini strata-sq20 verify_glob to the v2 files ([78364a5](https://github.com/noonghunna/club-3090/commit/78364a509c0c0581064a609455ebb0b3ab8f0050))
- hooks: run Tier 0, not the changed-paths suite, in pre-push ([8f2e02e](https://github.com/noonghunna/club-3090/commit/8f2e02ee9014141a8ee673f5ec21e59df45bb7b8))
- tests: run weights-glob-distinct on a fixture model dir ([498a7e9](https://github.com/noonghunna/club-3090/commit/498a7e9c2e837f5ba7a35c75b1893991a4237844))
- tests: widen the grep -q SIGPIPE guard to every producer ([1cdd701](https://github.com/noonghunna/club-3090/commit/1cdd701d6682b71ca53b0b8bf5a3e9eb6aaa347a))
- tests: capture before grep -q in 34 test sites, not a pipe ([11105e2](https://github.com/noonghunna/club-3090/commit/11105e2334c31dbc5f92e416e8cc8e74f3700133))
- hooks: quiet two lint findings in the installer and pre-push ([97e8004](https://github.com/noonghunna/club-3090/commit/97e80040a5283c77e4f67c597881650c89b93c09))
- hooks: fix guard glob, show-secrets and grouped-pipe cases ([4a7c688](https://github.com/noonghunna/club-3090/commit/4a7c688848c19df9c87c74966bf462ce0cd00f73))
- hooks: close pre-push classifier bypasses and doc-set gaps ([b435878](https://github.com/noonghunna/club-3090/commit/b435878c2cd267511dcba1000e9dc5d40bf137ca))
- hooks: clear git's hook env before running the suite ([e90904a](https://github.com/noonghunna/club-3090/commit/e90904a10049c46383a2fe38c49b427f96d2c734))
- tests: cover the repo hooks end to end in test-claude-hooks ([226077e](https://github.com/noonghunna/club-3090/commit/226077e69450d173f7bfdef2d410ce2ab774e0ee))
- hooks: add install-hooks.sh with pre-push and commit-msg hooks ([c9ded4e](https://github.com/noonghunna/club-3090/commit/c9ded4eac7ae5a7fd22628c7258ddbf4f676282f))
- hooks: add repo-safe Claude Code guard and shared settings ([bf4d21b](https://github.com/noonghunna/club-3090/commit/bf4d21b024f2dcb0133c5d0234b98a6dfaf6ba03))
- tests: cover mixed and deprecated-only models in pin-bump step 5 ([f2165f1](https://github.com/noonghunna/club-3090/commit/f2165f1170060352834388227120b9b4b8f471bd))
- tests: fail on a sigpipe-ok marker whose pipe is gone ([1da2838](https://github.com/noonghunna/club-3090/commit/1da283832b14b6bdc2d2ac802ecefc4e2e1466ed))
- tests: widen the grep -q SIGPIPE guard to echo, printf and tests/ ([2496114](https://github.com/noonghunna/club-3090/commit/249611430da5960d15b513d8b47eb55b824463aa))
- tests: match captured output with here-strings, not echo | grep -q ([5369d1c](https://github.com/noonghunna/club-3090/commit/5369d1cee5a9073c2be6c3da367d56601ac7067d))
- maintenance: drop head from list-image-pins.sh's last pipeline ([af3f387](https://github.com/noonghunna/club-3090/commit/af3f3873655be774b7e0d07877c258a6a7253e75))
- tests: accept a nightly SHA in the archived pin positive control ([f9f49fa](https://github.com/noonghunna/club-3090/commit/f9f49faab97bf0d427e4f62bb92f641a430317f7))
- profiles: archive the ten engine profiles no live slug runs ([b1ea0f0](https://github.com/noonghunna/club-3090/commit/b1ea0f04cebfc346a8e5039f148f5848cbe53fb7))
- profiles: let engine readers load engines/_archived/ ([c7ee63d](https://github.com/noonghunna/club-3090/commit/c7ee63dfc6635d9f0ef49028ebed025b8fc53326))
- profiles: import ModelSpec for type checking in deriver.py ([a3d5214](https://github.com/noonghunna/club-3090/commit/a3d521486c9e3c9f300228708392b79bb38cdafd))
- benchmarks: lint the branch's rows under run-tests --changed ([4e2d661](https://github.com/noonghunna/club-3090/commit/4e2d661e9c48bc664ccfac63c1d076a2af5c40c4))
- catalog: freeze the new-slug allowlist in-tree ([d045456](https://github.com/noonghunna/club-3090/commit/d045456d38aaf62c2873c727abcfed0dda1cd898))
- tests: select the model-facts test for the modules it imports ([f5090da](https://github.com/noonghunna/club-3090/commit/f5090da20a8cc52d6ce70bc4139175b35c5f9f10))
- profiles: warn, not fail, on unverifiable model facts ([f0d231f](https://github.com/noonghunna/club-3090/commit/f0d231fdfac992100583efb53baca39b830d7de0))
- benchmarks: lint the BENCHMARKS.md rows a change adds ([3f1aed7](https://github.com/noonghunna/club-3090/commit/3f1aed75379d40b1c76388dcff743d7865a9e2bb))
- export_pr: check model facts, emit a baselines snippet ([38e9a21](https://github.com/noonghunna/club-3090/commit/38e9a210e00677269c8f0e6dc86ace08483e85f0))
- catalog: require a baselines.yml entry for new curated slugs ([5680008](https://github.com/noonghunna/club-3090/commit/5680008bd8a61f75148bc37a2f515e6f77aabb76))
- profiles: check model profile dims against config.json ([a0b35a3](https://github.com/noonghunna/club-3090/commit/a0b35a3647373d8ec7719a0a3a61e8a93f59f60a))
- pin-bump: separate checklist wording for pending-image engines ([747fc24](https://github.com/noonghunna/club-3090/commit/747fc24494a23d4da979ec2ee0a87574bd110e2a))
- profiles: fail closed on vLLM flags the extraction can't follow ([bdfafb9](https://github.com/noonghunna/club-3090/commit/bdfafb911316bb20def59ea308070c0693e2d4d2))
- profiles: say which flags pass a delegated vLLM launcher unchecked ([36ecedd](https://github.com/noonghunna/club-3090/commit/36ecedd4d9841f59b543219dbf9a4b08ca2eb113))
- pin-bump: name the vLLM flag snapshot re-record in the checklist ([66e118f](https://github.com/noonghunna/club-3090/commit/66e118f96106b601f0c8a1167ba97d7b6bc2b85c))
- profiles: check vLLM compose flags against pinned-image snapshots ([5d3731a](https://github.com/noonghunna/club-3090/commit/5d3731a19104a4b02d7379187b7568a4cf5b2531))
- patches: retire 10 dead entries; guard dead patches and overlay hints ([31304a6](https://github.com/noonghunna/club-3090/commit/31304a6ad839697f86f15f76eb3fe3bc97532519))
- maintenance: exit 1 when list-image-pins.sh finds no compose ([6d5a4c4](https://github.com/noonghunna/club-3090/commit/6d5a4c49a9ced2c39dd789f1ec8310521e018720))
- tests: assert the mamba exemption's launch line; name unchecked composes ([49f52fe](https://github.com/noonghunna/club-3090/commit/49f52fe06f75f55fb0e631eae0e850ec5322f0f2))
- tests: skip comment lines in flag defaults; use the curated registry ([9e5e3f0](https://github.com/noonghunna/club-3090/commit/9e5e3f0ccf85a491525fc4b700c1193a0c6a6efe))
- maintenance: list every compose in list-image-pins.sh's default view ([3d4db26](https://github.com/noonghunna/club-3090/commit/3d4db26d3012341ae8c0b74ffc79b4490fed95a6))
- tests: pick vLLM compose guards by engine kind, not vllm/ dir ([e2d945e](https://github.com/noonghunna/club-3090/commit/e2d945e5fc6c713bfd9e422ca73d0a8fe8e76c1b))
- tests: fix two more flakes seen on a loaded CI runner ([f112f3b](https://github.com/noonghunna/club-3090/commit/f112f3b973350e455d05a2116da869848cca1d76))
- tests: fix the fake server's per-request race behind a CV flake ([3902ed3](https://github.com/noonghunna/club-3090/commit/3902ed3a50a70c4cc1db96ba95bc1b31fca87c06))
- test-bench-capture: don't end the test when pgrep finds no child yet ([c1a13ce](https://github.com/noonghunna/club-3090/commit/c1a13ce7f7a37bc3d5f4a532c16b931f10703616))
- tests: capture, then grep, where a pipe into grep -q could SIGPIPE ([cec0fcc](https://github.com/noonghunna/club-3090/commit/cec0fcccfc924b6250b75f7e86d083517ce714dc))
- test-pullemit-capture: G1 checks a capture corpus of its own ([a216e53](https://github.com/noonghunna/club-3090/commit/a216e5362b55c2a1f51d0e5c683bc5d5c9644e01))
- image-push-guard: marker for the stub docker; exempt Prism's recipe ([e09fe8b](https://github.com/noonghunna/club-3090/commit/e09fe8b9a5d2dc3cf5eff87fb4bed88dca0f6cb2))
- test-hf-repos-resolve: an anonymous 401 is missing or private ([1dce90a](https://github.com/noonghunna/club-3090/commit/1dce90a3d39c5da76f3b8ff5a4216f3b04870179))
- test-omp-setup: capture the output, then grep it ([6de1b9e](https://github.com/noonghunna/club-3090/commit/6de1b9e7fa6ff77771f754d69b0ab81a31354e39))
- test-fa2-artifact: build real paths with the concrete Path class ([14115ef](https://github.com/noonghunna/club-3090/commit/14115efd12748bb2298ecb6e188e9b62f5d6b9c6))
- image-push-guard: test every image recipe, seam in vllm-inkling ([8e5d353](https://github.com/noonghunna/club-3090/commit/8e5d353f0cc216779009e63d152716fa17586397))
- catalog-rules: fail anonymous HF 401; 429, 5xx, timeouts unchecked ([8d5b7fc](https://github.com/noonghunna/club-3090/commit/8d5b7fca3668e9934791617898cf53189bbdc42f))
- profiles: show local engine schema warnings at launch and diagnose ([9f6ff52](https://github.com/noonghunna/club-3090/commit/9f6ff521bb89a4349f81c1eca84e48a2c6c71c2c))
- profiles: refuse engine schema errors on export and update-engine ([33d132b](https://github.com/noonghunna/club-3090/commit/33d132b7c1845e3059866e73955ca7a02534e71f))
- tests: list the disk-only composes one by one in the disk guard ([c60e766](https://github.com/noonghunna/club-3090/commit/c60e76601850458812fd7adf9f0553da732f9da4))
- tests: stop pinning registry and compose counts in the disk guard ([f6fb98e](https://github.com/noonghunna/club-3090/commit/f6fb98e58124399d671e7ae11d480f1be160ffce))
- profiles: check engine profiles below the top level ([20a5ffa](https://github.com/noonghunna/club-3090/commit/20a5ffac3c1029af72cc9cb93c0c170c2abbc2a4))
- tests: keep file names off test-agents-md-links' code lines ([1f452ac](https://github.com/noonghunna/club-3090/commit/1f452ac514e47c0b08b6ddf6d8ae03a1ccfd760b))
- tests: run test-agents-md-links on docs-only changes ([ad6b5b0](https://github.com/noonghunna/club-3090/commit/ad6b5b0737ab36dce8413e71506f4d584c382789))
- tests: skip string literals in test-agents-md-links ([1c5df19](https://github.com/noonghunna/club-3090/commit/1c5df19c12c30be5f8ace144c24e7e999e783079))
- tests: guard references into AGENTS.md and its dated blocks ([9fe98f3](https://github.com/noonghunna/club-3090/commit/9fe98f3b3a775dd37bc326c9f39df162fbec3636))
- upstream: list archived rows in deprecate and pin-bump reports ([76eaf57](https://github.com/noonghunna/club-3090/commit/76eaf575658c7e7711dde05254755dd7c9a6807f))
- boot pick: note removals seen from a narrowed shell, quote safely ([9b0d230](https://github.com/noonghunna/club-3090/commit/9b0d230439d5368aa67ef0ed1c3c6a56ba68be90))
- boot pick: count only the cards CUDA_VISIBLE_DEVICES selects ([2354a22](https://github.com/noonghunna/club-3090/commit/2354a22ad58f77f7da5c12483a2a13132cd5541c))
- boot pick: test the one GPU read per run; name launch.sh as the source ([8e9aac4](https://github.com/noonghunna/club-3090/commit/8e9aac4db7fc5ee87a57e51380eae0f7566740c2))
- boot pick: fall back only to dual/multi slugs the rig has GPUs for ([65aabd3](https://github.com/noonghunna/club-3090/commit/65aabd3584cdfdf7a10cec6ccb36261e0bfaf676))
- tests: reap a test's leftovers even when their environment is scrubbed ([a054bc7](https://github.com/noonghunna/club-3090/commit/a054bc7917c7cc97f1b5734b7b1207571eccbfd4))
- tests: don't mark an ok verdict that counts skipped items ([723a5b8](https://github.com/noonghunna/club-3090/commit/723a5b8148d290cc2bcc3274871924f65b92f4a3))
- tests: reap every stubborn server test-run-tests starts ([c6546cd](https://github.com/noonghunna/club-3090/commit/c6546cd466ceb5a4ab15cb3de4212be9eaae1401))
- tests: fail a test in a subdirectory that nothing runs ([97fbc70](https://github.com/noonghunna/club-3090/commit/97fbc70cfd2db4dc64b205a25089751f39cb61de))
- tests: kill stubborn leftovers and note tests that say they skipped ([c55cd22](https://github.com/noonghunna/club-3090/commit/c55cd22f962588e7a4fc1b3a8a4e095ff330e294))
- tests: follow non-code files to the code that uses them ([023c396](https://github.com/noonghunna/club-3090/commit/023c396d7613b44feada3c2318610aa9ff71126f))
- tests: pin the tier set and check tests in subdirectories ([6c0d6df](https://github.com/noonghunna/club-3090/commit/6c0d6df5c39f7b611177053f0692fbf4be19dddf))
- tests: fail, don't skip, when the cockpit's data.py won't import ([6705802](https://github.com/noonghunna/club-3090/commit/6705802b51c0acd60b399b583b1cafb5a42d2e2b))
- tests: fix run-tests' stale results, interrupts and status labels ([c5831c6](https://github.com/noonghunna/club-3090/commit/c5831c69fb5052b11c878fbcee03ab3905211938))
- tests: select the readers of docs, tools files and untested code ([b000406](https://github.com/noonghunna/club-3090/commit/b0004069225e50c65dfe57bed3cc0a702a98a0c6))
- tests: split the docker-free legs out of two docker-image tests ([d3f7819](https://github.com/noonghunna/club-3090/commit/d3f781970aa197aa1c2950c33e3090ee5236d72f))
- tests: scope offload-matrix-mocked's leak check to its own fixture ([63620cd](https://github.com/noonghunna/club-3090/commit/63620cdbc5e8b90460a2389b1827e5394d830504))
- tests: run the results/quality tests one at a time ([057762b](https://github.com/noonghunna/club-3090/commit/057762b967ad2e4740568ae6a64d1eec1e7e4673))
- tests: check the selector's named tests from test-test-tiers ([27f2690](https://github.com/noonghunna/club-3090/commit/27f269000f6014ab6e359005da621cab18277bc5))
- tests: give run-tests.sh's fixed-port lane a port block of its own ([de245c7](https://github.com/noonghunna/club-3090/commit/de245c767aa2be615780a58951a85f3aaf3b5803))
- tests: tier shm-cleanup as docker-image; tidy tier hints ([994c424](https://github.com/noonghunna/club-3090/commit/994c424158b8ab085183d2947f6ed1b5d3d38344))
- tests: ignore the selector's own test data as references ([e0ddbf4](https://github.com/noonghunna/club-3090/commit/e0ddbf465da6ca1cf1e4e5494f73a55647dab59c))
- tests: add run-tests.sh, a tiered parallel test runner ([d1f5218](https://github.com/noonghunna/club-3090/commit/d1f5218225de8803e12dc8f9df91737cb507837d))
- tests: tag every test with a c3-test-tier header ([102f9fc](https://github.com/noonghunna/club-3090/commit/102f9fc621a1b69360e634907713d037de8b67b9))
- strata-pin-bump: count only a bench that measured something ([355efe3](https://github.com/noonghunna/club-3090/commit/355efe35bb24544a55843f59070146e2a4ee2056))
- strata-pin-bump: boot the picked slug, bench.sh before verify-full ([f6832ff](https://github.com/noonghunna/club-3090/commit/f6832ffd101c5842e5fe65033107e8c3f2ad9939))
- weights: keep a user's files left alone on every removal ([be761e2](https://github.com/noonghunna/club-3090/commit/be761e27bb0e8569052490a1cc844e4fb2f3263e))
- weights: pick the repo listing that names the recipe's files ([253c60c](https://github.com/noonghunna/club-3090/commit/253c60c1d71576fe0d32c8b0d8379a900f092475))
- weights: read recipe globs against hf's repo listing ([fee1a88](https://github.com/noonghunna/club-3090/commit/fee1a88682e4003ba1bc7940498ab248c569a68a))
- weights: read recipe files: globs as patterns everywhere ([686648b](https://github.com/noonghunna/club-3090/commit/686648bdcfee6b41f8236bbdd4dd24f307a6b6fa))
- lineage: full commits only; null source_ref on non-release bumps ([feffe53](https://github.com/noonghunna/club-3090/commit/feffe53a549607b632941a137406e7fb36c48f2e))
- lineage: never leave a stale source_ref; harden the tag lookup ([797587d](https://github.com/noonghunna/club-3090/commit/797587da6da7066d5a927dd2d24f542dffff00b7))
- engine-pin-bump: write lineage on release bumps; one-slug boot step ([469e769](https://github.com/noonghunna/club-3090/commit/469e769aadc6aa70ffa5fbd5e1bedb167e03e326))
- test-engine-lineage: check stock/patched lineage against the pin ([3bc7903](https://github.com/noonghunna/club-3090/commit/3bc7903d2c30051c09b4b7855efa088fa2dda960))
- vllm-stable: sync lineage with the v0.34.0 pin ([8403f40](https://github.com/noonghunna/club-3090/commit/8403f40d3810cfabe0024bd9a0f98148bc1378e9))
- catalog: close cache-umask comment and patch-mount gaps ([9e96fa7](https://github.com/noonghunna/club-3090/commit/9e96fa7861592de151f825c50217b76081701fdf))
- catalog: require cache-umask and check every engine-cache mount ([8426fdc](https://github.com/noonghunna/club-3090/commit/8426fdc26bed0f87ca42760ae576664fe1abdcb5))
- strata-maya: pin v1.1.88 ([e5f61df](https://github.com/noonghunna/club-3090/commit/e5f61dfa92fb2bfd48a4d97f4b6a5377c7ed9ddd))
- qengine: record the 1.6.2 Flash-Next dual boot ([6ae59d0](https://github.com/noonghunna/club-3090/commit/6ae59d05330e98c42bd016680f5291e36e2bad61))
- strata-maya: pin v1.1.87 ([d8d87bc](https://github.com/noonghunna/club-3090/commit/d8d87bc56bc83b77af511821283c9c4f36676c73))
- Pin TabbyAPI :cu13 at 220bcaaa ([967a3d1](https://github.com/noonghunna/club-3090/commit/967a3d11fb653d89a6ccb05774951c6850f66e2b))
- BENCHMARKS: scope the Inkling-2-Mini intro to its vllm-inkling table ([f3ce91b](https://github.com/noonghunna/club-3090/commit/f3ce91b3ab55bc4973b5018429b8971ed5a43cb1))
- concurrency-probe: a permanent loopback case for the sweep's ceiling stop (#2167 review) ([c4b0a5d](https://github.com/noonghunna/club-3090/commit/c4b0a5d4cdb4583e87e1bdd245691e9227facbdf))
- concurrency-probe: a clean rung the engine under-admitted is a ceiling, not a failure ([6701ad1](https://github.com/noonghunna/club-3090/commit/6701ad14302f8da34619031db74cdbfcf9274d5c))
- BENCHMARKS: dual-ultrafast at 220 W, community row (#1766) ([0fcddf7](https://github.com/noonghunna/club-3090/commit/0fcddf71fc05f7677457c1153b944f440bc49f25))
- BENCHMARKS: Inkling-2-Mini on QEngine 1.6.2, 4× RTX 5080 rows (#2165) ([85f1d59](https://github.com/noonghunna/club-3090/commit/85f1d59de363ec4db255d7249a908b6d82b08421))
- ENGINE_FLAGS §6 + fork effort notes: re-read on llama.cpp b12774 ([18200d8](https://github.com/noonghunna/club-3090/commit/18200d8f9f6d5229513831965853b9293e6d80bc))
- Re-measure llama-cpp-local's effort disclosure on v1.1.0 (b12774) ([a48671b](https://github.com/noonghunna/club-3090/commit/a48671b11721d5a912e097685f09ae92cf51b519))
- BENCHMARKS: community rows for #2166, #2160 and #2152 ([1207638](https://github.com/noonghunna/club-3090/commit/120763811bf430d3ede224dcbe1bae584b012a51))
- UPSTREAM: vllm#69165 merged into main (8c102beb), in no release yet ([acc401c](https://github.com/noonghunna/club-3090/commit/acc401c85929e3d0d54e7b0fd2ee9a6f2b63c2fe))
- Strata Inkling: FP8 KV by default ([76db10a](https://github.com/noonghunna/club-3090/commit/76db10a2e57fe6dd819dc5ca91e7ad411d44af8d))
- Strata Inkling compose: name the v2 vision file ([f595a68](https://github.com/noonghunna/club-3090/commit/f595a68ec5ef110ef2337a55ccec462bea05b7bf))
- Strata Inkling: pass KV through, clear a saved KV, prefill chunk 1024 ([4aa478b](https://github.com/noonghunna/club-3090/commit/4aa478be8cb1f0c8a07d14327166314a66573d23))
- strata-maya: pin v1.1.84 ([f4219cc](https://github.com/noonghunna/club-3090/commit/f4219cc2bdbe2736b8a910dba0bd668c6a30b5ba))
- strata: pin 0.2.23; Inkling on its v2 files with the DFlash 2 drafter ([0fdc9bf](https://github.com/noonghunna/club-3090/commit/0fdc9bffcda13c3b3f472b3b4d1186d2119f2485))
- vllm-inkling: pin image r2, int8 weights on, one-card caps 240K / 150K ([0b3d019](https://github.com/noonghunna/club-3090/commit/0b3d019b28a1b986890eadb763a417e912cc59a9))
- vllm-inkling image r2: int8 per-channel weights at load (VLLM_INKLING_W8) ([d7ced81](https://github.com/noonghunna/club-3090/commit/d7ced8112e010c2c3e2e17244735fca737d6eac7))
- strata: keep the pin-current engine field to the version ([4746189](https://github.com/noonghunna/club-3090/commit/47461890dc9d0de2e8e98d877acfeecb2f33251c))
- UPSTREAM: mw00/project-maya#501 is fixed in v1.1.66 ([4c066eb](https://github.com/noonghunna/club-3090/commit/4c066ebbc4a05e2c06268500f2d6dc4a99459bd2))
- Pin Project Maya v1.1.83 ([e1c669c](https://github.com/noonghunna/club-3090/commit/e1c669c79debb283a0bbd457eadfa0fbfdf01270))
- Pin Project Maya v1.1.82 ([1be8fea](https://github.com/noonghunna/club-3090/commit/1be8fea8404593ee9c37358befa5454086529128))
- Pin PrismML prism-b12232-f702476 ([f4d9b90](https://github.com/noonghunna/club-3090/commit/f4d9b90bd97ee57b5b61a807f9b23657a50ed5b2))
- Say which llama-cpp composes the v1.1.0 flag check covered ([bd9af31](https://github.com/noonghunna/club-3090/commit/bd9af31882d0a9f471f65871bd266cf0567c2338))
- Pin llama-cpp-local to llama.cpp v1.1.0 (b12774) ([a0e3d2c](https://github.com/noonghunna/club-3090/commit/a0e3d2c9447ab34c6ed9270278855428c2bb1de8))
- Pin Strata 0.2.22 ([df1e1c0](https://github.com/noonghunna/club-3090/commit/df1e1c0dac7a3ea9c8841fb69584c2f6cb731aac))
- Add qengine/inkling-2-mini-single (Inkling-2-Mini on QEngine) ([52e10f9](https://github.com/noonghunna/club-3090/commit/52e10f9c63216356e5c60274964177b1d3a8eca8))
- Say the QEngine 1.6.2 Flash-Next boot is still owed ([63b6a03](https://github.com/noonghunna/club-3090/commit/63b6a032fe7affcc83bdbbba42823383befacc14))
- Pin QEngine 1.6.2 (upstream stable) ([fa095cb](https://github.com/noonghunna/club-3090/commit/fa095cbe12ccf2642244c75777ba21abd362b0fd))
- Inkling Maya note: name v1.1.80 by digest, not "pinned" ([29ca830](https://github.com/noonghunna/club-3090/commit/29ca8300d99a1c028eada36a2fe2d6b0919c4d8a))
- Inkling one-card slugs: drop the stale "No bench." and "experimental preview" ([8d8f759](https://github.com/noonghunna/club-3090/commit/8d8f7590be9d509f737524d2fb2e094dc95b8a28))
- strata-maya: pin Project Maya v1.1.80 ([b8c8fb7](https://github.com/noonghunna/club-3090/commit/b8c8fb75d41479dbe892f421bb465d70bdb9a397))
- Move both Prism slugs to Ternary-Bonsai-2.5-27B ([e5a1233](https://github.com/noonghunna/club-3090/commit/e5a123349efd288d06ed23d293a8d98fd61a7647))
- Pin PrismML prism-b12178-03ec600 ([95e4f79](https://github.com/noonghunna/club-3090/commit/95e4f79b01dbd292e09794a059c9ebc7a121d3ce))
- strata-maya: pin Project Maya v1.1.78 ([9cf25ce](https://github.com/noonghunna/club-3090/commit/9cf25ce313c68af8c6a6d4b4152ca733736623db))
- Send the engine's key in the estate readiness check ([327793e](https://github.com/noonghunna/club-3090/commit/327793e9460e6b5aed5bc2b80f2c729e489148ce))
- Add strata-maya/inkling-2-mini-single-ud-q4kxl (Inkling-2-Mini on Maya) ([6ca2806](https://github.com/noonghunna/club-3090/commit/6ca28068c7ee224c603a2cabb98704d7f31d11db))
- strata-maya: pin Project Maya v1.1.77 (v1.1.71-v1.1.76 folded in) ([e59f01c](https://github.com/noonghunna/club-3090/commit/e59f01cae1202c0ab1c677a1211c1a885ec9c7b9))
- Add strata/inkling-2-mini-sq20-single (Inkling-2-Mini on Strata) ([9985e88](https://github.com/noonghunna/club-3090/commit/9985e88b4ea4f50c27fed4cc8003fef22b4d75fb))
- Pin Strata 0.2.21 (engine 0.1.67); 0.2.20 skipped ([b01bcf3](https://github.com/noonghunna/club-3090/commit/b01bcf3312e0f15c5614aad2bc8e904370e79635))
- Build maya-ik2, Maya's Inkling-2-Mini engine, where a release has it ([42f21cf](https://github.com/noonghunna/club-3090/commit/42f21cfa67a9d44f86a0df07448b543fbbae7899))
- Build Maya's engines with the release's own option names ([bd60840](https://github.com/noonghunna/club-3090/commit/bd60840a7d1fa254f0ff24445ab845736a42ae01))
- Pin Strata 0.2.19 ([4571dc1](https://github.com/noonghunna/club-3090/commit/4571dc13afc05a954859379d0c96029d0c4dbfd4))
- Serve the QEngine 27B slugs at 16 slots (was 32) ([289484d](https://github.com/noonghunna/club-3090/commit/289484d351b6a819feeca9c7351a3aeed380ad26))
- Record two QEngine upstream rows against 1.5.1 ([be380b8](https://github.com/noonghunna/club-3090/commit/be380b845f216e66dca1b2f541fb2f466beb1aff))
- Pin QEngine 1.5.1 (upstream stable) ([011fe0e](https://github.com/noonghunna/club-3090/commit/011fe0e07ee4a87c93accc8dc1c3fc34ced378f3))
- club-live: clamp against the base rungs, normalize no-family routes ([681fb6b](https://github.com/noonghunna/club-3090/commit/681fb6bd43921af391c8d9ef79d3046a010606e6))
- effort_families: emit the base rungs each route id implements ([6800af3](https://github.com/noonghunna/club-3090/commit/6800af3e1bb462e4a6b8f0187de7f8a19b60f055))
- Consume the live route's effort facts in club-live and clamp the wire ([c2f677b](https://github.com/noonghunna/club-3090/commit/c2f677bbb51aaf2f1f36168d98f940172f5dbabe))
- Keep Inkling-2-Mini's one-card slugs on vllm-inkling (FP8 KV) ([9428820](https://github.com/noonghunna/club-3090/commit/9428820f462a0b69722e21961ef90a4119b14f1a))
- Pin vllm-inkling to the pushed r1 digest; single-max to 180K ([4c1ee69](https://github.com/noonghunna/club-3090/commit/4c1ee698fc034600faac56adcd6178b99b1f8ac8))
- Add Inkling-2-Mini on vllm-inkling (three sm_86 slugs, incubating) ([a5be5cc](https://github.com/noonghunna/club-3090/commit/a5be5cc9ac8e10060197c199089cfeed8d054cb9))
- Add the vllm-inkling-club3090 image recipe (Inkling-2-Mini on sm_86) ([6491a81](https://github.com/noonghunna/club-3090/commit/6491a81a9f7c09f118463010928c2263e8877d63))
- Keep backticks out of verify-full's streaming-count python ([8c07b4c](https://github.com/noonghunna/club-3090/commit/8c07b4c829b4535d820eb97081765054cd8dfc03))
- Widen verify-stress budgets and count reasoning in verify-full's stream check ([d01aafa](https://github.com/noonghunna/club-3090/commit/d01aafaa0703fe3d8a113044425a5bbf8aa2a30b))
- Read vLLM's `reasoning` field and verify off-switches without /props ([5bbe7f8](https://github.com/noonghunna/club-3090/commit/5bbe7f8c64f5e1dbaa3ddcee308156bb8ad08d37))
- ENGINE_FLAGS §§9–10: re-read Strata 0.2.17 and Maya v1.1.70 ([bce68e6](https://github.com/noonghunna/club-3090/commit/bce68e69317bae5ec900fd6660cabef749068129))
- hy4-flash: pass maya-hy4's tensor-parallel settings through (v1.1.70) ([3c9c6cf](https://github.com/noonghunna/club-3090/commit/3c9c6cf96acce9c85a7ed9e7b312416d9289d07a))
- test-docs-slugs-resolve: read the engine guides too ([a80dc83](https://github.com/noonghunna/club-3090/commit/a80dc8393e8da1dec315c510829dfc8da0fb7fef))
- strata-maya: name maya-hy4 in the engine's descriptions ([062f845](https://github.com/noonghunna/club-3090/commit/062f8454c0499ec1956e99d5f88d162faab27e12))
- hy4-flash: give multi3 / multi4 the --tp auto order of Maya v1.1.70 ([1d09f09](https://github.com/noonghunna/club-3090/commit/1d09f09fa4e4ca2848f09f11b0212040a3bab652))
- strata-maya: pin Project Maya v1.1.70 ([6fc64cc](https://github.com/noonghunna/club-3090/commit/6fc64cc2c1209a5a3a1a694207221e4deb1065ca))
- STRATA_MAYA: the title gives DeepSeek's and MiniMax's four-card slugs ([e9a1634](https://github.com/noonghunna/club-3090/commit/e9a16343deb0910285039287254b65459d39c1d1))
- docs, test-omp-setup: gate the gateway and agent clients for a new model ([a5a2df9](https://github.com/noonghunna/club-3090/commit/a5a2df96c5bf3501afb7b16e4baa23a82ed07e1f))
- hy4-flash: reword three claims Maya v1.1.69 made out of date ([9fe6362](https://github.com/noonghunna/club-3090/commit/9fe63622a7dcd886057b60815a1260eaca6e7d9d))
- hy4-flash: record the probed effort ladder and give omp a family ([578c12a](https://github.com/noonghunna/club-3090/commit/578c12a1683cb6db150a7cb0484fa29c5e98a9ee))
- hy4-flash: record the first benches of the dual slugs ([de54580](https://github.com/noonghunna/club-3090/commit/de54580d68a11ffacf3aea67ea70fa20f130b85d))
- hy4-flash: default context 262144 on every slug ([6e36887](https://github.com/noonghunna/club-3090/commit/6e368871a7897799903df78d4089dc5d86038f44))
- Pin Project Maya v1.1.69 ([148b64f](https://github.com/noonghunna/club-3090/commit/148b64f2e5cd2841016f322d781f6fffd1e37579))
- Strata composes: forward the route tail skip and the split CPU share ([4e55e18](https://github.com/noonghunna/club-3090/commit/4e55e1833cadfd1ee1d6bf08ddb01cb545b1c449))
- Pin Strata 0.2.17 ([8dbfead](https://github.com/noonghunna/club-3090/commit/8dbfeadc7fc14332b300b98b234c10caef2edb95))
- engine_config_reads: read evidence from a server split over files ([bb05def](https://github.com/noonghunna/club-3090/commit/bb05defef7b61f39c7125d50371e22e0302a65c3))
- hy4-flash: Maya-L's routed experts include Q5_K on 5 layers ([5aa17eb](https://github.com/noonghunna/club-3090/commit/5aa17eb030b9b06528c9e1845a1c9e62d09851ec))
- hy4-flash: record the single + dual boot and verify-full results ([a95aa9f](https://github.com/noonghunna/club-3090/commit/a95aa9f2cb58ddddbc5a0511c85bf2d2ca90b587))
- hy4-flash: Maya's Hy4-Flash on strata-maya (16 incubating slugs) ([3139116](https://github.com/noonghunna/club-3090/commit/3139116a454c16d46c33ac7ca12d1b0aa152398f))
- strata-maya: pin Project Maya v1.1.68 ([6aa90a5](https://github.com/noonghunna/club-3090/commit/6aa90a5692a20ece0c6d1c0a710a330f06cff286))
- Build Hy4-Flash's maya-hy4 into the Maya image ([c2721ba](https://github.com/noonghunna/club-3090/commit/c2721bae894c32d25379dbe5af4ea4c9185cdb0c))
- Track the QEngine W4A16 import and drafter proposals ([549ec16](https://github.com/noonghunna/club-3090/commit/549ec1623868fa0f02f767ebfbc951a82797ce93))
- strata-maya: add multi4 slugs for DeepSeek UD-IQ3_S and MiniMax Maya-S ([1622185](https://github.com/noonghunna/club-3090/commit/16221856796fc4b40afd370c8852a272aeb8875e))
- weights: clear a recipe folder that holds only bookkeeping ([e462940](https://github.com/noonghunna/club-3090/commit/e4629406187436eb2798a9b54042df75b2270e93))
- ENGINE_FLAGS §10: re-read Maya at v1.1.67 ([5c36511](https://github.com/noonghunna/club-3090/commit/5c36511a698d153ca5bb6e114fdb279be8bbd6cc))
- Count a row only under the names its compose declares ([ff09ca8](https://github.com/noonghunna/club-3090/commit/ff09ca8623340d26bb8fe61f945522747d0adcc3))
- Close the scan and warning gaps a pre-review pass found ([5690307](https://github.com/noonghunna/club-3090/commit/569030787ee0009ff0fbec3cd683f52bf1eb690a))
- Generate one family per route id, not per registry name ([42b7019](https://github.com/noonghunna/club-3090/commit/42b7019b5df3f4f3f3cedd30f55c749743cd286b))
- Give every served alias an override; fail closed on no registry ([042e9fd](https://github.com/noonghunna/club-3090/commit/042e9fd0683ce130db0ace6d00e3481302926d57))
- Resolve fold-target defaults deterministically; validate MODEL_FAMILIES ([4d484a6](https://github.com/noonghunna/club-3090/commit/4d484a6c8654b2876d48a624b7ede3b59d6f8702))
- Refuse an unrepresentable family default and a two-model name ([8f09fb8](https://github.com/noonghunna/club-3090/commit/8f09fb83808690526f96fd2eac43c60fb7936bd1))
- Follow the corrected Strata pair through the flash-next family pin ([8e93d32](https://github.com/noonghunna/club-3090/commit/8e93d32a9556c5bf8cc1bc6300548de44995e2f5))
- Merge effort-metadata-gateway-render into the families branch ([9f1427d](https://github.com/noonghunna/club-3090/commit/9f1427d4401254f53be5165788d657a259ce9dcb))
- Generate the omp FAMILIES from the registry's per-variant effort facts ([ea3ac78](https://github.com/noonghunna/club-3090/commit/ea3ac78f569dd3eeba38b736bcf3eaba79a138da))
- ENGINE_FLAGS: the Maya pin line names v1.1.67 ([c2d5810](https://github.com/noonghunna/club-3090/commit/c2d5810fb5c5f9b8dd86ce1061282d56aed5d033))
- quality-test: drop the boot-log line when no engine was recognised ([1e134aa](https://github.com/noonghunna/club-3090/commit/1e134aac9ab9d4fa8db9ce483c2a6eeb508f5466))
- quality-test run-context: type the engine from /v1/models owned_by when name and image are silent (#2084) ([79ed341](https://github.com/noonghunna/club-3090/commit/79ed341b6ec87980599d939cd1f0fc9c41ee02dd))
- BENCHMARKS: QEngine 1.3.6 Flash-Next on 2x 3090 and 4x 3090 Ti ([df4e1b4](https://github.com/noonghunna/club-3090/commit/df4e1b46187ad318e48236fa1af69f3aa47ae656))
- Docs: QEngine 1.3.6 redraws, 700K cells and a 4-card pptp row ([9cb82c6](https://github.com/noonghunna/club-3090/commit/9cb82c60e98bc49b830f472ed96f57d1b2aafa9f))
- Record ExLlamaV3's no-effort default (xhigh) for Flash-Next ([bc21f3b](https://github.com/noonghunna/club-3090/commit/bc21f3b96a7f915b835a4017812aaa59181ccba9))
- BENCHMARKS: QEngine 1.3.6 thinking pairs from #2096 ([15a43d2](https://github.com/noonghunna/club-3090/commit/15a43d2b48e24243b3665de5685b4c0e59c285e8))
- Report declined needle answers and queued probe rungs as such ([d01c21d](https://github.com/noonghunna/club-3090/commit/d01c21d23c046c54ed7486db97883d68b604f357))
- Forward Maya v1.1.66/v1.1.67's opt-in engine settings ([f8296ed](https://github.com/noonghunna/club-3090/commit/f8296edc4857df94d7a10c2c44e2a1d2a6661eb3))
- strata-maya: pin Project Maya v1.1.67 ([36d1e2c](https://github.com/noonghunna/club-3090/commit/36d1e2c64225a2cc572276ed3b31807b5aa9b29e))
- Pin vllm-stable v0.34.0 ([e08ca4f](https://github.com/noonghunna/club-3090/commit/e08ca4fb3d9ef599d51752e9215dec1ab9cf89e2))
- Retire vllm/qwen38-flash-next-dual and hold it on vLLM v0.33.0 ([dec0e30](https://github.com/noonghunna/club-3090/commit/dec0e30b26f9685375f56b10b6c6d5738672398a))
- vllm: move W4A8 to humming for v0.34.0 ([02ebd54](https://github.com/noonghunna/club-3090/commit/02ebd54edf94f0bc5da15e40842e22a02daafa30))
- vllm: size the KV cache the estimate way on v0.34.0 ([cb53640](https://github.com/noonghunna/club-3090/commit/cb53640ea1572d74542df4c83766263fc574a44b))
- Pin the fold intersection's order-independence ([e109aeb](https://github.com/noonghunna/club-3090/commit/e109aeb2768e817a02bfb226616029db4f298f02))
- State the emit's never-inherit-True in 5d and vllm-stable ([ea776e8](https://github.com/noonghunna/club-3090/commit/ea776e83b4f1da5979dd081a59da740ed92cfa05))
- Accept refuses: [] as the probed-nothing-refused record ([4fe41b0](https://github.com/noonghunna/club-3090/commit/4fe41b0b3e4e8aef702ea5e5d63a25d73d630df7))
- serves_messages: state which engines were CLI-checked end to end ([7003f8b](https://github.com/noonghunna/club-3090/commit/7003f8b8ad46eb2eb8ac461207a5e51df412e3fd))
- Add the effort key to test-registry-json's VARIANT_KEYS ([c04f8c9](https://github.com/noonghunna/club-3090/commit/c04f8c9ce600f9a4a8cc5290fa907d8e74b331d1))
- Correct the Strata flash-next pair: xhigh is nameable on the request path ([f503b9c](https://github.com/noonghunna/club-3090/commit/f503b9cbd4e0534f5f30a82446c1e096db4c2a4d))
- Cross-ref pair facts at load, refuse none-inherit, fix SIGPIPE guard ([0e29973](https://github.com/noonghunna/club-3090/commit/0e299733e4a11ec54a50759d6ff3243b7a02b946))
- Bind FAMILY_MODELS to omp ids, add refuses twin check ([54a7c65](https://github.com/noonghunna/club-3090/commit/54a7c651707563626c1c5462d5a4bb016f10da15))
- All-or-nothing probe budget, drop stale llama none claim, reconcile omp default with refuses ([e9879c0](https://github.com/noonghunna/club-3090/commit/e9879c03287e3556086ba9df1108de2872c6616c))
- Omit refused defaults, union port refusals, gate the probe on the knob ([bd073c0](https://github.com/noonghunna/club-3090/commit/bd073c0738e229fc9799e0dd462f773586aa280b))
- Advertise the nameable effort set, tie llama.cpp claims to the pin ([0f79a79](https://github.com/noonghunna/club-3090/commit/0f79a79f939f50bcd6981538a105baa9f93035e1))
- Require a per-pair none claim, and record only reachable folds ([2c220d9](https://github.com/noonghunna/club-3090/commit/2c220d999d59a11fa908cd620c57899bf9a27595))
- Make the none claim per-pair, and refuse a ladder no family covers ([12a23d8](https://github.com/noonghunna/club-3090/commit/12a23d893f1a15ffe3cc161d426f5ab04977bb94))
- Advertise nothing when composes disagree, and retry a thinking-eaten probe ([0caa1d6](https://github.com/noonghunna/club-3090/commit/0caa1d60b5557e1277a23185a2d17a21ad07fec9))
- Read the effort fold facts from the pair, and let a pair default fill the advertise ([c0d7e7a](https://github.com/noonghunna/club-3090/commit/c0d7e7a37ba66f122f3a3e7f800aff9cb1e168d2))
- Probe the engine's own /v1/messages instead of trusting its name ([89373e4](https://github.com/noonghunna/club-3090/commit/89373e469a5cce8db77c64d0505c433d4d029283))
- Render the effort ladder into the gateway's model_info ([7e5b3d7](https://github.com/noonghunna/club-3090/commit/7e5b3d70aed236700d0f805d36c34f9b171615a0))
- UPSTREAM: track vllm#68184 (extensible KV cache margin on 24 GB cards) ([95f9bf2](https://github.com/noonghunna/club-3090/commit/95f9bf2f790178a855c4a6c8607d58d96549269b))
- UPSTREAM: track vllm#68194 and #68195 (humming W4A8 on v0.34.0) ([71ef572](https://github.com/noonghunna/club-3090/commit/71ef572bbeb3f1e710f9ce87177cfb6c04659df6))
- Make the Maya launchers parse under bash, and guard every launcher ([d2f4046](https://github.com/noonghunna/club-3090/commit/d2f4046461dfe0e4e12059ea16bfdfac3ce3e284))
- guards: a real knob failure exits 1 even when the instrument also failed ([c8ff5c9](https://github.com/noonghunna/club-3090/commit/c8ff5c9d67ad14e3fdb11b692d5ee2af7b0213f8))
- tests: a failed docker compose config is an instrument failure, not a failed knob ([4fbeed7](https://github.com/noonghunna/club-3090/commit/4fbeed783467fd300972cf40a2f2048758b209b8))
- Read every REASONING_EFFORT default form, and refuse a two-model port ([94a57cc](https://github.com/noonghunna/club-3090/commit/94a57cc9c91d22f7ae78ca0d45ba0648f4a1ce27))
- Give every pair fold fact its own evidence, and fix a misleading loader error ([a08d2f9](https://github.com/noonghunna/club-3090/commit/a08d2f97f21e3f5b0f095a58051fb75afc2d92dc))
- Close the guard gaps a second-model review found in the pair scoping ([1411a35](https://github.com/noonghunna/club-3090/commit/1411a35652e080b9d7452c6424b68625f4be99f0))
- Scope the fold and default effort facts to their (model, engine) pair ([2187563](https://github.com/noonghunna/club-3090/commit/218756392dbfa9c16058a02fa42ffa3b921d39cf))
- Correct the YAML null premise in the effort validation text ([066ee9a](https://github.com/noonghunna/club-3090/commit/066ee9aab1c9dc8ecacbbbbde2506b8d1b583fb0))
- Declare the strata and strata-maya wire off switches (measured) ([22a36f9](https://github.com/noonghunna/club-3090/commit/22a36f99f8a24e694e1f079f4a238cfa46834605))
- Harden the effort cache key and the check-6 scans ([261e2ce](https://github.com/noonghunna/club-3090/commit/261e2cee03f51d42a3f4151191f98e97957b3a0b))
- Close round-3 review findings on the effort guards ([3007aab](https://github.com/noonghunna/club-3090/commit/3007aab7a76813b2daee8001b749cd6765640ee0))
- Quote off_switch "none" in engine profiles (r1-1) ([2b3d29b](https://github.com/noonghunna/club-3090/commit/2b3d29bc6ca4a9154dad3295b580e6bd56e21f92))
- Harden effort metadata after GLM review (r1+r2 findings) ([5aedd9c](https://github.com/noonghunna/club-3090/commit/5aedd9ce1391b956671bdec7ef7d2adb4247518b))
- Add single-source effort metadata to profiles (#1951, phase 1) ([690f6fd](https://github.com/noonghunna/club-3090/commit/690f6fda8f0716698aa369f1cbf60d41efa0c611))
- BENCHMARKS + QENGINE.md: 4-bit KV at 1M on the 27B, Flash-Next draw 5, 1.3.6 thinking legs (#2033) ([b600029](https://github.com/noonghunna/club-3090/commit/b600029448d25184a0eb09ac94c72bdfb34e62dc))
- rebench-report: render the thinking-ON quality leg (=on / =both) ([dfa3e8a](https://github.com/noonghunna/club-3090/commit/dfa3e8a88b3685c2c58cc09bd3d9a584ae74d1de))
- deepseek41-flash-dual-maya-xs: context back to 262144 (reverts #2075) ([fc803c2](https://github.com/noonghunna/club-3090/commit/fc803c2cfad24ee4d8c1accafbecf3361898500a))
- Export the GLM tuning knobs under the engine's MAYA_GLM_* names ([4d85eba](https://github.com/noonghunna/club-3090/commit/4d85eba2d3056b8e3824e45cce9cfbd5850365fd))
- Capture before grep -q in test-cpu-moe-split-fit (#1574 race) ([6a41ebe](https://github.com/noonghunna/club-3090/commit/6a41ebe85f3c4d1a3231f0dfbd2510c394e84ce8))
- Fix stale wording found by the ENGINE_FLAGS refresh ([9cedd2d](https://github.com/noonghunna/club-3090/commit/9cedd2d1941dea8b46453e728fff912f0e8ad1bd))
- BENCHMARKS + QENGINE.md: 27B drafter A/B, 4-bit KV pool and 1M on 1.3.6 ([9897600](https://github.com/noonghunna/club-3090/commit/98976006ea0eb9534869175375152d70fa561ac1))
- BENCHMARKS: multi4 Maya-S24 row from #2073 (4x RTX 5080) ([e36e6d4](https://github.com/noonghunna/club-3090/commit/e36e6d4026379b34250d26a7b46cce420f10e5eb))
- guards: map the multi4 maya-s24 slug in test-preflight-cpu-offload, and correct the registry/disk failure messages to 206/209 ([ef2dec8](https://github.com/noonghunna/club-3090/commit/ef2dec8d71d2791c9fca70aafa151df05e5cf392))
- review: port 8207, regenerated slug table, raised the disk counts, filled the engine-doc cell, pasted the printed Quality lines ([ce35808](https://github.com/noonghunna/club-3090/commit/ce3580828351b5944a50c6e66954cbc357114e4a))
- registry: maya-s24 multi4 gains its thinking-ON cell (127/150 pass@1) ([38c93a0](https://github.com/noonghunna/club-3090/commit/38c93a0edb33c3444e94d5ae5808596f0e88cdff))
- BENCHMARKS: QEngine 1.3.6 27B rows and 4-bit KV draws 3-4 (#2033) ([503dda3](https://github.com/noonghunna/club-3090/commit/503dda37d0ffe02702545fdc76d42915970d5011))
- qwen3.8-27b unsloth-iq4xs: pin unsloth's UD 3.1 re-quant (4af51b35) ([4ad85e9](https://github.com/noonghunna/club-3090/commit/4ad85e91b264459aef19d2ed9a3a4fbb0c96a570))
- test-registry-compose-defaults: compare max_ctx with the compose too ([e3cb233](https://github.com/noonghunna/club-3090/commit/e3cb23316327e73b07df986cfd5e3c2d252c3a07))
- glm53-flash-dual-maya-s24: hermesagent's pack token is hm1.0.0 ([6790743](https://github.com/noonghunna/club-3090/commit/6790743150a1cad25db5b91d872985ef5632c900))
- deepseek41-flash-dual-maya-xs: context back to 65536 (#2054) ([ab1564e](https://github.com/noonghunna/club-3090/commit/ab1564e82e673fae4ea424f3e25efc88d7cbb1f4))
- BENCHMARKS: QEngine 1.3.6 rows from #2033 and #2039 (4x RTX 5080) ([6f17980](https://github.com/noonghunna/club-3090/commit/6f179805c4a4dccc59a4b58fca8489b0b49f4496))
- Pin TabbyAPI :cu13 at 47281587 (exllamav3 1.6.7) ([e0fd4ba](https://github.com/noonghunna/club-3090/commit/e0fd4ba919edfe24b21cd75eb5a48134ba44b307))
- BENCHMARKS: eight community rows from four 4x RTX 5080 reports ([608510d](https://github.com/noonghunna/club-3090/commit/608510d4740ea303580bf67f63ba4e3555cbd7c6))
- strata-maya DeepSeek: pass five more maya-ds4 settings through, unset ([93a5bcf](https://github.com/noonghunna/club-3090/commit/93a5bcf46c28bcb475982d2d015de9175286b73d))
- strata-maya: pin Project Maya v1.1.65 ([300cd99](https://github.com/noonghunna/club-3090/commit/300cd997703b870e0bb621d143ac0c9ce26be8bf))
- deepseek41-flash-dual-maya-xs: context 65536 -> 262144 (not booted here) ([dbbbb18](https://github.com/noonghunna/club-3090/commit/dbbbb18805459fa9b3e557423eca9b905edafba9))
- deepseek41-flash-dual-ista-iq2-xxs: context 65536 -> 262144 ([0294ad2](https://github.com/noonghunna/club-3090/commit/0294ad2247d9d9259868787c8a43e2ce7ac064b0))
- ista-iq2-xxs: document the margin boundary above ~90 GB of CPU lane ([52046d2](https://github.com/noonghunna/club-3090/commit/52046d2be1e6a3a2a19bc6590470918129e0bca9))
- BENCHMARKS: five community rows (#2049, #2063, #2065, #2060) ([1217724](https://github.com/noonghunna/club-3090/commit/12177245c97064ef8c65a03893b040855d84c1dd))
- qengine: pass through the opt-in 4-bit KV cache (QE_KV_BITS, FLASH_KV_BITS) ([0aaddc3](https://github.com/noonghunna/club-3090/commit/0aaddc32539050d89e5f35f473ed1104ed33df92))
- Pin QEngine 1.3.6 (upstream stable) ([e40a4fa](https://github.com/noonghunna/club-3090/commit/e40a4fa48d11a7698cbc4af328cb8632ebd60948))
- qwen38-27b-multi4-max: record its first boot (#2060) ([a870c41](https://github.com/noonghunna/club-3090/commit/a870c4177fa80610c5d059c490257fea47736dc2))
- BENCHMARKS: first boot of vllm/qwen38-27b-multi4-max (#2060) ([858200e](https://github.com/noonghunna/club-3090/commit/858200efdc150947091b401004f3c5347cbf2b6f))
- hardware: CMP 170HX 64 GB runs tensor parallel on an x16 link ([a0447ec](https://github.com/noonghunna/club-3090/commit/a0447ec0962d050876617768e946067330402bdb))
- BENCHMARKS: Maya ISTA DeepSeek on four RTX 5080s at TP4 (#2054) ([36ea79f](https://github.com/noonghunna/club-3090/commit/36ea79fc43b70d90ce4b3e80a02c762bcc7a139b))
- BENCHMARKS: Maya DeepSeek TP3 on three CMP 170HX, sm_80 (#2053) ([25479aa](https://github.com/noonghunna/club-3090/commit/25479aa85e89bcf6944232120b9e5f0142f338a7))
- BENCHMARKS: the 5080 Maya rows are power-limited (#2047, #2049) ([069c27a](https://github.com/noonghunna/club-3090/commit/069c27a7092c94258c3f1db5876562bd857aa1e5))
- post-ready-sync: never prune a container that is gone ([1817aae](https://github.com/noonghunna/club-3090/commit/1817aaed8f5196efa107da0a0a7d5bbd54732b83))
- BENCHMARKS: GLM-5.3-Flash Maya-S on four RTX 5080s (#2049) ([1f781e4](https://github.com/noonghunna/club-3090/commit/1f781e4172cbda2df72ffe6f450799ae7e7494cc))
- tests: keep switch-driving tests off the live gateway ([6d8f90d](https://github.com/noonghunna/club-3090/commit/6d8f90d44348d3765b28f47ebe9a83f66953ba9c))
- BENCHMARKS: Maya-XS on four RTX 5080s at TP4 (#2047) ([dae3b1b](https://github.com/noonghunna/club-3090/commit/dae3b1bc0b07724f25653b76b68cbf5f6a1394b5))
- HARDWARE: 5080 power-cap sweeps on QEngine 1.3.5.9, floor to ceiling ([4f2ca29](https://github.com/noonghunna/club-3090/commit/4f2ca29196dff74cef82a1aa398dfac0ca183700))
- strata-maya DeepSeek: pass the uneven TP split through; MMAP_EXPERTS ([809179b](https://github.com/noonghunna/club-3090/commit/809179bba7402718a66a8cc0cf51427006f48a46))
- BENCHMARKS: QEngine 1.3.5.9 rows on four RTX 5080s (#2039, #1999, #2001) ([65eb74e](https://github.com/noonghunna/club-3090/commit/65eb74ee93371016f8a2509bf59b3ad04c7ab95d))
- submit-bench: don't guess a section; match --section literally ([d546d7a](https://github.com/noonghunna/club-3090/commit/d546d7a1d91005b46e5e1a643982c6fe20baf1c9))
- quality-line: stamp benchlocal's agent-reasoning arm by name ([3cc1321](https://github.com/noonghunna/club-3090/commit/3cc13216b303a2f40ef411ee4835e3a1ae19ddda))
- Flash-Next multi3: 8-pack at the slug's defaults from #2011 ([c59e49b](https://github.com/noonghunna/club-3090/commit/c59e49b604b2aba13ec21b6afeac1cb51164d514))
- Advertise the booting model on the gateway during a switch ([d6dd3da](https://github.com/noonghunna/club-3090/commit/d6dd3da24929d2b5618ebaece0dbb67578b7d9d1))
- Docs: restore the QEngine Flash-Next row order; three SGLang rows closed ([bdba49e](https://github.com/noonghunna/club-3090/commit/bdba49e1aea41cbb7d4857058063cb5a8a15c0d7))
- BENCHMARKS: Flash-Next multi3 8-pack from #2011 (effort xhigh, 4 slots) ([3a8603e](https://github.com/noonghunna/club-3090/commit/3a8603e28c3667b9ca39868b2a405115464e528a))
- MiniMax-M3.1-Flash: BENCHMARKS section; single re-measured on v1.1.61 ([ecc30f3](https://github.com/noonghunna/club-3090/commit/ecc30f37ac2dea6cb4b6ed0f41debc992abf80fb))
- bench-agentic: don't grade TTFT growth on replies that arrived whole ([5435262](https://github.com/noonghunna/club-3090/commit/543526254dfc778237b9abacf99348779ed1cf3c))
- run_context: claim no QEngine row when this leg's is missing (#2031) ([0a856ab](https://github.com/noonghunna/club-3090/commit/0a856abf57704c4bd1365b6bd4142fb2db8dc225))
- run_context: record the sampling row of THIS thinking leg on QEngine (#2030) ([382eea2](https://github.com/noonghunna/club-3090/commit/382eea28fd650e1dbecd9d20b1d757085e2c18ea))
- catalog: register files the copy where its compose sits (#2028) ([1a7bbd1](https://github.com/noonghunna/club-3090/commit/1a7bbd179a8daf6a49ba0c871676b320e0da0985))
- exllamav3: source_ref is the pinned image's commit, ea66a3fe ([f92d681](https://github.com/noonghunna/club-3090/commit/f92d681d9b106b41eea3d5182391eab81bbe181b))
- blender-mcp: clear the stale Xvfb lock in the image's CMD ([13a265c](https://github.com/noonghunna/club-3090/commit/13a265ca9bbf83226bb02b264d36fd91fabfc399))
- p2p-validate: skip the fa2-fp8kv-sm86 sidecar when picking an image ([c78b62d](https://github.com/noonghunna/club-3090/commit/c78b62d0c2df3ca5f6719e7e327f7498c75f055c))
- blender-mcp: clear a stale Xvfb lock before starting ([0b8eef8](https://github.com/noonghunna/club-3090/commit/0b8eef8e0f7d603c7380ab141d707c50fb58f639))
- Pin Project Maya v1.1.61 ([6098984](https://github.com/noonghunna/club-3090/commit/6098984347febf8cd512c5e2ed7509e3dee55247))
- Pin llama-cpp-local to llama.cpp v1.0.0 (b12359) ([0d08aa3](https://github.com/noonghunna/club-3090/commit/0d08aa35982f73daf642c03eaa4872dae6d3a8fd))
- Add services/blender-mcp: headless Blender MCP socket for omp/pi/dsh ([47327b1](https://github.com/noonghunna/club-3090/commit/47327b1fbbfc4ca2d0bed84fdef84fa8de901b9e))
- Fix two host-dependent test failures (TMPDIR under $HOME, no node) ([d2d89c2](https://github.com/noonghunna/club-3090/commit/d2d89c21f3d73c49ef64de1a74d9d871014edbe6))
- hf_fetch: verify plain files against their git blob SHA-1 (#1983) ([1b455da](https://github.com/noonghunna/club-3090/commit/1b455da9e81c69fd5b8ed520ed518bfdbd87292e))
- SGLang: allow custom all-reduce over NVLink only (#2008) ([ceb0674](https://github.com/noonghunna/club-3090/commit/ceb06745723f89a3119bd068fd0eae4723b0187f))
- c3: put multi3 in the default ladder now that QEngine is MIT ([3220c85](https://github.com/noonghunna/club-3090/commit/3220c856aa76e08b8e8df3675a62d355412771be))
- Maya-L and Flash-Next multi3: community results (#2007, #2011) ([d6693c2](https://github.com/noonghunna/club-3090/commit/d6693c208a9f5634b40dfc99f0b0145a0afda7ac))
- Fix five tool problems from community reports (#2006 #2011 #2008) ([a252f5b](https://github.com/noonghunna/club-3090/commit/a252f5b25a6ce7b3390c8a785c5ec8a02149ef85))
- QEngine 1.3.5.9: boot results on both dual slugs ([8e929f4](https://github.com/noonghunna/club-3090/commit/8e929f4386a6bb0a370a8ea141a4bc85f7ab9b12))
- Pin QEngine 1.3.5.9 (upstream stable; contains 1.3.5.8) ([821ba98](https://github.com/noonghunna/club-3090/commit/821ba9804cd85feeee1315a99320d6726d25831e))
- UPSTREAM: vllm#58402 / #54467 also block #2013's reasoning-leak fix ([17bba1f](https://github.com/noonghunna/club-3090/commit/17bba1ff3b09cf674d4cbb32e0a9c89272422fcd))
- serve-cockpit: import Path before looking for a brought repo's MTP draft ([0c248ad](https://github.com/noonghunna/club-3090/commit/0c248ad9ca1775b5d97caa8c010792b8de42752f))
- Address review: finish the Best-for line, name the measuring rig ([dbfa6ec](https://github.com/noonghunna/club-3090/commit/dbfa6ecad7009ffb98c5cff0e34113fab31e2ca0))
- Measure strata-maya/glm53-flash-dual-maya-s24 on this rig ([f923282](https://github.com/noonghunna/club-3090/commit/f923282a6b451f9d26f613a658ca67faab74db84))
- Add strata-maya/glm53-flash-dual-maya-s24 (GLM-5.3-Flash Maya-S24) ([f522088](https://github.com/noonghunna/club-3090/commit/f522088a3f54243a8686ebd15dc86bab47de4cdf))
- BENCHMARKS: Flash-Next multi3 on 3x 3090 and Maya-L cross-rig (#2011, #2007) ([29163e3](https://github.com/noonghunna/club-3090/commit/29163e3f0f7549347addf13506080712ce241065))
- QEngine 27B multi slugs: the measured vision cost (#1999, #1953) ([7b8d4f7](https://github.com/noonghunna/club-3090/commit/7b8d4f7e1a99ad4b6697c5af8334af2cc4c632a5))
- BENCHMARKS: 27B three-card vision cost and a driver-refused arm (#1999, #1966) ([3029a6a](https://github.com/noonghunna/club-3090/commit/3029a6a752baa39a1251d80b4b80416684badd92))
- QEngine multi slugs: Requires-min-vram-gb 24 -> 16 (#1999) ([a1b47c5](https://github.com/noonghunna/club-3090/commit/a1b47c577332a5408ff65a33bdef3494ed5c4c80))
- BENCHMARKS: QEngine 1.3.5.7 community rows from #1999, #2001, #1966 ([b23ac98](https://github.com/noonghunna/club-3090/commit/b23ac983fd2ea72f30d9e7e13b4874c5e137c39a))
- QEngine docs: correct the 27B TP=3 note, pp vision, small cards ([8d46685](https://github.com/noonghunna/club-3090/commit/8d466852841d532e81ebe988dffe4a270a7c4a90))
- w4a8-inc-moe: port to vLLM 0.33.0 ([dabfe70](https://github.com/noonghunna/club-3090/commit/dabfe70d77cf72c4a4cc3211cf0c92083926db2b))
- fa2 envelope: drop the 2048 prefill-chunk cap, keep max_k ([7542948](https://github.com/noonghunna/club-3090/commit/754294870662a9d00b436a9c3aee6630776f708b))
- Maya-XS: refresh the header's Caveats and status_note from #1989 ([eeabc2f](https://github.com/noonghunna/club-3090/commit/eeabc2f15bd2d5cb0a6bfc7f95ef83f2e124e508))
- BENCHMARKS: Maya-XS pinned arm (DS4_RAM_MARGIN_GB=0) from #1989 ([1d10361](https://github.com/noonghunna/club-3090/commit/1d103615ec565e41cb5c524fe559fecda07739ba))
- Pin HyperQwen :sha-3d6c954 (vLLM 0.33.0 base) ([f99cc32](https://github.com/noonghunna/club-3090/commit/f99cc32ce306feb0d64774579e19a1b8427b7dd7))
- Pin vllm-stable v0.33.0 (torch 2.14) with the FA2 sidecar from our fork ([7a9afe5](https://github.com/noonghunna/club-3090/commit/7a9afe57e1876cebaed15e0213900dcd5e8e4a4d))
- Pin TabbyAPI :cu13 at ea66a3fe (exllamav3 1.6.6) ([a453209](https://github.com/noonghunna/club-3090/commit/a4532099744665ab4b2a8ffb6ffde491c9077b7a))
- Pin fa2-fp8kv-sm86 v0.1.0 (Anton's mixed-prefill fix) ([ce32329](https://github.com/noonghunna/club-3090/commit/ce32329176e7893c9040b3e684e058a67adc5ceb))
- BENCHMARKS: Maya-XS on v1.1.57, soak PASS and both 8-pack legs (#1989) ([f6a7733](https://github.com/noonghunna/club-3090/commit/f6a7733748f2e4fd9aa87e460bcd5efb1eff1620))
- Docs: Flash-Next TP4 decode-path arms (#1966), 5080 draw per cap (D#86) ([775e4ca](https://github.com/noonghunna/club-3090/commit/775e4ca7d2f089a430482c84c1fdeb3d24272729))
- QEngine multi-card: Flash-Next at 16 slots, forward QE_NUMA ([ec4f90d](https://github.com/noonghunna/club-3090/commit/ec4f90ddf90d0b36772d396db782e7d8634b2f14))
- Add QEngine multi3 and multi4 slugs for Qwen3.8-27B and Flash-Next ([37f0b1e](https://github.com/noonghunna/club-3090/commit/37f0b1e81574ea212da174b87e0b7e2fc64888aa))
- BENCHMARKS: Maya-XS rebench-full from #1989 ([2fc4686](https://github.com/noonghunna/club-3090/commit/2fc46866961ef2cfa49cf3b9c452ed145acbe575))
- HARDWARE: add the 4x RTX 5080 power-cap sweep from D#86 ([927de71](https://github.com/noonghunna/club-3090/commit/927de719157076d27c2a6092cd7aea118ea270c0))
- maya-xs: say what separates 74.1 GB from 74.5, and scope the 4-minute check ([4132d33](https://github.com/noonghunna/club-3090/commit/4132d33fe380f93ee17b1eafef392a19f896b5e1))
- maya-xs compose: name it dspark.yml, not base.yml ([fa5df0f](https://github.com/noonghunna/club-3090/commit/fa5df0f8886bba935ab8e0e44abcc6e940be987a))
- maya-xs compose: follow the strata-maya pin to v1.1.57 ([7749fe6](https://github.com/noonghunna/club-3090/commit/7749fe64e54f99d3d093d0463a63087dabe2ba66))
- tests: stop two guards depending on the rig they run on ([fb49e20](https://github.com/noonghunna/club-3090/commit/fb49e20b197674c55299dc592b014ed058c9f8d4))
- Pin QEngine 1.3.5.7, upstream's stable release ([972f7f4](https://github.com/noonghunna/club-3090/commit/972f7f45ba865dd108c65fb8cd9c564df1037b90))
- Record #1966's decode-path arms on four RTX 5080s ([7bad369](https://github.com/noonghunna/club-3090/commit/7bad3693aa2e2ef627f0057df9f4c770b8e3912c))
- BENCHMARKS: fill bpx03's QEngine 1.3.5.5 row from #1979 ([ddbc346](https://github.com/noonghunna/club-3090/commit/ddbc3463468f7f8a8bb283fc0cf390a7a7f745f0))
- QEngine 27B: drop the CUDA-graph caveat, add #1979's full gate ([bdaa96d](https://github.com/noonghunna/club-3090/commit/bdaa96d63539ff21dd38cd6591febe9a59b3be1c))
- maya image: require pack_gguf.py --engram in the build checks ([45e9548](https://github.com/noonghunna/club-3090/commit/45e95482c664e27240d9eb89caa877ed11e2fb6f))
- CONTEXT catalogue: address review (setup_only, docs, prepare no-ops) ([1722e54](https://github.com/noonghunna/club-3090/commit/1722e54597d4baa6e962dbbd26956ac139134a22))
- launch settings: catalogue CONTEXT for the Strata and Project Maya slugs ([b712fe5](https://github.com/noonghunna/club-3090/commit/b712fe5912abfd48253c5339edd3232ea057946b))
- Pin Project Maya v1.1.57 ([86b2c62](https://github.com/noonghunna/club-3090/commit/86b2c62333ad729e93bba87f3e69ba793a41e153))
- Pin Strata 0.2.13 ([6b4137e](https://github.com/noonghunna/club-3090/commit/6b4137e26252b1f8a1ce29250fb099d3fb0f0328))
- ds4 config guard: files_of() and pack() gained the Engram folder ([901b0ea](https://github.com/noonghunna/club-3090/commit/901b0ea1d11cc57b4567e4b9a75e6f380e707e6c))
- Add strata-maya/deepseek41-flash-dual-maya-xs (Maya-XS v2, 92 GB host) ([2c01285](https://github.com/noonghunna/club-3090/commit/2c01285969d45363c14a16bf7a456e6de067a0b0))
- hf_fetch: a 40-hex x-linked-etag is a git blob SHA-1, not a SHA-256 ([92b12a0](https://github.com/noonghunna/club-3090/commit/92b12a06c24c9fb23db15bdd82486f24ac84c293))
- Pin QEngine 1.3.5.6, upstream's stable release ([f7c9c67](https://github.com/noonghunna/club-3090/commit/f7c9c67cb4f7188e61ca369ce0d91045a131ee77))
- quality-test: don't send REASONING_EFFORT on a --no-thinking leg ([ee9bbea](https://github.com/noonghunna/club-3090/commit/ee9bbeaceee0ad6b2b6f0539a43f028731bbbea0))
- BENCHMARKS: #1966 forced-leg quality, KV and QE_P2P=0 on the 5080 rows ([fa0384f](https://github.com/noonghunna/club-3090/commit/fa0384f76e9e526856c1077a8e3eec433173c22c))
- BENCHMARKS: community QEngine 1.3.5 width runs on 4x RTX 5080 (#1966) ([3e39589](https://github.com/noonghunna/club-3090/commit/3e3958933f20205a23a243f0d08b2baceb2c61af))
- BENCHMARKS: community rebench of the UD-IQ4_XS Strata dual (#1974) ([763e8d3](https://github.com/noonghunna/club-3090/commit/763e8d3ccde9a5125cc0579da33dc5c60bf0e1d7))
- QEngine: community 1.3.5 transport results and Hazelhof's width rows ([6bb5fe0](https://github.com/noonghunna/club-3090/commit/6bb5fe02ab2ceb4db5d0193d165c10b6f83ebfc1))
- Strata: drop the PLE-lock hang caveat, fixed since 0.2.10 ([3682c33](https://github.com/noonghunna/club-3090/commit/3682c33fe962dccb4aa91c6ebe2d6cc777940ccf))
- Pin Strata 0.2.12 (upstream's 0.2.12-cuda13, engine 0.1.58) ([46c3fa9](https://github.com/noonghunna/club-3090/commit/46c3fa91e2950ba12dba6559519aebd12eed9b94))
- Pin QEngine 1.3.5.4 (upstream-experimental) ([1e89038](https://github.com/noonghunna/club-3090/commit/1e8903877a6680dfe67cffa1c0ffe199bf21a79a))
- strata-maya pin line: cite the session-level draft acceptance ([291ccc0](https://github.com/noonghunna/club-3090/commit/291ccc00d2c20b4fe6a8b4711bf587be401bee0d))
- Pin Project Maya v1.1.56 (strata-maya @3cf8d5dd) ([5c2237f](https://github.com/noonghunna/club-3090/commit/5c2237f187f1cfd064fce157dc188b6cd5331de2))
- QEngine Flash-Next: KV_OFFLOAD_DISK turns on its disk cache (1.3.5.3) ([29630be](https://github.com/noonghunna/club-3090/commit/29630be649b94205293abf8711494da9d8a583a5))
- Pin QEngine 1.3.5.3 (upstream-experimental, at the maintainer's call) ([5bd019b](https://github.com/noonghunna/club-3090/commit/5bd019b5e96da24d05093065e1c1899bf24eb153))
- Strata: slugs for Unsloth's Dynamic v3.1 UD-IQ4_XS and UD-IQ3_XXS ([835137c](https://github.com/noonghunna/club-3090/commit/835137cb4afc61f83e30d22635c9ed9fdc5d76e9))
- Pin HyperQwen :sha-6ab9bd0 (commit 6ab9bd05, vLLM 0.32.0) ([d7a2ea5](https://github.com/noonghunna/club-3090/commit/d7a2ea57797634746be633e415cdb4d55f5f4121))
- strata-maya: prepare v1.1.56 (GLM INT8 KV default, MAYA_GLM_P2P) ([a0eddbb](https://github.com/noonghunna/club-3090/commit/a0eddbbe00e8acbea450583ca4d504399d54247c))
- QEngine 27B: forward QE_GRAPH_RESERVE_MB; note our QE#19 timings ([e226db5](https://github.com/noonghunna/club-3090/commit/e226db5a22661a8e862fa4ab6e236c0a1148d6e6))
- bench/report: read QEngine 1.3.5's own decode-path line ([e9aa7a3](https://github.com/noonghunna/club-3090/commit/e9aa7a39208803bf8964387445fb670214fa6c04))
- Pin QEngine 1.3.5; forward its new settings ([6cb60c7](https://github.com/noonghunna/club-3090/commit/6cb60c7307ba3d2889e3695501da804246407ae9))
- strata_config: create forget's temporary file 0600 ([708b4a4](https://github.com/noonghunna/club-3090/commit/708b4a4c6e5263ebbe51fb6ea51478184c170a7b))
- strata: clear our flags from 0.2.11's launch config; rope from context ([5b8e321](https://github.com/noonghunna/club-3090/commit/5b8e321945334fa3a349035f0bc4308d78f3375e))
- strata: forward 0.2.11's PCIe-share and 0.2.10's penalty switches ([aac37df](https://github.com/noonghunna/club-3090/commit/aac37dfb192789eb440719a28da0cb2aaea15e14))
- UPSTREAM: QEngine #19, decode transport follows peer access ([3862aee](https://github.com/noonghunna/club-3090/commit/3862aeea9e9e1191a50d1c8342ad1157d2609c15))
- litellm-sync: the live alias stands down against any route named live, not just a serving slug ([84d9f2d](https://github.com/noonghunna/club-3090/commit/84d9f2d4ffb06ef73db8f069d09a8e4514d524df))
- tests: close the final GLM round on the live alias ([8af0467](https://github.com/noonghunna/club-3090/commit/8af04678d4273f20e77092a3b1bc660345009aaf))
- tests: render the suite through a C3_LITELLM_RUNTIME seam, never the watched file ([4f41bad](https://github.com/noonghunna/club-3090/commit/4f41bad8dcabda0d82fcde29f5b0470cee67546d))
- live alias: stand down against a real slug named live; honest empty-block marker ([15a1ac5](https://github.com/noonghunna/club-3090/commit/15a1ac54f7da0f00c6b227e6af58ad9de955acca))
- litellm-sync: render a live alias route so the club-live alias resolves at the gateway ([6a9c59e](https://github.com/noonghunna/club-3090/commit/6a9c59e01b7068a8630ea2afe8eb2a95f888738c))
- c3: a Catalog Start next to other models names its cards (#1939) ([b861d19](https://github.com/noonghunna/club-3090/commit/b861d19697a3c12a57beeb87dcce4fac44be9a9d))
- Pin Strata 0.2.11 (upstream's 0.2.11-cuda13, engine 0.1.57) ([2af8aed](https://github.com/noonghunna/club-3090/commit/2af8aed30b6b30e85ef05b33158801a26c7a384c))
- c3 Add as pod: also on the serving slug's card; free-port check fixes ([b936750](https://github.com/noonghunna/club-3090/commit/b9367501cdea29292f77aae361c922f5b1ea9355))
- c3: Add as pod from the Catalog serve card (#1939 §4) ([b1ddf4f](https://github.com/noonghunna/club-3090/commit/b1ddf4f1210b110c7fcdf5a77b9b7822a914a7a6))
- omp-setup --auto-switching: warn when no litellm container runs here ([553173a](https://github.com/noonghunna/club-3090/commit/553173ad88eb078a75bdcf5595146a83e88ff7d6))
- omp-setup --auto-switching: stop when the gateway isn't on this machine ([bc58f67](https://github.com/noonghunna/club-3090/commit/bc58f6726fe8c8ef9972e324ed6c724781adfbbd))
- test-omp-club-live: isolate CLUB3090_CONFIG_DIR like every test ([f40c1d7](https://github.com/noonghunna/club-3090/commit/f40c1d75f56f4cae73272289f94e69cf1ea8571d))
- Merge #1949 (eddietheengineer): omp club-live alias that survives every switch ([#1949](https://github.com/noonghunna/club-3090/pull/1949) by @wasifbasharat)
- club-live: honest rig-down status, corrupt-settings warning, family sanitizing ([6340ca9](https://github.com/noonghunna/club-3090/commit/6340ca9498125264afb0a428db3c8a0dd4688451))
- club-live: create the settings tmp at 0600 ([53bf46a](https://github.com/noonghunna/club-3090/commit/53bf46a994c5bed2a68a832bee46a19cbc9632ad))
- club-live: re-register on any settings change; test the untested paths ([da1f4b8](https://github.com/noonghunna/club-3090/commit/da1f4b88938bd4ed3fe8c87918956d767f49d273))
- club-live: GLM round-3 minors — chmod-before-replace, watcher re-arm, test hardening ([5c6a268](https://github.com/noonghunna/club-3090/commit/5c6a2686d9bc10fd4bd1cd31f43c546d5208194b))
- club-live: fail-closed alias + club-live.json settings (review rework) ([c4e2687](https://github.com/noonghunna/club-3090/commit/c4e2687e8d617e3da9a133f5c781377245aae132))
- omp-setup: --auto-switching installs the live alias end to end ([13f9ebe](https://github.com/noonghunna/club-3090/commit/13f9ebe46cdb0d30fb6de4f77249ee05b9c9734a))
- omp: club-live extension — a modelRoles alias that survives every switch ([62686be](https://github.com/noonghunna/club-3090/commit/62686bee4e142af8b564921098aeb983dd96f08d))
- BENCHMARKS: Hazelhof's QE_P2P on/off A/B on 4x RTX 5080 (#1952) ([2925e0a](https://github.com/noonghunna/club-3090/commit/2925e0af65f511ec5a9adcc7127b466978c890a5))
- BENCHMARKS: Hazelhof sm_120 row, the 90K prefill gap was load ([f8e25ae](https://github.com/noonghunna/club-3090/commit/f8e25aeb1d26b8b7b0044c9d6896d3f791f6834d))
- estate boot --parallel: write the whole error to the instance log ([8d88b40](https://github.com/noonghunna/club-3090/commit/8d88b402eca804d5fcf1bbced2143168b7ca8b2e))
- BENCHMARKS: QEngine on 4x RTX 5080, the on-rig rerun (#1942) ([0cb41e8](https://github.com/noonghunna/club-3090/commit/0cb41e85be503a53108f0e69bc010938e85d7edc))
- c3: no autodetected Doctor without a target; Force keeps plan fields (#1939) ([bf85374](https://github.com/noonghunna/club-3090/commit/bf85374a65b7b9ad2051f9ef16f5cf83d53a3977))
- c3: compare the serving probe with the detected engine's slug ([07af982](https://github.com/noonghunna/club-3090/commit/07af98247910d26df466c016052cf2ccd3ddb2f0))
- c3: every model on the rig in one list, and one target (#1939) ([565fe78](https://github.com/noonghunna/club-3090/commit/565fe7858441795f7826c2a420fa82bbb0e35f6d))
- c3: the reconcile gate knows which card each model is on (#1939) ([197eee6](https://github.com/noonghunna/club-3090/commit/197eee60d1846bea02a83200c5b32c30348db7f2))
- litellm-sync: never rewrite a mounted config that isn't ours ([ded11d8](https://github.com/noonghunna/club-3090/commit/ded11d867be22f3ee7020ae07b357866789199a9))
- BENCHMARKS: #1944, QEngine Flash-Next vs vLLM 27B dual-fast on one rig ([c837bb9](https://github.com/noonghunna/club-3090/commit/c837bb9d0f9df426915077e0d16b8e4b0daddda8))
- BENCHMARKS: QEngine Flash-Next on 4x RTX 5080 (sm_120, TP4), #1942 ([204025b](https://github.com/noonghunna/club-3090/commit/204025bb2912faf0f8265cfff2464b107cd725e9))
- UPSTREAM: keep the QEngine rows in one table ([be56dd1](https://github.com/noonghunna/club-3090/commit/be56dd199758423354a4b35f1caddf990408c432))
- UPSTREAM: QEngine #10, #14 and #15 ([5293da4](https://github.com/noonghunna/club-3090/commit/5293da4cdc465a16efda5e133c9d9a0a36b6640c))
- Pin llama-cpp-local to llama.cpp v0.9.0 (b12110) ([247f4c5](https://github.com/noonghunna/club-3090/commit/247f4c5c4aee14b15266740e5e53ac460f2ac837))
- QEngine 27B: KV_OFFLOAD_DISK turns on QEngine's disk cache ([3582330](https://github.com/noonghunna/club-3090/commit/3582330c21bffcc9b08dfdeb4ead392f38e7ba8e))
- c3: run the soak button in continuous mode ([db36ec2](https://github.com/noonghunna/club-3090/commit/db36ec28e0ca6c90816fcf73e554dd9b7c899864))
- c3: make the run ladder labels match what each step runs ([0fea4fa](https://github.com/noonghunna/club-3090/commit/0fea4faa531647dd49e7c0c4c7a5f9290ed98ab5))
- Fix stale test check counts and timings in docs ([de4d3ce](https://github.com/noonghunna/club-3090/commit/de4d3ce8d44bea14e693ba708ad573050a418ba7))
- Maya docs: its Docker recipe, and the web page's delete routes ([bd18bdf](https://github.com/noonghunna/club-3090/commit/bd18bdfa296b11bca491cddf0abca9e4dedad26b))
- Forward DS4_FLOW_COPY_DMA to the DeepSeek slugs ([6a966cf](https://github.com/noonghunna/club-3090/commit/6a966cf2a7b8cbad8fd5822cca48d920ea893482))
- Pin Project Maya v1.1.53 ([610c03c](https://github.com/noonghunna/club-3090/commit/610c03c9b587a3ca8394e58cfe7f2582913f7545))
- concurrency-probe SWEEP: set each slug's own slot setting ([c2b6b9b](https://github.com/noonghunna/club-3090/commit/c2b6b9ba1aa1c26368290dd61ebe14d9614569fa))
- concurrency-probe SWEEP=+SLUG=: probe the slug it boots ([85e84cf](https://github.com/noonghunna/club-3090/commit/85e84cfe3e1ddeabd471847ef023ee232462daed))
- Pin the numeric locale: dot decimals whatever the user's locale ([028ba55](https://github.com/noonghunna/club-3090/commit/028ba55f89b735c3e7098b6cc490648f64192f93))
- qengine Flash-Next: caveat for single-stream decode after several conversations ([c427383](https://github.com/noonghunna/club-3090/commit/c427383455c696977ae2bdf57f50267efa1ad900))
- registry: QEngine slugs' status notes name the 1.3.4.3 pin ([1d6af97](https://github.com/noonghunna/club-3090/commit/1d6af97c127484391ee00f57dd3de714a084e2c7))
- concurrency-probe: gauge last sample stands in for a missing log line ([e91c96b](https://github.com/noonghunna/club-3090/commit/e91c96b3ad6730172713499660706e2196b0cfe9))
- Read every engine's gauges, QEngine's offload and spec, TabbyAPI's KV ([b80f0b4](https://github.com/noonghunna/club-3090/commit/b80f0b40fc76139154460ec8a51ea4157b3065fd))
- Cover TabbyAPI, vLLM derivatives and QEngine/Maya in the tooling ([c5b0e01](https://github.com/noonghunna/club-3090/commit/c5b0e0193376ace9751349e8fd5ab65715d077a2))
- SGLang composes: drop the dead SGLANG_ENABLE_UNIFIED_RADIX_TREE export ([e882f3a](https://github.com/noonghunna/club-3090/commit/e882f3a844b49371e3e57f25145a27023be3b29e))
- Name a host-run Strata or Project Maya from its /props build_info ([dcf8d00](https://github.com/noonghunna/club-3090/commit/dcf8d0072b90a9c07922f9f89e26d6f1da5b301b))
- BENCHMARKS: cristianflorett's bare-metal Maya DeepSeek on three 3090s ([ac23f8b](https://github.com/noonghunna/club-3090/commit/ac23f8b5cbecca315d6429187f4fd5099077c0d5))
- Pin Project Maya v1.1.51; forward DS4_RAM_MARGIN_GB to the DeepSeek slugs ([cc84ed4](https://github.com/noonghunna/club-3090/commit/cc84ed40c47edb8d8ec091dad50bad0d53a33cb6))
- DeepSeek-V4.1 UD-IQ3_S: 8-pack quality, both legs ([2b14554](https://github.com/noonghunna/club-3090/commit/2b145544652bc52fd2758697ccaf5821c17923f9))
- UPSTREAM: dual-superfast booted on v0.5.23 ([f1cb29f](https://github.com/noonghunna/club-3090/commit/f1cb29f6bd6ab105d9b6180d01d311a03d029310))
- UPSTREAM: link the SGLang PRs in the v0.5.23 pin row ([b8aabbc](https://github.com/noonghunna/club-3090/commit/b8aabbc718e87eb78f92b6f6e88aa2fe054dfcfc))
- Pin SGLang v0.5.23 (sglang-stable) ([0b41c20](https://github.com/noonghunna/club-3090/commit/0b41c207120db7ec21471f45b52f3a6e57c5c4dd))
- Pin QEngine 1.3.4.3; wire the effort map into QE_THINKING_BUDGET ([49d995f](https://github.com/noonghunna/club-3090/commit/49d995faa74c57a58a708204adf77a8e6c865195))
- QEngine Flash-Next: bench on 1.3.4.2 + new weights; host RAM 88 -> 94 GB ([23e734c](https://github.com/noonghunna/club-3090/commit/23e734c0e75c67a135f37d150de45016bdf0acdd))
- UPSTREAM: track the FA2 fp8-KV build request for vLLM 0.33.0 ([6c8c272](https://github.com/noonghunna/club-3090/commit/6c8c2728e075dce18f5a3af765a5169d569bfcc4))
- Pin Project Maya v1.1.50; note its model API in the composes ([8275b8d](https://github.com/noonghunna/club-3090/commit/8275b8d5e222ce87e0585f7ed71f332e373e15ee))
- litellm-sync: advertise the engine's real output ceiling, not a flat 32768 ([a6b4c6f](https://github.com/noonghunna/club-3090/commit/a6b4c6f7c8fd27061bba1272d12f260f3c7b590d))
- Pin QEngine 1.3.4.2; Flash-Next on QEngine's new default weights ([0374acf](https://github.com/noonghunna/club-3090/commit/0374acf13e612c7e1416927b8cbb412cf36e93bc))
- Add strata-maya/deepseek41-flash-dual-ud-iq3-s (UD-IQ3_S, no drafter) ([bf8ff5a](https://github.com/noonghunna/club-3090/commit/bf8ff5abfe0b91101bd3020edd2ba3a0eb434ede))
- Pin Project Maya v1.1.48; forward MAYA_MODEL_MANAGEMENT ([87c60b8](https://github.com/noonghunna/club-3090/commit/87c60b88f5e8b8279435428b13b2d8702860ecc2))
- UPSTREAM: track bpx03/QEngine#4 (effort-mapped thinking budget) ([0071934](https://github.com/noonghunna/club-3090/commit/0071934824a1176d12ae1cfff967efc253653f7c))
- Pin QEngine 1.3.4 ([5146f70](https://github.com/noonghunna/club-3090/commit/5146f70d15115d59e80fd623ea2f1150b2c32b24))
- Flash-Next on QEngine: default to 8 slots; probe names QEngine knobs ([a80be99](https://github.com/noonghunna/club-3090/commit/a80be991466eaecff4e28775f6858fbb8fdf1993))
- BENCHMARKS: eddie's QEngine 1.3.3.1 Flash-Next defaults run (#1905) ([927a7bb](https://github.com/noonghunna/club-3090/commit/927a7bb7398468b3b718e8733165c845c71d5bc3))
- Pin QEngine 1.3.3.1 ([b0ff8ae](https://github.com/noonghunna/club-3090/commit/b0ff8ae64c9dc4ac3cdf83b14d8990224ae5b69d))
- BENCHMARKS: move the QEngine Flash-Next table into the Flash-Next section ([6b1aebe](https://github.com/noonghunna/club-3090/commit/6b1aebe9803856c521e6996cb73c6c32e9abba21))
- BENCHMARKS: tjengbudi's Swift 1.5 Flash-Next on three 3090s, patched vLLM ([032df6b](https://github.com/noonghunna/club-3090/commit/032df6b90e13f427154aa58b3d1453092bde5fb0))
- BENCHMARKS: add #1900's same-release 131K vs 524K rematch to the YaRN row ([c4ddcfb](https://github.com/noonghunna/club-3090/commit/c4ddcfb93605ea19e226b6e2611b8aac5a2c50d2))
- Pin Project Maya v1.1.46 ([ac7d1d5](https://github.com/noonghunna/club-3090/commit/ac7d1d52ccbc12e74e1aae0c734e375f96b2be3b))
- Pin QEngine 1.3.3 ([c79e3a4](https://github.com/noonghunna/club-3090/commit/c79e3a4ec7176d7f7725ff532758f7d1edfd06cc))
- BENCHMARKS: eddietheengineer's Strata 0.2.9 run at 524288 + YaRN x2 ([b7ad55e](https://github.com/noonghunna/club-3090/commit/b7ad55e36db083a96089b086c59b1e34512bfad1))
- Soak gates: repair the coverage check's sed, extract preflight.sh ([756ec30](https://github.com/noonghunna/club-3090/commit/756ec3045d6ce6374ee88d8f6764ca4bb2cd0e18))
- Soak: a reply sent whole is not a canvas turn ([a47fb3d](https://github.com/noonghunna/club-3090/commit/a47fb3d0d27b23c656800e108b2829aa4ac24e7c))
- BENCHMARKS: TreyThomasCodes' QEngine 1.3.2 27B dual run on NVLink ([04947b7](https://github.com/noonghunna/club-3090/commit/04947b76af5d817e8cb11e5ecf3298bbae2d30ee))
- deep-context-probe: find the endpoint as the other serving scripts do ([b501569](https://github.com/noonghunna/club-3090/commit/b5015698c250271ef670305d8a94f9528ca59540))
- Find benchlocal-cli in ~/.local/bin; rebench checks it before starting ([0dfb8b2](https://github.com/noonghunna/club-3090/commit/0dfb8b24b31f5cd847d25def872715428658e583))
- UPSTREAM: credit eddietheengineer for filing Strata#4846 ([3c42894](https://github.com/noonghunna/club-3090/commit/3c42894e1e141c6c6479e363ec40a3934e531d90))
- Promote qengine/qwen38-27b-dual to Production w/ caveats ([c205489](https://github.com/noonghunna/club-3090/commit/c20548908bce757695b979c6fcd6ff7b5c1e6050))
- quality-test: keep the bearer key off command lines ([ac660cc](https://github.com/noonghunna/club-3090/commit/ac660cc495bff87441b3a14e762d7eefddfb4dea))
- Probes: URL from CONTAINER=, MODEL from the endpoint ([85a8f83](https://github.com/noonghunna/club-3090/commit/85a8f83b5f7dfe17d1960a1bee42694e94f660ea))
- Rebench report and bench capture for engines other than vLLM ([2c543a6](https://github.com/noonghunna/club-3090/commit/2c543a60cd2c1985a4b0fa712359d4b5f9516e04))
- Soak gates: take origin/master's whole scripts/lib for the baseline ([ff9bd55](https://github.com/noonghunna/club-3090/commit/ff9bd55c9df506b1435060ba80a6322f59985d31))
- UPSTREAM: row for Strata#4846 (PLE arena-wait registers with the lock held; host hangs) ([29cbb04](https://github.com/noonghunna/club-3090/commit/29cbb04bf720dab1a1910b54a314626c9c689e1f))
- QEngine Flash-Next: forward FLASH_QSA_PIPE_CE for FLASH_COMM=ce ([28b83ed](https://github.com/noonghunna/club-3090/commit/28b83ed3ec92b04adae3b884e85181836f1fa2c5))
- strata: split the two PLE-to-RAM paths in the docs (review #1888) ([e0164f0](https://github.com/noonghunna/club-3090/commit/e0164f08eb7faa103a518476748d23e9957913e4))
- rebench: hand soak-test.sh the session count it reads ([55ee381](https://github.com/noonghunna/club-3090/commit/55ee38190a2bd4bb5369d05b14142f9c592aa130))
- BENCHMARKS: name the moe-cache Flash-Next slug in its first row ([83bb73e](https://github.com/noonghunna/club-3090/commit/83bb73effe10008212c5ebf027cebd2168ce02cd))
- BENCHMARKS: dgaglioni's moe-cache Flash-Next dual run under ESXi ([294f8b2](https://github.com/noonghunna/club-3090/commit/294f8b2fcc3d6f61279097dd40b9845aa26d6d96))
- quality-test: count a 401 from a keyed engine as reachable ([41eb0c3](https://github.com/noonghunna/club-3090/commit/41eb0c3522608663d9e816695b367ec658dad87f))
- strata: forward STRATA_PLE_AUTO_RAM on all five composes; docs for the PLE flaw ([e1994ce](https://github.com/noonghunna/club-3090/commit/e1994cef0f6342a469e868ac9305ad778a683872))
- strata_config: strip restores setup's rope value under an override ([e4f1c52](https://github.com/noonghunna/club-3090/commit/e4f1c52a6447329106de99b9632c222c131d63e0))
- test-compose-env-declared-unused: allowlist STRATA_PLE_AUTO_RAM ([be22a79](https://github.com/noonghunna/club-3090/commit/be22a798a915bf0435ec818bb893e0d35e20edc6))
- strata: STRATA_PLE_AUTO_RAM as a launch-env passthrough (dual ista-iq3s) ([40d3a76](https://github.com/noonghunna/club-3090/commit/40d3a767f1f693e9c7390bde90327b2725d7a9a0))
- BENCHMARKS: eddietheengineer's Strata 0.2.8 and QEngine 1.3.1 rebenches ([ce36692](https://github.com/noonghunna/club-3090/commit/ce36692b44909fa17f4463e2560dc134eb410465))
- HyperQwen: forward the FA2 slab prefill switch and the sequence limit ([9a0e8d9](https://github.com/noonghunna/club-3090/commit/9a0e8d929e625cdf7b4038d6bc3afe8d7cdff908))
- QEngine: image input on by default, on its :vision image ([c431861](https://github.com/noonghunna/club-3090/commit/c43186131f510c3be936129c7e5ac156a75c8a21))
- Detect QEngine by its own name before trusting /props ([f7ef172](https://github.com/noonghunna/club-3090/commit/f7ef17275a2d39deda40e98e37b8a3fd7932500b))
- strata: RoPE-extension launch settings — ROPE_SCALING/ROPE_SCALE as engine args ([0be14fa](https://github.com/noonghunna/club-3090/commit/0be14fa8b9bae6c0586b536acd5b151514a220a8))
- test-verify-stress-ceiling: export CLUB_SCRIPTS_LIB for the extracted heredoc ([b8470f1](https://github.com/noonghunna/club-3090/commit/b8470f1bffc07458c5ba4e054db4bb72e0eb1d81))
- Forward Strata's GDN prompt-kernel switches to the engine ([6bc0253](https://github.com/noonghunna/club-3090/commit/6bc0253f61ed9b0b6d3a7724e48996740f1bf4fc))
- Fix stale lineage versions in vllm-stable and sglang-stable ([3888a3d](https://github.com/noonghunna/club-3090/commit/3888a3d8fa1105a9723004e4121fc8eaf8dc60d3))
- Pin HyperQwen :sha-f382342 ([40c2235](https://github.com/noonghunna/club-3090/commit/40c2235ca1606ddcd74579a476e6ca3c2a1716dc))
- Pin Project Maya v1.1.43 ([09925aa](https://github.com/noonghunna/club-3090/commit/09925aa6fc232bff16c35846d02c583e3d36bf6d))
- Pin PrismML prism-b12128-d7b2896 ([81cd49f](https://github.com/noonghunna/club-3090/commit/81cd49f91d0304bace4f8d88a64456478c3ff2da))
- Pin Strata 0.2.9 ([a7f8069](https://github.com/noonghunna/club-3090/commit/a7f8069073b7332c870ebef8592a8b60790863b8))
- Pin QEngine 1.3.2 and forward its new settings ([c1b8af6](https://github.com/noonghunna/club-3090/commit/c1b8af601488d35ff051df23e7c2ae54faa53ed6))
- engine auth: one rule, one entry point per language (#1794) ([e38e0c2](https://github.com/noonghunna/club-3090/commit/e38e0c2808e47924b5a846b2c1e1c9f6eea1e5bf))
- Set QEngine's default effort with QE_REASONING_EFFORT ([3c1568d](https://github.com/noonghunna/club-3090/commit/3c1568dd99cd999a2f9ffb21a73b66a2afd7fa90))
- Pin QEngine 1.3.1 ([8e92788](https://github.com/noonghunna/club-3090/commit/8e927888b88dbf12f955534d29d1df022e399c56))
- Pin ExLlamaV3 to TabbyAPI's own image (exllamav3 1.6.5); split 144 → 120 ([b15552a](https://github.com/noonghunna/club-3090/commit/b15552a867a802fd149c771b1eb8dc58f4afd0b6))
- report: read QEngine's own interconnect line, as bench.sh does ([af710a6](https://github.com/noonghunna/club-3090/commit/af710a682be28e044712a098ef4ab25993183f47))
- bench-agentic: a reply sent whole in one output chunk has no decode rate ([23a3e06](https://github.com/noonghunna/club-3090/commit/23a3e06a6b237c301c9c47fae692391d47f3bbcf))
- BENCHMARKS: correct the #1862 row's bench-agentic note ([be0de0f](https://github.com/noonghunna/club-3090/commit/be0de0f63cd2e6fa2d28079548536b25c47b093f))
- Add eddietheengineer's QEngine 27B dual run to BENCHMARKS (#1862) ([8d42b4f](https://github.com/noonghunna/club-3090/commit/8d42b4f547ccc0e002045f1b6b573ca8f4138181))
- Pin HyperQwen 6cd7265d (vLLM 0.32.0) ([3082699](https://github.com/noonghunna/club-3090/commit/308269999dbe8aff99c44c66c27b0487ff06a324))
- Raise Strata's host-RAM figures to 93 GB ([cd0897b](https://github.com/noonghunna/club-3090/commit/cd0897b062c569b643dd0ee9e58c7befb07b8d1d))
- Pin Project Maya v1.1.41 ([d3d3300](https://github.com/noonghunna/club-3090/commit/d3d3300c71c923e4b4bd9381651f06dceee4a57b))
- Pin PrismML llama.cpp prism-b10831-9d9efea ([d0b1c69](https://github.com/noonghunna/club-3090/commit/d0b1c69d89c04ae842db940078d940821965c5c7))
- Pin Strata 0.2.8 (upstream's 0.2.8-cuda13, engine 0.1.54) ([348645d](https://github.com/noonghunna/club-3090/commit/348645d475a5f3347ad8d499d468db8705d98bbc))
- Name Flash-Next's CUDA-graph out-of-memory and its margin workaround ([8582541](https://github.com/noonghunna/club-3090/commit/85825417a9f762ee161b1c02deaccb2e8aa69c26))
- BENCHMARKS: eddietheengineer's clean QEngine Flash-Next rebench (#1846) ([756382e](https://github.com/noonghunna/club-3090/commit/756382ee0e251e6e548764e566a7088eb5489fc1))
- Publish QEngine's metrics port on 127.0.0.1 when QE_METRICS_PORT is set ([4987033](https://github.com/noonghunna/club-3090/commit/4987033c8cd4cf111604befd66602af1b2b9fee3))
- Wire QEngine into health.sh, bench.sh's interconnect block and c3 ([ad8434a](https://github.com/noonghunna/club-3090/commit/ad8434a5ffb386d6dcbb3dccea4d3a207afc6dd7))
- RUN_EVALS: Nanbeige4.3-33B and Swift-1.5, models that differ on the same engines ([1a68ef1](https://github.com/noonghunna/club-3090/commit/1a68ef1cd91f6069567d52f353246f875d45e972))
- UPSTREAM: track bpx03/QEngine#2, the Flash-Next FLASH_COMM=auto NaN ([8aadeba](https://github.com/noonghunna/club-3090/commit/8aadeba79d5d7841d65a40f416275923ce68702c))
- BENCHMARKS: eddietheengineer's QEngine Flash-Next rebench (#1846) ([89d4c12](https://github.com/noonghunna/club-3090/commit/89d4c124fe2e7cb645770b04f99527b8728ccac2))
- Read QEngine's slot count and context from its boot log ([ae4d0ed](https://github.com/noonghunna/club-3090/commit/ae4d0edb093b3e5a28f56b56e461ac2c098792ff))
- Widen the curated port band to 8010-8299 ([378dc73](https://github.com/noonghunna/club-3090/commit/378dc73af533c4c9724b827dbfcd9e3e16056250))
- tests: set the changed file's mtime in the Maya verify() checks ([dd81d82](https://github.com/noonghunna/club-3090/commit/dd81d8245ccbcc896c73caddf80b8db9e4ca51b8))
- strata-log: find each Maya engine's own log, not only GLM's maya.log ([ca75ee1](https://github.com/noonghunna/club-3090/commit/ca75ee1816f3796da6cf126d9c2593e751fd254b))
- Pin Project Maya v1.1.37 ([2d41fb4](https://github.com/noonghunna/club-3090/commit/2d41fb4fe7b32b5d526c81eca10d1dfd06060f70))
- Pin PrismML llama.cpp prism-b10828-a153697 ([5c12e3b](https://github.com/noonghunna/club-3090/commit/5c12e3b6625dbc1ba312099ea1e8f816ba39fcb5))
- RUN_EVALS: say what Project Maya does with GLM's efforts ([58811e5](https://github.com/noonghunna/club-3090/commit/58811e50def6276a89c56a0f2b5ca4064333085c))
- RUN_EVALS: add QEngine and Project Maya's DeepSeek and MiniMax engines ([2a5f82a](https://github.com/noonghunna/club-3090/commit/2a5f82adc2789b78a8a5f98f383a76833c655cf0))
- Say what GPU Unlock is in the row and the changelog entry ([d620e9c](https://github.com/noonghunna/club-3090/commit/d620e9c541798dfc581a5f2dd54508c10c05be99))
- Record Qwen3.8 dual-max gpu-unlock comparison ([fed7932](https://github.com/noonghunna/club-3090/commit/fed7932e081ff9358a7b78fc2fa3fe20aec76958))
- Record the QEngine Flash-Next boot, bench and host RAM ([3397a49](https://github.com/noonghunna/club-3090/commit/3397a498602aa76842ee67433285540edec1ca09))
- Add QEngine dual slugs for Qwen3.8-27B and Flash-Next ([146dc39](https://github.com/noonghunna/club-3090/commit/146dc390f2af3605e526c6b91e937ede0df2d5fb))
- UPSTREAM: Strata#4082 is closed; name the fix commit ([3e4e1a4](https://github.com/noonghunna/club-3090/commit/3e4e1a4586b789c4364a0a8f14617a9b66b50117))
- UPSTREAM: correct the llama-cpp-local row's list of composes ([6b202bb](https://github.com/noonghunna/club-3090/commit/6b202bbfb22b70e0e43f1f38f623db30531c4784))
- Fix two stale doc lines: vllm-nightly-dflash's pin row, AGENTS' Maya ([4b5f455](https://github.com/noonghunna/club-3090/commit/4b5f45536daea6e093284ea1d0e0a7bf84c2e2ce))
- Pin llama-cpp-local to llama.cpp v0.8.0 (b11960) ([9caa61f](https://github.com/noonghunna/club-3090/commit/9caa61f82734aa3f728634ced780ffd1b1e66e49))
- Pin Project Maya v1.1.35 ([b556015](https://github.com/noonghunna/club-3090/commit/b556015993b73cbf545564147b74a2371cdae5c2))
- test-catalog-amend: don't copy the developer's local layer into the fixture ([b3f3563](https://github.com/noonghunna/club-3090/commit/b3f356302650700d6c0bb1b5923aad52aed97bbf))
- Swift-1.5 slug: ship at its sibling's status, fix the drafter field ([7b81877](https://github.com/noonghunna/club-3090/commit/7b81877b46c77f0a0a5842542607f3fce40b46f7))
- Swift-1.5 slug: serve its GGUF template with the effort mapping ([bb6f3a4](https://github.com/noonghunna/club-3090/commit/bb6f3a4c1af548608a8129eca6c4976dbee0f371))
- Merge master into swift-1.5-qwen3.8-27b-single ([90e5006](https://github.com/noonghunna/club-3090/commit/90e50068d0dfbb6ff8d35ceb39afa43585216aa1))
- Pin QEngine 1.3 ([e31e101](https://github.com/noonghunna/club-3090/commit/e31e1017ba4c935098eba7b821a22fe599169714))
- Pin PrismML llama.cpp prism-b10826-c9c34bc ([17423c7](https://github.com/noonghunna/club-3090/commit/17423c7dc411e7b56f81554f6fc073402286d7d0))
- UPSTREAM: mark llama.cpp #27742 (qwen4exp) merged; its vendor plan is spent ([ae93b7b](https://github.com/noonghunna/club-3090/commit/ae93b7b410904857ec28155dd9acfd8092d7eb66))
- UPSTREAM: note llama.cpp #27780 was stale-closed, not fixed ([2fa626b](https://github.com/noonghunna/club-3090/commit/2fa626b6e5ca150cf3cb18115deb131d719a503d))
- Pin HyperQwen ce9615c4; forward CTX=long's backend knobs ([980e403](https://github.com/noonghunna/club-3090/commit/980e40327c85ec61e3f7b7f37cb517ec6a7ce94a))
- c3: show a slug's weights folder on the serve card; x removes them ([6e6c279](https://github.com/noonghunna/club-3090/commit/6e6c279f4f7bb3faca7d765906fb9083876fb4db))
- c3: show a slug's weights folders on the Catalog and remove them ([003ac7e](https://github.com/noonghunna/club-3090/commit/003ac7ebe614edd86ffab9901dc3f97d44b385c9))
- Add weights.sh: show a slug's weights folders and remove them safely ([cca4107](https://github.com/noonghunna/club-3090/commit/cca41072473815dff881a0c2fc1333bfeb156e50))
- Show each GPU's SM clock on the c3 Orchestration cards ([ba15bf4](https://github.com/noonghunna/club-3090/commit/ba15bf40eaa9c5471db8eb24dc58b0b2471fab88))
- Derive test-profiles-compat's profile census from the tree ([8fdb9b4](https://github.com/noonghunna/club-3090/commit/8fdb9b40883e0c810b97fe9f8e62ad1ed509c50c))
- Add qengine- to catalog.sh's container prefixes ([be7f738](https://github.com/noonghunna/club-3090/commit/be7f738dbc13356180b549fb4389c9087e915cf4))
- Pin Project Maya v1.1.34 ([cc28960](https://github.com/noonghunna/club-3090/commit/cc2896094d37e8a80227fef8de8684e63c29e506))
- Keep each engine's pin in its profile, not docs/UPSTREAM.md ([8e840d7](https://github.com/noonghunna/club-3090/commit/8e840d728b436aba0c794d13304319dfbe976aed))
- Render no route when the saved key is not the container's ([3699b9e](https://github.com/noonghunna/club-3090/commit/3699b9e80931719b795823dad941f6a9e9fb0557))
- Don't let the remote key override answer for a local port ([f4139c1](https://github.com/noonghunna/club-3090/commit/f4139c1d1b0a6554a2ee839ca1eac58372789e37))
- Limit keyed-engine handling to Strata ([ef6e5a6](https://github.com/noonghunna/club-3090/commit/ef6e5a620550cf2dfa5dae66d5288f9d86ade014))
- c3: pin the catalog-hint test's model dir (passes on any rig) ([16b21ac](https://github.com/noonghunna/club-3090/commit/16b21acbe9bf8dbcee87d3617c70ee81d86c8a1a))
- Resolve the probe's engine key through the repo's helpers, not copies ([82ea18f](https://github.com/noonghunna/club-3090/commit/82ea18f83fbc91a5ebf9cf4a69a59160ffebf0ad))
- Name ISTA's quant in Maya's model label for the DeepSeek slug ([e602dfd](https://github.com/noonghunna/club-3090/commit/e602dfd3c44aa58808e7dee915c67aa931c88bd1))
- Register the QEngine engine (no slug yet) ([9a3e338](https://github.com/noonghunna/club-3090/commit/9a3e338dd7f61ff7679174cc26a9c7f888ce2f4b))
- Cache the Maya image build: drop .git, add ccache ([5ffd43a](https://github.com/noonghunna/club-3090/commit/5ffd43abed7d4352d0d78a534807bcf7db1e77e5))
- Pin Strata 0.2.7 (upstream's 0.2.7-cuda13, engine 0.1.52) ([fae5efd](https://github.com/noonghunna/club-3090/commit/fae5efdd39a87c689c6099ec3217862a6148e0fc))
- Add MiniMax-M3.1-Flash Maya-S slugs on Maya's maya-mm3 (single + dual) ([a42e07b](https://github.com/noonghunna/club-3090/commit/a42e07b4aef03c005defbd814449a946c03cffaf))
- Pin Project Maya v1.1.31; read a Maya engine's log from its run config ([ffe34b3](https://github.com/noonghunna/club-3090/commit/ffe34b33d9378cf0cdb856d666b6ff8cebe2f4cf))
- Re-pin Project Maya v1.1.30 to the image with maya-mm3 ([ee92220](https://github.com/noonghunna/club-3090/commit/ee9222009c3b080b9dab28c0291b94d3208df9de))
- Build MiniMax's maya-mm3 into the Maya image ([0c45be3](https://github.com/noonghunna/club-3090/commit/0c45be383e6c23da5560fdd8c8ddc821ed1bbc7f))
- Add LOOP_GUARD for Maya slugs and drop fix_dspark ([9f2fd1c](https://github.com/noonghunna/club-3090/commit/9f2fd1c08d40bb033ca1bf7e70236b65c44e702e))
- Pin Project Maya v1.1.30 ([0c0de45](https://github.com/noonghunna/club-3090/commit/0c0de457aa24fa604394ed2750ae4e386855190f))
- Pin Project Maya v1.1.29 ([91acc62](https://github.com/noonghunna/club-3090/commit/91acc62fe7f8994341e5e4b020da82bc6ccb2ad0))
- Check SGLang script composes' model folder in preflight ([6a2dc1d](https://github.com/noonghunna/club-3090/commit/6a2dc1df339a9c929ad7771b0fa05bdce617a5da))
- UPSTREAM: link the three Project Maya DeepSeek issues filed today ([55961e5](https://github.com/noonghunna/club-3090/commit/55961e5c6bd03a4f8ef44fc220d2f3703a1f8b25))
- Label the DeepSeek slug's measured figures with their 230 W power cap ([d59f4db](https://github.com/noonghunna/club-3090/commit/d59f4db9b34b4d19b1490325e5302bd328d07cf0))
- Restore the exec bit #1806 dropped from two DeepSeek slug scripts ([7b9ca73](https://github.com/noonghunna/club-3090/commit/7b9ca73aaa2ee85ed39c0e08bb1e09332b90cf48))
- Correct two DeepSeek-V4.1 slug text errors: expert size, thread claim ([8dfadee](https://github.com/noonghunna/club-3090/commit/8dfadee32202759cb8df22246fe466bdc8022aac))
- Merge master (Project Maya v1.1.28, #1803) into the DeepSeek slug ([3403f6d](https://github.com/noonghunna/club-3090/commit/3403f6dc5150a60e6079ad42f4bde1592826dd38))
- Pin Project Maya v1.1.28 ([9c03ec7](https://github.com/noonghunna/club-3090/commit/9c03ec7aa0bc79666c80bfbf3268473aab18b52e))
- Pin PrismML llama.cpp prism-b10822-bf8c069 ([c1d8f21](https://github.com/noonghunna/club-3090/commit/c1d8f21addc7f130c8e69d34c5eed917f847b668))
- Pin PrismML llama.cpp prism-b10819-909f0ca ([cdf38fc](https://github.com/noonghunna/club-3090/commit/cdf38fce627d3c6924854ee02c2863f9bcc4dd1f))
- Pin Project Maya v1.1.26 ([6f4743a](https://github.com/noonghunna/club-3090/commit/6f4743a72b601e20062bcc6ffd16873aab13298d))
- Pin Project Maya v1.1.25 ([715f1f6](https://github.com/noonghunna/club-3090/commit/715f1f6d99d5f7ec325e3afee5643c54925a12a1))
- Pin Strata 0.2.3 ([285dff5](https://github.com/noonghunna/club-3090/commit/285dff54668aff4405064019a6696cdff4abdbd1))
- UPSTREAM: track vLLM's MTP drafter dropping dict --hf-overrides ([f5bb917](https://github.com/noonghunna/club-3090/commit/f5bb917d2c78f5c04aa3432bc68b263f7f8e2782))
- concurrency-probe: judge admission from the round's own gauges ([275dab1](https://github.com/noonghunna/club-3090/commit/275dab1f9cb009ff995cd2e3a4e43a7e5a1be756))
- Pin Strata 0.2.2 ([8fd825d](https://github.com/noonghunna/club-3090/commit/8fd825d90825f6fc3a9656dc13e026e2c7a5cd04))
- Pin Project Maya v1.1.23 ([21666f4](https://github.com/noonghunna/club-3090/commit/21666f4614799ed8964597788e81cf64252d34b2))
- strata, strata-maya: honour SERVED_NAME ([2b11bb5](https://github.com/noonghunna/club-3090/commit/2b11bb512a154fc9aed985e32e92a9e332835ec8))
- Preserve the requested slug in setup launch hints ([8a888c6](https://github.com/noonghunna/club-3090/commit/8a888c62739880a5a67ef7afea454baff3183871))
- Add UkisAI Swift 1.5 single-card slug (IQ3_S-mtp) ([196546e](https://github.com/noonghunna/club-3090/commit/196546e57d7408df914d478cfbe2b3156abfe889))
- Scope catalog-amend namespace invariant to non-core engines ([cf71389](https://github.com/noonghunna/club-3090/commit/cf71389b87c77fcd6fb5201786d29cd428f095b2))
- Pin Project Maya v1.1.20 ([8bb90c0](https://github.com/noonghunna/club-3090/commit/8bb90c0cbef532351f5e94b2649faf1be45c05d9))
- Pin Project Maya v1.1.19 ([0d6f298](https://github.com/noonghunna/club-3090/commit/0d6f298ae447b9fa4413e32098a28956391c634e))
- Pin PrismML llama.cpp prism-b10787-73bfe6c ([32eb406](https://github.com/noonghunna/club-3090/commit/32eb406bb6db8710bd4c1f3abba1868a6017aa61))
- Pin Project Maya v1.1.17 ([d215909](https://github.com/noonghunna/club-3090/commit/d2159091fb22435bf2212886219f1d9bf16c6b7c))
- Pin Project Maya v1.1.16 ([758ec20](https://github.com/noonghunna/club-3090/commit/758ec20cb0008262a421bac799330f524037219e))
- tests: stub nvidia-smi in the sampler-profile entrypoint renders ([3e6794a](https://github.com/noonghunna/club-3090/commit/3e6794a1e8601ae20f05e335d01d1e2e7012ba7e))
- qwen3.8-flash-next: drop the unused vllm/ple-tables/.gitignore ([ae257bd](https://github.com/noonghunna/club-3090/commit/ae257bd3b0471b8a1e221a04decab81e478d70ef))
- patches: criticality notes for the six Flash-Next overlay rows ([7a27105](https://github.com/noonghunna/club-3090/commit/7a2710579293a6aa05a5f2108090e7288a2e2c83))
- qwen3.8-flash-next: v0.32.0 official-image boot of the dual slug ([d3fb467](https://github.com/noonghunna/club-3090/commit/d3fb4674dfd577f67764ed5fdd7cc5b5b8c2125e))
- qwen3.8-flash-next: one PP=2 layout on vllm-stable, gated to 64 GB cards ([360f0ca](https://github.com/noonghunna/club-3090/commit/360f0ca7dc2a174fb13f0d01e5ceae5869c298e0))
- qwen3.8-flash-next cmp170hx: correct the v0.32.0 KV pool note ([0267276](https://github.com/noonghunna/club-3090/commit/0267276c89cef2c3d4acb434bfbdb9a5ce760863))
- qwen3.8-flash-next cmp170hx: v0.32.0 measurements and quality results ([faa8934](https://github.com/noonghunna/club-3090/commit/faa8934dbff5b37476505c728f8cd0bab83a895c))
- qwen3.8-flash-next cmp170hx: move to vLLM v0.32.0 on a vllm-flash-next engine ([c6faae6](https://github.com/noonghunna/club-3090/commit/c6faae6e24fa015102967350dc90e29bb5177063))
- qwen3.8-flash-next cmp170hx: pass the catalog gates on the merged branch ([c6bce4e](https://github.com/noonghunna/club-3090/commit/c6bce4ee668aecfc4e323ba635fb3f834fc6661f))
- qwen3.8-flash-next: register vllm/qwen38-flash-next-dual-cmp170hx (🧪) ([bfb2031](https://github.com/noonghunna/club-3090/commit/bfb2031903d110833133808af368eff747fb1607))
- qwen3.8-flash-next cmp170hx: INT4 MTP draft head, 26/22 PP split, W4A8 MoE fixes ([2549f5d](https://github.com/noonghunna/club-3090/commit/2549f5d3c9c534250584a3bb8a31a2bfc0978a74))
- Correct STRATA.md: the bucko Flash-Next slugs default to xhigh, not low ([a516e28](https://github.com/noonghunna/club-3090/commit/a516e28596c3b2d0ba5711fd9c48c74f43e0a9c2))
- Give the Strata slugs the standard launch settings ([d5f8846](https://github.com/noonghunna/club-3090/commit/d5f8846353620da7bdb2ca21b66124e2a9d4d7c4))
- Add alexanderjacuna's Strata dual row from #1695 ([ce51c68](https://github.com/noonghunna/club-3090/commit/ce51c685ec41ab9ccfcd0a94864858e062e103c6))
- Make device_ids composes honor launch.sh --gpus (#1695) ([0acd581](https://github.com/noonghunna/club-3090/commit/0acd581d96de6ebc59bc82de2ac416a603ac54ba))
- Publish the Strata and Maya images from the rig, not GitHub CI ([fc1ad15](https://github.com/noonghunna/club-3090/commit/fc1ad158b721027c09e9cc42df66ab9636aac0ca))
- Pin Strata v0.1.45 ([11011aa](https://github.com/noonghunna/club-3090/commit/11011aaaf4bef62510c51ff4da5f9c3b12beff1e))
- Deprecate the Tess-4-27B and Deckard-40B slugs ([6bd651a](https://github.com/noonghunna/club-3090/commit/6bd651a36785d7b0db504c10c187b196e79030f1))
- Pin llama-cpp-local to llama.cpp v0.7.0 (b11669) ([a00621a](https://github.com/noonghunna/club-3090/commit/a00621a422b7385a84f6a5648925839bc75ca0db))
- Re-anchor portable.py's engine edit for Strata v0.1.45 ([74b9fdc](https://github.com/noonghunna/club-3090/commit/74b9fdcd5f8f07fb37085c525e88bc35534f1ca0))
- Record paulp83's CPU_OFFLOAD_GB=22 run on the v0.5.0 image ([f7c3915](https://github.com/noonghunna/club-3090/commit/f7c3915b538d5478a8df2453bb96c8113be41879))
- Size bucko's CPU_OFFLOAD_GB from measured points on 32 GB cards ([2db7c47](https://github.com/noonghunna/club-3090/commit/2db7c477b7f0e697fa31fdc847978354f684b23e))
- Send omp's effort to Qwen3.8-Flash-Next and GLM-5.3-Flash ([955fe24](https://github.com/noonghunna/club-3090/commit/955fe24eff18fb4909e9da10a16e1623cef1b350))
- Add paulp83's 2x RTX 5090 rows for bucko ple and Maya-L/M dual ([c934ba8](https://github.com/noonghunna/club-3090/commit/c934ba83449d118ffd20316b9baa90db1786427f))
- Report CPU offload and pids on bucko, Strata and Maya ([216950e](https://github.com/noonghunna/club-3090/commit/216950e0d721700135173545b142937ce32a0fff))
- Show the expected weights folder in switch.sh --explain ([706cded](https://github.com/noonghunna/club-3090/commit/706cded8af9f6366db455f5a045b1417f62c5896))
- Check bucko-vllm's model folders in preflight ([721cb84](https://github.com/noonghunna/club-3090/commit/721cb846bc92fdfd7e26c6320dccb6e3614384f7))
- Resolve each quant's own weights recipe when entries share a dir ([48985ed](https://github.com/noonghunna/club-3090/commit/48985ed7ef8b17a6236b29810c5de3ffba4e41f3))
- health/report: show llama.cpp draft acceptance; share step-9 helpers ([14cab58](https://github.com/noonghunna/club-3090/commit/14cab58df477ecbee08468668f65f0e52a9e4a60))
- Add the strata-maya engine (Project Maya) and 9 GLM-5.3-Flash slugs ([a83bde4](https://github.com/noonghunna/club-3090/commit/a83bde4b3736df01a1911441df8e732f2b43163f))
- Add the Strata multi4 slug for SC117's abliterated Swift 1.5 ([0d9b998](https://github.com/noonghunna/club-3090/commit/0d9b998783e5109848f58298aeaa50d594ef252d))
- Add the strata-maya-club3090 image recipe and its CI workflow ([d5a07e1](https://github.com/noonghunna/club-3090/commit/d5a07e1f304895c30aaa0fa2ddd0a0d538e555b6))
- Describe Strata's two model families in the bump and pin docs ([9e2e307](https://github.com/noonghunna/club-3090/commit/9e2e30799978fb3ea5f5cb43f8fd9625a90439fe))
- Add Strata slugs for SC117's abliterated Swift 1.5 IQ3_S; host RAM is 84 GB ([7ebbdd3](https://github.com/noonghunna/club-3090/commit/7ebbdd3d1d8bede1732eaaeb2edf74cac9a4748e))
- Fill the engine doc gaps for HyperQwen and bucko-vllm ([e0076e5](https://github.com/noonghunna/club-3090/commit/e0076e5c89a7f1ce43b934d885b7fdfe01ca7997))
- Rename the HyperQwen slug to vllm-hyperqwen/qwen38-27b-single-ultrafast ([d4c1118](https://github.com/noonghunna/club-3090/commit/d4c11184641b8785dd3c847df598438fccad6c7d))
- Pin PrismML prism-b10776-d00e252 (fixes 3-4-row FA corruption) ([94f5f74](https://github.com/noonghunna/club-3090/commit/94f5f74e50b83d3059667f3edaa04f4d9d23b929))
- Add the vllm-hyperqwen engine and its first slug ([2b1d9fc](https://github.com/noonghunna/club-3090/commit/2b1d9fc780c2f9b56275ccdd0c02e226bd820f76))
- Pin Strata v0.1.44.1 (strata-club3090@sha256:fb97d83b) ([c185b3a](https://github.com/noonghunna/club-3090/commit/c185b3a321847721e902bfebb2a0e27abeec9be8))
- Find the engine in club3090-env.sh with the shared helpers ([92e4970](https://github.com/noonghunna/club-3090/commit/92e49707cf49c60c8b876600946d354de3739edd))
- Fix test-generate-compose's llama.cpp refusal case ([af72952](https://github.com/noonghunna/club-3090/commit/af7295257d96be45f400ce5d7aceb33ba7b8546d))
- Record the measured --jobs 4 CI build time ([3cc97ec](https://github.com/noonghunna/club-3090/commit/3cc97ec62f77929159055f51e76b7ff826ac589e))
- Build the Strata image with --jobs 4 in CI ([7772ee3](https://github.com/noonghunna/club-3090/commit/7772ee3bb6abf2d709d985262fa8766f03e6ef86))
- Fix two stale facts on the exllamav3 Flash-Next slugs ([50446be](https://github.com/noonghunna/club-3090/commit/50446be8fbd5913c949b1a19431239393692a9a5))
- Move agentworld and qwen38-27b iq4xs off the services' ports ([2fef9a2](https://github.com/noonghunna/club-3090/commit/2fef9a281c59f5a048704e5d67f946a3ad932e03))
- Label the moe-cache v1.6-rc0 composes as v1.6-rc0 ([a8c3039](https://github.com/noonghunna/club-3090/commit/a8c3039b242413e1f8633aa170c4b3863167b43c))
- Keep curated ports off the services' ports; move strata to 8018/8019 ([8029e03](https://github.com/noonghunna/club-3090/commit/8029e0380a40338acee8ae94487aa3fbc592d024))
- Add opt-in --jobs and --ccache to the Strata image build ([b1ce750](https://github.com/noonghunna/club-3090/commit/b1ce750ff7ed38a8feeb8f60536e80e97b16e452))
- Give exported slugs curated ports; move bucko to 8011/8012 ([e9baed9](https://github.com/noonghunna/club-3090/commit/e9baed9941eab8f9f6392540f21932a557612fed))
- Give the strata slugs curated ports, offload=engine and a RAM header ([26a4fbc](https://github.com/noonghunna/club-3090/commit/26a4fbca62ecfcb567f2a21c05112ed5e2a0e00c))
- Expect the slug-table regeneration in test_export_pr's apply case ([924bb29](https://github.com/noonghunna/club-3090/commit/924bb29c3f256f2116f95326bce5dc7dc4a4bad4))
- Fix the bucko-vllm catalog drift from #1668 ([259d6c2](https://github.com/noonghunna/club-3090/commit/259d6c2405bf4fd8e14a42d1c9693e97e48eb84c))
- Build the Strata image for upstream's arch list again ([a5c1ceb](https://github.com/noonghunna/club-3090/commit/a5c1cebbc199d1edb1bfa9423f35cb36da36f25e))
- Add the strata engine and its two Qwen3.8-Flash-Next slugs ([51cf956](https://github.com/noonghunna/club-3090/commit/51cf956bac15feb7a8ff94bf18c23085fc8c4f01))
- Register bucko's thinking-budget patch as a mounted reader ([2a32ee4](https://github.com/noonghunna/club-3090/commit/2a32ee494a6a0d67406fcd1e5d56b16b4db368b9))
- Require mem_util only for vLLM- and SGLang-type engines ([e4e5d88](https://github.com/noonghunna/club-3090/commit/e4e5d88a4b000d05c750e40013c9177bdd0164fe))
- Derive test-export-apply's expected disk counts from HEAD ([73847a8](https://github.com/noonghunna/club-3090/commit/73847a8d2eccc2dbcf4f5b60fb9dbf6d096b90a9))
- Keep cache-share's columns when /v1/models has no owned_by ([313ea30](https://github.com/noonghunna/club-3090/commit/313ea302fa4545867d95fa2c31e92c19bc8588e7))
- Count a failed draft-acceptance check in verify-full's exit code ([e7e27fd](https://github.com/noonghunna/club-3090/commit/e7e27fd5c9454a0ee25dd43e5d7b07db1fa08102))
- Teach the tooling the strata engine kind ([8c8366b](https://github.com/noonghunna/club-3090/commit/8c8366b085c00c929de7f9db97777c49c3ad7522))
- Build the Strata image for sm_90 (H100) too ([0a5630c](https://github.com/noonghunna/club-3090/commit/0a5630c3894237c28a0290bb736b54d666ae162d))
- Add a build pipeline for a Strata image (strata-club3090) ([820a7d3](https://github.com/noonghunna/club-3090/commit/820a7d35fac58a038fc97c27b8a5488848fb0196))
- Bring two UPSTREAM.md pinned-image rows up to the current pins ([5dd2f9c](https://github.com/noonghunna/club-3090/commit/5dd2f9cc13426bb6da86b605f2356d56df83bfdd))
- Keep bucko's own default-thinking-budget patch ([167daf7](https://github.com/noonghunna/club-3090/commit/167daf70dfc21ab592e7e250bc48ffbc0f20e495))
- Wire bucko-vllm into the core layout ([8b53729](https://github.com/noonghunna/club-3090/commit/8b5372942c5b4cac2f0242ba7e24bbd8d2d2b3ff))
- Apply the bucko-vllm export bundle (export_pr.py --apply) ([27c4071](https://github.com/noonghunna/club-3090/commit/27c4071e4827bc5881845291b59f63e24637885c))
- Regenerate the slug tables on promote.py --layer core ([c11d479](https://github.com/noonghunna/club-3090/commit/c11d47947589c70e098e5dc9964df9626e71ee81))
- Put every compose on the CLUB3090_RESTART knob ([456ee5b](https://github.com/noonghunna/club-3090/commit/456ee5b04adf00b6a6d24dc5c7adc3aa65e5c425))
- Record the chat template the 23 SGLang Qwen3.8 slugs serve ([d9f85d3](https://github.com/noonghunna/club-3090/commit/d9f85d389f7a65327c7d441e8f94c1e9a62f77b5))
- Point llama.cpp compose comments at the injected LLAMACPP_IMAGE ([e170340](https://github.com/noonghunna/club-3090/commit/e1703401e1152328fdc172ebb3f69db86f4606c4))
- Inject llama-cpp-local's image as LLAMACPP_IMAGE ([e5d486e](https://github.com/noonghunna/club-3090/commit/e5d486e2013adced60a68f767bfd9e949db937df))
- Never call an older slug_tables.py with --pages ([f8ca711](https://github.com/noonghunna/club-3090/commit/f8ca711b94269a4e099b6884bca71ac253656571))
- Regenerate the slug tables in deprecate-slug and export --apply ([3194f4b](https://github.com/noonghunna/club-3090/commit/3194f4b8f60d1c849ebf6565e990ba53eb5d170a))
- Correct INFERENCE_ENGINES.md's Qwen3-Next spec-decode note ([adc2a50](https://github.com/noonghunna/club-3090/commit/adc2a50db74ab4fde0cdfe28406a7c9f3bafd7db))
- Fix the AGENTS.md spec-decode line: beellama is retired, DFlash2 works ([a411a42](https://github.com/noonghunna/club-3090/commit/a411a423fd1e2f1ea9907987c5e1d33c3f2fda6d))
- Correct the catalog-facing claims in INFERENCE_ENGINES.md and docs/README ([9e51129](https://github.com/noonghunna/club-3090/commit/9e51129452a53628ae8c6361752c28e9da86ed8e))
- Reframe docs/engines/README.md as the engine index ([5d327c5](https://github.com/noonghunna/club-3090/commit/5d327c5f317c5d995816a58461a2448a04ff5686))
- Set umask 0002 in the 32 vLLM cache composes that lacked it ([506cbbd](https://github.com/noonghunna/club-3090/commit/506cbbd4438e75601016566a16c70c5cbc03859d))
- Add test-docs-slug-tables: run slug_tables.py --check as a guard ([fe06a00](https://github.com/noonghunna/club-3090/commit/fe06a00f50b6e6836f19fd564d2cf4ec6296f3f3))
- Fix stale demote.py and c3 export_pr_plan docstrings ([f345c88](https://github.com/noonghunna/club-3090/commit/f345c8862cfbe45c12da9ec18e999fef9504757d))
- Keep a local compose's header Status in step with its entry ([cd1292c](https://github.com/noonghunna/club-3090/commit/cd1292c8cb36b67bf5f0b9191c9bb166d69ea083))
- Deprecate the two ornith ik-llama slugs ([c5d44a8](https://github.com/noonghunna/club-3090/commit/c5d44a829f4e80ffb42f99d62685b35e1e0aa5d5))
- Fix stale pin-bump, image-privacy and compose-path docs ([60287b6](https://github.com/noonghunna/club-3090/commit/60287b6544ffc498a049824bc17dd73502603f07))
- Pass the user's group as DOCKER_GID to every launch ([4dd3836](https://github.com/noonghunna/club-3090/commit/4dd3836a6aea521078777563824f032d60aa77f6))
- Rename llama-cpp-mainline.yml to llama-cpp-local.yml (filename = id) ([3aa938f](https://github.com/noonghunna/club-3090/commit/3aa938f7c35cf6f133cfe7a0a5b4a0c9c276d6ae))
- Fix three guards that skipped what they guard ([874bd8b](https://github.com/noonghunna/club-3090/commit/874bd8b70073fcbe6d201cf6ce7e148718578454))
- export --apply: write the bundle only after the target checks pass ([40ac438](https://github.com/noonghunna/club-3090/commit/40ac4385b484a5314185e2e9b2ed847e8fe2a9c1))
- deprecate-slug: scan models/, refuse a stale gateway config ([b038fc3](https://github.com/noonghunna/club-3090/commit/b038fc3f217fc0645d1ad1f9dd71b1f935e544ce))
- Add deprecate-slug.sh: deprecate a curated slug in one step ([b589ceb](https://github.com/noonghunna/club-3090/commit/b589ceb0b71ce7b925f4ae704f5eca6661c78655))
- engine(llama-cpp-prism): bump to prism-b10770-6684606 (ships PrismML #318) ([5a702a5](https://github.com/noonghunna/club-3090/commit/5a702a57c0022457c8b80bc1da3f37f3c27b72a0))



[Pin: `git checkout v0.13.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.12.0...v0.13.0)
## v0.12.0 — 2026-09-29


### ✨ Features

- feat(launch): label launched containers with their slug (club3090.slug) (#1498) ([#1498](https://github.com/noonghunna/club-3090/pull/1498) by @noonghunna)
- feat(settings): one-time notice while settings live in the checkout (#1466) (#1492) ([#1492](https://github.com/noonghunna/club-3090/pull/1492) by @noonghunna)
- feat(gateway): own routes and keys move to the settings dir (#1466, 4c) (#1489) ([#1489](https://github.com/noonghunna/club-3090/pull/1489) by @noonghunna)
- feat(caches): shared compile caches keyed by engine image; KV disk tier in the data dir (#1466 4a/4b) (#1491) ([#1491](https://github.com/noonghunna/club-3090/pull/1491) by @noonghunna)
- feat(c3): Launch settings form with drift marker (#1465, 3d) (#1490) ([#1490](https://github.com/noonghunna/club-3090/pull/1490) by @noonghunna)
- feat(gateway): gpu-mode gateway, rotate --apply, first-run key (#1467) (#1487) ([#1487](https://github.com/noonghunna/club-3090/pull/1487) by @noonghunna)
- feat(config): per-slug launch settings and resolver (#1465, 3b/3c) (#1486) ([#1486](https://github.com/noonghunna/club-3090/pull/1486) by @noonghunna)
- feat(config): settings.sh to see, change and migrate settings (#1466) (#1485) ([#1485](https://github.com/noonghunna/club-3090/pull/1485) by @noonghunna)
- feat(config): shell writers save settings via the one writer (#1466) (#1481) ([#1481](https://github.com/noonghunna/club-3090/pull/1481) by @noonghunna)
- feat(c3): read and write settings through the one loader (#1466) (#1482) ([#1482](https://github.com/noonghunna/club-3090/pull/1482) by @noonghunna)
- feat(gateway): per-install gateway key in secrets.env (#1467) (#1479) ([#1479](https://github.com/noonghunna/club-3090/pull/1479) by @noonghunna)
- feat(config): launch-knob catalogue + per-slug knobs in emit (#1465, 3a) (#1480) ([#1480](https://github.com/noonghunna/club-3090/pull/1480) by @noonghunna)
- feat(config): `unset --root` also clears the legacy repo .env (#1466) (#1478) ([#1478](https://github.com/noonghunna/club-3090/pull/1478) by @noonghunna)
- feat(config): gpu-mode + studio helpers read settings through the loader (#1466, 1b-2) (#1476) ([#1476](https://github.com/noonghunna/club-3090/pull/1476) by @noonghunna)
- feat(config): launchers and tools read settings through the one loader (#1466, 1b-1) (#1475) ([#1475](https://github.com/noonghunna/club-3090/pull/1475) by @noonghunna)
- feat(config): one settings loader (bash + Python) and one writer (#1466, 1a) (#1472) ([#1472](https://github.com/noonghunna/club-3090/pull/1472) by @noonghunna)
- feat(sglang): forward NCCL_P2P_DISABLE in every multi-GPU compose (#1468) ([#1468](https://github.com/noonghunna/club-3090/pull/1468) by @noonghunna)
- feat(vllm): pass the Qwen3.8 template as --chat-template too (#1463) ([#1463](https://github.com/noonghunna/club-3090/pull/1463) by @noonghunna)
- feat(gateway): send Claude Code's /v1/messages straight to SGLang (#1461) ([#1461](https://github.com/noonghunna/club-3090/pull/1461) by @noonghunna)
- feat(scripts): agentic KV offload probe (3 switched conversations) + report.sh --kv-agentic (#1435) ([#1435](https://github.com/noonghunna/club-3090/pull/1435) by @paulp83)
- feat: agent troubleshooting — prompt-cache share readout + LiteLLM request-logging switch (#1442) ([#1442](https://github.com/noonghunna/club-3090/pull/1442) by @noonghunna)
- feat(omp): point omp at whatever slug is serving, through the gateway (#1440) ([#1440](https://github.com/noonghunna/club-3090/pull/1440) by @noonghunna)
- feat(litellm): agent-ready gateway routes — effort passes, reasoning survives, real context window (#1438) ([#1438](https://github.com/noonghunna/club-3090/pull/1438) by @noonghunna)
- feat(gpu-mode): report support-service image drift; add `gpu-mode upgrade` (#1437) ([#1437](https://github.com/noonghunna/club-3090/pull/1437) by @noonghunna)
- feat(qwen38): probabilistic draft sampling; drop the inert #1052 hoist (#1428) ([#1428](https://github.com/noonghunna/club-3090/pull/1428) by @noonghunna)
- feat(setup): `setup.sh <slug>` fetches a slug's weights + companions (#1426) ([#1426](https://github.com/noonghunna/club-3090/pull/1426) by @noonghunna)
- feat(qwen38-single-iq4xs): LLAMA_ARG_MMPROJ_OFFLOAD knob for the #1380 recipe (#1424) ([#1424](https://github.com/noonghunna/club-3090/pull/1424) by @noonghunna)
- feat(kv-offload): probe that proves the tier serves hits; fix SGLang disk prefetch (#1421) ([#1421](https://github.com/noonghunna/club-3090/pull/1421) by @noonghunna)
- feat(qwen3.8/sglang): opt-in HiCache host-RAM + disk tier; dual-fast K=20 holds 2 x 262K (#1416) ([#1416](https://github.com/noonghunna/club-3090/pull/1416) by @noonghunna)
- feat(qwen3.8/vllm): opt-in KV offload to host RAM and disk on dual MTP tiers (#1408) ([#1408](https://github.com/noonghunna/club-3090/pull/1408) by @noonghunna)
- feat(qwen3.8/vllm): bf16 SSM state by default on the DFlash tiers (#1407) ([#1407](https://github.com/noonghunna/club-3090/pull/1407) by @noonghunna)
- feat(qwen3.8/vllm): bf16 SSM state by default; dual-fast reaches 2x 262K (#1406) ([#1406](https://github.com/noonghunna/club-3090/pull/1406) by @noonghunna)
- feat(engine): bump both PrismML engines to prism-b10735-842b188 (#1405) ([#1405](https://github.com/noonghunna/club-3090/pull/1405) by @noonghunna)
- feat(quality): record the sampling in effect and the rig (#1396) (#1398) ([#1398](https://github.com/noonghunna/club-3090/pull/1398) by @noonghunna)
- feat(engine): pin llama-cpp-local to llama.cpp v0.5.0 (b11146) — unbooted, validation pending (#1397) ([#1397](https://github.com/noonghunna/club-3090/pull/1397) by @noonghunna)
- feat(thinkingcap-qwen3.8-27b): onboard ThinkingCap-Qwen3.8-27B as 29 experimental replica slugs (#1395) ([#1395](https://github.com/noonghunna/club-3090/pull/1395) by @noonghunna)
- feat(engine): bump vllm-stable v0.29.0 -> v0.30.0 (maintenance; no patch drops) (#1392) ([#1392](https://github.com/noonghunna/club-3090/pull/1392) by @noonghunna)
- feat(mimo): promote llamacpp/mimo9b-single-vision to ⚠️ Production w/ caveats ([b3fb6b6](https://github.com/noonghunna/club-3090/commit/b3fb6b61509628d84f625317f4f91809240ac05f))
- feat(quality-test): opt-in --thinking-budget, verified per engine + pack class ([fbadccf](https://github.com/noonghunna/club-3090/commit/fbadccff2f791f17a1ebec155c7d604e5dc95381))
- feat(mimo-v2.6-9b): add MiMo-V2.6-Distill-Qwen-9B single-card vision slug ([c176b1c](https://github.com/noonghunna/club-3090/commit/c176b1c2948cf84ade2d89735dec6a079439d008))
- feat(exl3): size MOE_SPLIT as a VRAM fit instead of a hardcoded expert count (#1366) ([c5b480b](https://github.com/noonghunna/club-3090/commit/c5b480bd3963e4bc02669384a77c42781455768a))
- feat(launch): separate the image pin from hardware injection; drop the launcher prefix gate (#1365) ([83615a2](https://github.com/noonghunna/club-3090/commit/83615a2c7df3f435d8c62a706265c47fb9768db3))
- feat(launch): per-engine concurrency knob for #246 Phase 2 envelope injection ([ce18478](https://github.com/noonghunna/club-3090/commit/ce18478c8832fee3d16d73544583aa8507f3613a))
- feat(bonsai-ternary): raise the reasoning budget 8192 -> 16384 ([aecc254](https://github.com/noonghunna/club-3090/commit/aecc254e9d2f547dec789df15dc11da96b5104ab))
- feat(qwen3.8-27b): MTP-enabled ternary Bonsai slug on a source-built prism engine ([d95962f](https://github.com/noonghunna/club-3090/commit/d95962fcefc5e7c8534d63e9b720a3c4c5180660))
- feat(sglang): W4A8 on by default for the autoround-int4 slugs ([c18c8a4](https://github.com/noonghunna/club-3090/commit/c18c8a48ea645c226a4bf2c5de63a93221bd50ae))
- feat(qwen3.8-27b): expose all six --reasoning-* knobs across the llama.cpp composes ([0f45f9c](https://github.com/noonghunna/club-3090/commit/0f45f9cc6e479b9973271ba0a49f89de17e4bf21))
- feat(bonsai-ternary): cap thinking at 8192 tokens via --reasoning-budget ([5a28546](https://github.com/noonghunna/club-3090/commit/5a285469e8b83c3a8a27232adad537ea6a6ec8f6))
- feat(litellm): serve the gateway from what is running, not from the catalog ([ef2ab27](https://github.com/noonghunna/club-3090/commit/ef2ab2784bc29147df21fa436cdba9608525622b))
- feat(owui): sync the model picker with what is serving, and prune what is not ([dcb4996](https://github.com/noonghunna/club-3090/commit/dcb499652d7980988c1528bfe20d78a2622f44b9))
- feat(engines): add exl3/TabbyAPI and llama.cpp-prism ternary engines ([8757433](https://github.com/noonghunna/club-3090/commit/87574338191b8e22dc7b9222b90ce946c76506cb))
- feat(qwen3.8-27b): fa2-fp8kv on multi4/multi8 + kv-calc TP clamp (#1337) ([#1337](https://github.com/noonghunna/club-3090/pull/1337) by @noonghunna)
- feat(p2p): DISABLE_CUSTOM_ALL_REDUCE — keep the peer transport, drop the kernel (#1332) (#1334) ([#1334](https://github.com/noonghunna/club-3090/pull/1334) by @noonghunna)
- feat(sgl/dual-max): pin K=10 and raise context to 163840 (#1331) ([#1331](https://github.com/noonghunna/club-3090/pull/1331) by @noonghunna)
- feat(sgl/dual-fast): 2-session default — mem-fraction 0.95, max-running-requests 2 (#1329) ([#1329](https://github.com/noonghunna/club-3090/pull/1329) by @noonghunna)
- feat(qwen3.8): dual-ultrafast gains fp8 KV + FlashAttn via the FA2 plugin ([c511489](https://github.com/noonghunna/club-3090/commit/c511489a30960b1c2780101018d112f3fba58bf8))
- feat(qwen38): integrate prebuilt FlashAttention FP8 KV into ultramax ([d7bd7a5](https://github.com/noonghunna/club-3090/commit/d7bd7a5da056b743dcb5d4030635cef6dd183492))
- feat(qwen38): add hypermax FA2 FP8 KV profile for dual SM86 ([d35b3fa](https://github.com/noonghunna/club-3090/commit/d35b3fa4d167bb5c906276974ed29c7ad7b9d084))
- feat(probe): concurrent mode — two deep sessions, then compact one ([4bb3832](https://github.com/noonghunna/club-3090/commit/4bb3832487c86314d529015a221cedfa8e4d411d))
- feat(probe): report drafter acceptance and preemptions per turn (#1259) ([315ca4c](https://github.com/noonghunna/club-3090/commit/315ca4ca356997e8977d865e7b2c152610f94a9d))
- feat(bench): add deep-context-probe — the first instrument that reaches the regime users run in ([30027c6](https://github.com/noonghunna/club-3090/commit/30027c63de4cd52eb12cd2e08669bea1988080ff))
- feat(report): capture the engine's RESOLVED config + diff it against the shipped recipe (#1265) (#1286) ([#1286](https://github.com/noonghunna/club-3090/pull/1286) by @noonghunna)
- feat(report): surface the GPU power cap up front as a % of each card's default (#1277) ([#1277](https://github.com/noonghunna/club-3090/pull/1277) by @noonghunna)
- feat(engine): pin llama-cpp-local by DIGEST (b10920); widen the image-drift gate to all engines (#1273) ([#1273](https://github.com/noonghunna/club-3090/pull/1273) by @noonghunna)
- feat(engine): bump vllm-stable v0.27.1 -> v0.29.0; SPLIT the dflash2 backport (vllm#51581 is still open) (#1272) ([#1272](https://github.com/noonghunna/club-3090/pull/1272) by @noonghunna)
- feat(qwen3.8/vllm): enable prompt_tokens_details in the usage block (#1260) ([#1260](https://github.com/noonghunna/club-3090/pull/1260) by @noonghunna)
- feat(qwen3.8): wire @A1RM4X's W4A8 patch to every sgl/ slug ([6aa406c](https://github.com/noonghunna/club-3090/commit/6aa406c1493a98eefa1252ef8dc61be310df1e46))
- feat(qwen3.8): SGLang metrics + concurrency headroom, and an honest sampler contract across all three engines (#1244) ([#1244](https://github.com/noonghunna/club-3090/pull/1244) by @noonghunna)
- feat(sglang): first SGLang tier for Qwen3.8-27B — 11 sgl/ slugs on stock v0.5.19 (#1237) ([#1237](https://github.com/noonghunna/club-3090/pull/1237) by @noonghunna)


### 🎯 New models + serving paths

- Add MAMBA_RADIX_CACHE_STRATEGY env seam to SGLang composes (#1264) (#1412) ([#1412](https://github.com/noonghunna/club-3090/pull/1412) by @paulp83)


### 🐛 Bug fixes

- fix(report): spread partial-core bandwidth runs over every socket and die (#1500) ([#1500](https://github.com/noonghunna/club-3090/pull/1500) by @noonghunna)
- fix(report): measure host memory bandwidth the same way on any rig (#1499) ([#1499](https://github.com/noonghunna/club-3090/pull/1499) by @noonghunna)
- fix(records): attribute measurement records to the right slug, pods included (#1477) (#1497) ([#1497](https://github.com/noonghunna/club-3090/pull/1497) by @noonghunna)
- fix(health): autodetect the running endpoint; name the engine via engine-kind (#1495) ([#1495](https://github.com/noonghunna/club-3090/pull/1495) by @noonghunna)
- fix(gpu-mode): settings file per compose call; pass exported studio paths (#1466) (#1483) ([#1483](https://github.com/noonghunna/club-3090/pull/1483) by @noonghunna)
- fix(shm-cleanup): use `command grep` (test-no-bare-grep red since #1410) (#1474) ([#1474](https://github.com/noonghunna/club-3090/pull/1474) by @noonghunna)
- fix(sglang): SPEC_N=0 on dual-fast boots again (mem fraction 0.90 w/o drafter) (#1471) ([#1471](https://github.com/noonghunna/club-3090/pull/1471) by @noonghunna)
- fix(p2p): score SGLang's V1 custom all-reduce as on (PCIe rigs) (#1470) ([#1470](https://github.com/noonghunna/club-3090/pull/1470) by @noonghunna)
- fix(sglang): remap UUID CUDA_VISIBLE_DEVICES to ordinals; flag failed custom-AR setup (#1462) (#1469) ([#1469](https://github.com/noonghunna/club-3090/pull/1469) by @noonghunna)
- fix(switch): refuse a launch before tearing down the running slug (#1464) ([#1464](https://github.com/noonghunna/club-3090/pull/1464) by @noonghunna)
- fix(qwen3.8 template): accept reasoning_effort minimal and max (#1458) ([#1458](https://github.com/noonghunna/club-3090/pull/1458) by @noonghunna)
- fix(patches): list every slug that mounts a vendored chat template (+ guard) (#1457) ([#1457](https://github.com/noonghunna/club-3090/pull/1457) by @noonghunna)
- fix(qwen3.8 template): render a later system message in place — Claude Code on vLLM (#1456) ([#1456](https://github.com/noonghunna/club-3090/pull/1456) by @noonghunna)
- fix(omp): match the override keys to the served name — ThinkingCap slugs serve `thinkingcap38-27b` (#1444) ([#1444](https://github.com/noonghunna/club-3090/pull/1444) by @paulp83)
- fix(qwen3.8): render tool schemas with sorted keys so reordered keys keep the prefix cache (#1441) ([#1441](https://github.com/noonghunna/club-3090/pull/1441) by @noonghunna)
- fix(sglang): honour a request's reasoning_effort on the Qwen3.8 and ThinkingCap slugs (#1439) ([#1439](https://github.com/noonghunna/club-3090/pull/1439) by @noonghunna)
- fix(verify-full): stop failing concise and adaptive thinkers at [7/10] (#1429) ([#1429](https://github.com/noonghunna/club-3090/pull/1429) by @noonghunna)
- fix(composes): drafter entrypoint defaults to the flag's own depth (#1425) ([#1425](https://github.com/noonghunna/club-3090/pull/1425) by @noonghunna)
- fix(registry): sync max_num_seqs / mem_util with the composes; guard against drift (#1417) ([#1417](https://github.com/noonghunna/club-3090/pull/1417) by @noonghunna)
- fix(bench): detect SGLang collective runtime state (#1415) ([#1415](https://github.com/noonghunna/club-3090/pull/1415) by @TreyThomasCodes)
- fix(registry): order the ThinkingCap slugs like their qwen3.8-27b twins (#1413) ([#1413](https://github.com/noonghunna/club-3090/pull/1413) by @noonghunna)
- fix(ternary): thinking-row min_p 0.05 per the Bonsai 2 card and PrismML demo (#1411) ([#1411](https://github.com/noonghunna/club-3090/pull/1411) by @noonghunna)
- fix(kv-offload): stop /dev/shm leaks — unlink the disk-mode region, pre-boot cleanup (#1410) ([#1410](https://github.com/noonghunna/club-3090/pull/1410) by @noonghunna)
- fix(qwen3.8/sglang): act_format int8 on the W4A8-default SGLang tiers (#1409) ([#1409](https://github.com/noonghunna/club-3090/pull/1409) by @noonghunna)
- fix(bench): exit 0 on a clean run, not 1 (#1404) ([#1404](https://github.com/noonghunna/club-3090/pull/1404) by @noonghunna)
- fix(agents-a1): use native BF16 dtype (#1403) ([#1403](https://github.com/noonghunna/club-3090/pull/1403) by @TreyThomasCodes)
- fix(studio): pin step-voice pip deps to the validated image (#1401) ([#1401](https://github.com/noonghunna/club-3090/pull/1401) by @noonghunna)
- fix(studio): fetch Saganaki22's nodes from forks at pinned commits (#1394) (#1400) ([#1400](https://github.com/noonghunna/club-3090/pull/1400) by @noonghunna)
- fix(report): parse SGLang v0.5.20's dict-shaped server_args dump (#1399) ([#1399](https://github.com/noonghunna/club-3090/pull/1399) by @noonghunna)
- fix(fa2): keep fp8-KV prefill chunks inside the kernel's 2048 limit with 2+ sequences (#1358) ([edb2284](https://github.com/noonghunna/club-3090/commit/edb228499c4d7a5229ff3947a52c4a951c5761c5))
- fix(mimo): vendor a chat template that stops the Qwen3-Coder tool-call trap ([cf5c454](https://github.com/noonghunna/club-3090/commit/cf5c4544f7b2776ea1e3b8bf3ed8858b39624236))
- fix: make exllamav3 (TabbyAPI) visible to c3, the verify scripts and token counts (#1360) ([0dab6d9](https://github.com/noonghunna/club-3090/commit/0dab6d9c00d500c2ce22bfe0090f0064284ee997))
- fix(tests): repair test-registry-lookup's stale awk anchor (regression from #1330) ([02d2d18](https://github.com/noonghunna/club-3090/commit/02d2d18fdcfe9c16124a3e2aacdb38c59a8b34d7))
- fix(mimo-v2.6-9b): disjoint verify globs + drop the opt-in spec passthrough ([03429bf](https://github.com/noonghunna/club-3090/commit/03429bfcdbeb980edf5ffb124047bb9fbf53309b))
- fix(registry): re-canonicalize registry.yaml after the mimo entry ([12321d0](https://github.com/noonghunna/club-3090/commit/12321d07f0a872da0240f42ad33d52157b356ab4))
- fix(preflight): recognise our own fork images — 30 slugs skipped the weights check (#1247) ([4b1d599](https://github.com/noonghunna/club-3090/commit/4b1d599e1df9693554b1d9a47d06c718a3d6eb81))
- fix(preflight): refuse to invent a MODEL when we know better (#1330) ([1004324](https://github.com/noonghunna/club-3090/commit/1004324f12b59e294c8a10b846f00a63f16019c6))
- fix(deepseek-flash): --load-mode none, not --no-mmap — three slugs could not boot (#1370) ([e942850](https://github.com/noonghunna/club-3090/commit/e9428509e2c411967322e782810611f889135812))
- fix(litellm): route provider via the canonical engine resolver, not a private startswith ([54a8168](https://github.com/noonghunna/club-3090/commit/54a81680ac0a38df0ff290165b9185913bafb11e))
- fix(launch): hardware detector discarded VRAM above the SM floor (#1364) ([4157102](https://github.com/noonghunna/club-3090/commit/415710239bcabd9c2eaa801ed8dce25ea149c99e))
- fix(qwen3.8): ultrafast dflash2 header + 262K shipped default ([71c6869](https://github.com/noonghunna/club-3090/commit/71c686910dd9ad9c0b60b21618a056ee9dce675e))
- fix(bonsai-ternary): reasoning budget 8192 -> 32768, chosen by arithmetic ([7056947](https://github.com/noonghunna/club-3090/commit/70569470d373e65b989cfdda1dddd9ce8b14a9d3))
- fix(report): don't report a borrowed calibration verdict for an unchecked model ([55f192a](https://github.com/noonghunna/club-3090/commit/55f192a82cff79d6dee9eb863a899b67f5b6d031))
- fix(tests): allowlist engine-restart-guard.sh as sourced, not executed ([9001032](https://github.com/noonghunna/club-3090/commit/900103219c399d748d727ec0f50ce4d15368e7e6))
- fix(harness): fail loudly when the engine restarts mid-run ([39343b4](https://github.com/noonghunna/club-3090/commit/39343b464b520fe7f5b7f1fe528cbb7787703c8b))
- fix(searxng): pin the image — `latest` had frozen at a 4-month-old build ([291b80f](https://github.com/noonghunna/club-3090/commit/291b80f39c43c90e7d8cde63fe13c36850172205))
- fix(prism-mtp): digest-pin the engine image; reasoning budget 8192 -> 32768 ([e40d4e0](https://github.com/noonghunna/club-3090/commit/e40d4e0525816c8d4f5ee00b49382c0a1ab4a588))
- fix(sglang): correct the W4A8 tables — decode cost is ~2x what was published ([5005000](https://github.com/noonghunna/club-3090/commit/50050005cfa8a32c4643293746b8accb0f50696f))
- fix(tests): repair the two soak gates — incomplete baseline tree ([1a245f2](https://github.com/noonghunna/club-3090/commit/1a245f2b4e0dcce0eafe9e1a43f9b914b83e46dc))
- fix(tests): diagnose-estate's docker stub emulated one caller's argv ([2dd31e9](https://github.com/noonghunna/club-3090/commit/2dd31e9cc2aef0e1508fb2437e89b15644a298f1))
- fix(harness): exl3 rows are layer-split, not TP=2; drop stale soak-test advice ([6e2316c](https://github.com/noonghunna/club-3090/commit/6e2316c3af27e5a830e1611966f58ba63a22c2f7))
- fix(weights): size_gb was GiB on 8 entries, and one glob claimed a neighbour ([a357048](https://github.com/noonghunna/club-3090/commit/a357048302130b8af702717307376dfca589e217))
- fix(preflight): use the start-anchored matcher on composite docker lines ([ca7f287](https://github.com/noonghunna/club-3090/commit/ca7f28756fdb3b3dce6705b4d588fa4407f31a2a))
- fix(harness): derive "is this container ours?" from the registry, not a hand-list ([5fb41c2](https://github.com/noonghunna/club-3090/commit/5fb41c243d680b3415a7da31303de83bcdfb05fa))
- fix(preflight): size host RAM in decimal GB, matching the -GB header key ([37f74ed](https://github.com/noonghunna/club-3090/commit/37f74ed562d14b1e9dcf8163a88d8f6f5471b7bb))
- fix(weights): stop a variant's verify_glob claiming another variant's artifact ([addfcc7](https://github.com/noonghunna/club-3090/commit/addfcc7e65f95d604b8b796699d5827fef423fd2))
- fix(tests): setup-primary gate must read BOTH registry layers ([39dc7a6](https://github.com/noonghunna/club-3090/commit/39dc7a65dbf2b4f35ec3204d792f9feefd0e52be))
- fix(tests): diagnose-profile exit codes are a contract, not a boolean ([46ca61e](https://github.com/noonghunna/club-3090/commit/46ca61e58cd6fff3954bb29093448b519d63b048))
- fix(tests): stop the resolver test booting a 27B model, and gate the class ([56a342a](https://github.com/noonghunna/club-3090/commit/56a342aab1663c7f894cc1915c54654bd2b2e64a))
- fix(weights): give each Bonsai ternary variant its own verify_glob ([d3eb734](https://github.com/noonghunna/club-3090/commit/d3eb734289e4241d2955332ed697c25d0113f094))
- fix(c3): render drafter-less speculation with the same vocabulary as drafters ([a866d4c](https://github.com/noonghunna/club-3090/commit/a866d4c538a5cf9d3d33b12d955427c24b530f39))
- fix(emit): read weights metadata from BOTH registry layers ([60b9a6f](https://github.com/noonghunna/club-3090/commit/60b9a6ff5b3ead1966100a5bd7f98baeb05c5916))
- fix(harness): per-engine acceptance parsing for vLLM-modern and exl3 ([90d4478](https://github.com/noonghunna/club-3090/commit/90d447885d650dc582e661e6ad83424c8e139846))
- fix(registry-lookup): reap leaked tmp files — 433,584 of them / 130 GB on this rig ([2d272b1](https://github.com/noonghunna/club-3090/commit/2d272b162563a961d7f6d0947a6d214475d5ccff))
- fix(p2p): emit machine-readable interconnect state; make the AR knob universal (#1332) (#1336) ([#1336](https://github.com/noonghunna/club-3090/pull/1336) by @noonghunna)
- fix(p2p): attribute a 2-GPU nccl_only verdict to the operator, not the world>2 gate (#1332) (#1333) ([#1333](https://github.com/noonghunna/club-3090/pull/1333) by @noonghunna)
- fix(tests): re-baseline the kv-calc vllm/dual golden after #1328 ([014499f](https://github.com/noonghunna/club-3090/commit/014499f2fcf97b9328c2f3403f1f991f1b297315))
- fix(kv-calc): count the built-in MTP head as a KV-bearing layer (#1328) ([#1328](https://github.com/noonghunna/club-3090/pull/1328) by @noonghunna)
- fix(sglang): unbreak all 13 composes — CACHE[@] was written with literal \" quotes ([220ba5c](https://github.com/noonghunna/club-3090/commit/220ba5c833c960f9b5b37b826e2594cde9ab8b4e))
- fix(sglang): correct the GDN slot arithmetic and add prefix-cache knobs (#1319) (#1323) ([#1323](https://github.com/noonghunna/club-3090/pull/1323) by @noonghunna)
- fix(report): capture SGLang pool + state-slot lines, which were silently empty (#1320) ([#1320](https://github.com/noonghunna/club-3090/pull/1320) by @noonghunna)
- fix(tests): isolate the pytest fixtures from the machine's REAL local layer (#1318) ([#1318](https://github.com/noonghunna/club-3090/pull/1318) by @noonghunna)
- fix(tests): repair the 34 dead pytest tests and wire them into the gate (#1316) (#1317) ([#1317](https://github.com/noonghunna/club-3090/pull/1317) by @noonghunna)
- fix(spec-sweep): match the container to the arm's engine, not a hardcoded vllm ([1c731db](https://github.com/noonghunna/club-3090/commit/1c731dba28209372e4f0c583c10ba2a7e217eb97))
- fix(tests): the bare-grep scanner must not fire on comments ([a2a0ecf](https://github.com/noonghunna/club-3090/commit/a2a0ecf0719d6aa5c7a8efff6daf904122ddcd22))
- fix(setup): retry weight downloads instead of dying on one stall ([05ee8ab](https://github.com/noonghunna/club-3090/commit/05ee8ab84f7f31396d242108000558f935eb2ed0))
- fix(setup): surface WITH_ASSISTANT_DRAFT and the SPEC_N=0 way out ([ed7bda1](https://github.com/noonghunna/club-3090/commit/ed7bda142021c8a7d83a627d6b697d1ef4401821))
- fix(setup): fetch awq for gemma-4-26b-a4b, not the archived autoround tier ([b533560](https://github.com/noonghunna/club-3090/commit/b533560941c0bf3637c1fa0c9384d875dd082e39))
- fix(compose): run cache-mounting vLLM composes with the host GID ([39fd8c2](https://github.com/noonghunna/club-3090/commit/39fd8c2a6952f0a5f19983e1527a0a30528cbca2))
- fix(profiles): attribute hypermax API validation probes ([c762f38](https://github.com/noonghunna/club-3090/commit/c762f38bca25c6e05c32fcd37ec61776be32ebb0))
- fix(preflight): stop capturing a trailing backslash from escaped JSON paths ([7821734](https://github.com/noonghunna/club-3090/commit/78217346a6cd99d7ea41213f732ab648ff82ea3c))
- fix(probe): a zero acceptance gauge is unpopulated, not a dead drafter ([e41bc83](https://github.com/noonghunna/club-3090/commit/e41bc83ce671f3c4e63039153c1b836bb6b2b575))
- fix(probe): freeze the depth history — the feedback loop, not truncation ([c4a5fc2](https://github.com/noonghunna/club-3090/commit/c4a5fc2de6ed6d3d55f0e7112ed4590f3a17af11))
- fix(probe): breadth must not claim eviction it cannot observe (#1299) ([13cfc2e](https://github.com/noonghunna/club-3090/commit/13cfc2ec205a83ea1735964ec586e5d6677c8573))
- fix(probe): stop the depth probe poisoning its own history ([44bb832](https://github.com/noonghunna/club-3090/commit/44bb8322b45b336d01a57f5631c807bfba252f74))
- fix(probe): measure decode when the engine sends usage only once ([a875917](https://github.com/noonghunna/club-3090/commit/a87591738bb0a90110292ba517291a83f1e976b6))
- fix(compose): honour ESTATE_PORT in the 14 composes that ignored it ([7ff2b4d](https://github.com/noonghunna/club-3090/commit/7ff2b4d4c619eeacbc2140ac864a1c80f1379a37))
- fix(sglang): make the healthcheck able to fail when the service is unreachable ([36c339c](https://github.com/noonghunna/club-3090/commit/36c339ca5cd6d138494c3a0ce0d819b53f854090))
- fix(sglang): pass --enable-cache-report so prefix-cache hits reach clients ([34f7a6e](https://github.com/noonghunna/club-3090/commit/34f7a6eeb676b9d70ae8295abfaa9265b8b1fcfc))
- fix(sglang): a doc comment after a line continuation silently dropped every flag after it (#1296) ([#1296](https://github.com/noonghunna/club-3090/pull/1296) by @noonghunna)
- fix(soak): stop the client-timing ceiling deleting engine-reported decode rates (#1291) ([#1291](https://github.com/noonghunna/club-3090/pull/1291) by @noonghunna)
- fix(tests): give the fixture an `nvidia-smi -L` arm, and assert the precondition it enables (#1289) ([#1289](https://github.com/noonghunna/club-3090/pull/1289) by @noonghunna)
- fix(scripts): use `command grep` for every executed grep, and gate it repo-wide (#1287) ([#1287](https://github.com/noonghunna/club-3090/pull/1287) by @noonghunna)
- fix(harness): resolve engine family in ONE place; SGLang no longer mis-routes to the llama.cpp path (#1285) ([#1285](https://github.com/noonghunna/club-3090/pull/1285) by @noonghunna)
- fix(soak): read the engine's decode counter, and stop rendering unmeasurable turns as 0.0 (#1284) ([#1284](https://github.com/noonghunna/club-3090/pull/1284) by @noonghunna)
- fix(rig-state): resolve the power cap from its unit, and stop p2p_gpu_count emitting two lines (#1279, #1281) (#1283) ([#1283](https://github.com/noonghunna/club-3090/pull/1283) by @noonghunna)
- fix(quality): refuse a bare TOTAL when a pack scores 0/N (cause-agnostic structural-zero guard) (#1278) ([#1278](https://github.com/noonghunna/club-3090/pull/1278) by @noonghunna)
- fix(glm): point the drafter-missing remediation at scripts/setup.sh, not an out-of-repo wrapper (#1276) ([#1276](https://github.com/noonghunna/club-3090/pull/1276) by @noonghunna)
- fix(cockpit): probe the verify_glob's own dir for ABSENT, so a deleted nested-glob variant stops reporting "partial" (#1275) ([#1275](https://github.com/noonghunna/club-3090/pull/1275) by @noonghunna)
- fix(harness): resolve sglang-* containers to ENGINE_KIND=sglang (5 sites) (#1263) ([#1263](https://github.com/noonghunna/club-3090/pull/1263) by @noonghunna)
- fix(qwen3.8/llama.cpp): resolve the INSTRUCT sampler row in the entrypoint, once (#1258) ([#1258](https://github.com/noonghunna/club-3090/pull/1258) by @noonghunna)
- fix(glm): vendor a minja-compatible chat template — tool calling works (#1255) ([#1255](https://github.com/noonghunna/club-3090/pull/1255) by @noonghunna)
- fix(glm): document that tool calling is dead on llama.cpp, and stop printing a Qwen hint for it (#1254) ([#1254](https://github.com/noonghunna/club-3090/pull/1254) by @noonghunna)
- fix(qwen3.8): sgl super* slugs cannot fetch their drafter; SpecDecoding tail blank on 2 of 3 engines (#1252) ([#1252](https://github.com/noonghunna/club-3090/pull/1252) by @noonghunna)
- fix(harness): make acceptance + endpoint detection engine-aware (#1249) ([#1249](https://github.com/noonghunna/club-3090/pull/1249) by @noonghunna)
- fix(launchers): a user-set env var must win over the #246 profile default (#1243) ([#1243](https://github.com/noonghunna/club-3090/pull/1243) by @noonghunna)
- fix(residency): charge a single-card drafter to that card only (#1233) (#1236) ([#1236](https://github.com/noonghunna/club-3090/pull/1236) by @noonghunna)
- fix(quality-test): survive pipx two-token shebangs under set -e (#1234) ([#1234](https://github.com/noonghunna/club-3090/pull/1234) by @mgabor3141)


### 📊 Benchmarks + cross-rig data

- results: SGLang Qwen3.8-27B W4A8 + DFlash2 TP=4 bench (2026-09-09) ([1ed9cec](https://github.com/noonghunna/club-3090/commit/1ed9cec5c96311dfac26ab54bed9ebd39f93eaa4))


### 📝 Documentation

- docs(agents): working on a rig + fix stale defaults, examples, Tier 0 list (#1494) ([#1494](https://github.com/noonghunna/club-3090/pull/1494) by @noonghunna)
- docs(settings): last stale .env / kv-offload pointers (#1466) ([0960b00](https://github.com/noonghunna/club-3090/commit/0960b00ca26d95d84f6bb0dc38e3cdd1ec636d95))
- docs(config): point settings docs at ~/.config/club-3090 (#1466) (#1484) ([#1484](https://github.com/noonghunna/club-3090/pull/1484) by @noonghunna)
- docs(p2p): SGLang custom all-reduce — measured, kept off; fix stale SGLang note ([90299ef](https://github.com/noonghunna/club-3090/commit/90299ef77a6d623a8efffd313cc5851fc6b66784))
- docs(p2p): reference rig reproduces the Proxmox patched-P2P route ([c0be776](https://github.com/noonghunna/club-3090/commit/c0be776a431b14f3b057889d3ededca22db23cb6))
- docs: add validated Proxmox VFIO P2P route (#1455) ([#1455](https://github.com/noonghunna/club-3090/pull/1455) by @ensingerphilipp)
- docs(agents): add a Cautions section for coding agents ([4c2ad22](https://github.com/noonghunna/club-3090/commit/4c2ad2260d068282fa65741bb65889cef43f30e1))
- docs(agents): Hermes — recommend model.reasoning_echo for the club model ([059d071](https://github.com/noonghunna/club-3090/commit/059d0713999ad50a001cf725ade004e5a308c0b3))
- docs(agents): Hermes — resume, subagent cap, tools, status bar, live checks ([6df2b86](https://github.com/noonghunna/club-3090/commit/6df2b86b06f82684605697da517513fa073f8eb8))
- docs(agents): Claude Code section — verified on the reference rig, model id, what doesn't carry over ([a942bb5](https://github.com/noonghunna/club-3090/commit/a942bb5ac3197d486385bdf8abb2f0ee20af867c))
- docs(quality): describe run metadata and engine sampling flags in words (fixes test-quality-passthrough) ([349ebaf](https://github.com/noonghunna/club-3090/commit/349ebaf2193516c440ba87b0002dead0bd62aea3))
- docs(upstream): correct the stale ReplaySSM and qwen3coder rows ([e6e64d3](https://github.com/noonghunna/club-3090/commit/e6e64d332043d3229c29d972238f75e0646029cd))
- docs(byo): add Qwen3.8-27B FP8 + MTP row to the swap-weights examples ([9eddf1b](https://github.com/noonghunna/club-3090/commit/9eddf1b01194cce4984dbfdf91a3f34af831a3c0))
- docs(glm): correct the fork-image base in #28786 row; fix leloch RFC ref ([e3c967e](https://github.com/noonghunna/club-3090/commit/e3c967e1356763bba0d69a8631d8b45f91c9a9f5))
- docs(glm): record #28786 upstream fix; GLM template now fork-only (#1430) ([#1430](https://github.com/noonghunna/club-3090/pull/1430) by @paulp83)
- docs(qwen38): close out community runs #1380 / #1381 ([0a5ee5a](https://github.com/noonghunna/club-3090/commit/0a5ee5ae703a4b863a5514afdf2daa5b3dcfb477))
- docs: link the ThinkingCap (#1418) and KV offload (#1419) announcements ([701071c](https://github.com/noonghunna/club-3090/commit/701071c2ce0442ec6e40b1c1010d7abb5af9362c))
- docs(img): ThinkingCap-Qwen3.8 vs base Qwen3.8 chart for the announcement ([da4b1e8](https://github.com/noonghunna/club-3090/commit/da4b1e8d81ac3a70e304003c5dbbbae30a90bfc8))
- docs(env): document expandable_segments:False as an opt-in vLLM KV-pool lever ([63e99bd](https://github.com/noonghunna/club-3090/commit/63e99bd8615e8697c900cdc014c3f0defbb52dab))
- docs(sglang): refresh SGLANG.md at-a-glance to the shipped defaults ([5168715](https://github.com/noonghunna/club-3090/commit/5168715ba85eb8bcd4daf3e1ea8dcff767c010cc))
- docs(thinkingcap/sglang): dual-fast replica booted + verify-full PASS (2026-09-25) ([f38159f](https://github.com/noonghunna/club-3090/commit/f38159fb02a52f66fd9d9433ffb936da6627a774))
- docs(upstream): sgl#33713 re-tested on v0.5.20 — HiCache still write-only ([d783bf6](https://github.com/noonghunna/club-3090/commit/d783bf6ba73f5a60e007b5a046a6695e6cdbb2a5))
- docs(readme): restructure the README around "pick your path" (disc #498) ([71cea4f](https://github.com/noonghunna/club-3090/commit/71cea4f20ae1bba7f155464c7c866757e1a1e320))
- docs: rebuild the card pages around a generated slug table; add RUN_EVALS.md ([562c805](https://github.com/noonghunna/club-3090/commit/562c8051d968f7fd98cd044fcac87eb565bee15f))
- docs(qwen38-single-iq4xs): q4 KV does not cap the slug below Production ([d97118b](https://github.com/noonghunna/club-3090/commit/d97118b84691d1dc139597e5faf43bb467b58242))
- docs(benchmarks): record community Qwen3.8 runs #1339, #1380, #1381 ([15c0e44](https://github.com/noonghunna/club-3090/commit/15c0e44d615cfadf04d6b22a5ef0aab7e7c196d3))
- docs: ik-llama needs its OWN engine profile — 'split llama-cpp-local' misnamed the cause ([5c7d481](https://github.com/noonghunna/club-3090/commit/5c7d481f0ae7420c60f86b5eac6794961d146aba))
- docs(engine-flags): #1370 closed — strike the --no-mmap pin-drift row, note the new guard ([daa9957](https://github.com/noonghunna/club-3090/commit/daa99572a3093ee52fd44e58361ff55475a9e487))
- docs(engine-flags): refresh §7 against 4dc310a6 — #1369 and #1373 changed four of its rows ([55d8d11](https://github.com/noonghunna/club-3090/commit/55d8d1146a6f878376648ae5414ab10480901a76))
- docs(agents): tree-wide guards are Tier 0 — they run on every change, whatever the diff touches ([27388d3](https://github.com/noonghunna/club-3090/commit/27388d3957508c02b499e20f7ba5c6d9e851208a))
- docs: index ENGINE_FLAGS.md in the docs README ([daa2b28](https://github.com/noonghunna/club-3090/commit/daa2b2821a5c601ba446d02e76aa6d76772ab0f1))
- docs: add the engine-flag inventory (ENGINE_FLAGS.md) + link it from ARCHITECTURE ([96028d4](https://github.com/noonghunna/club-3090/commit/96028d4f03ad4cd4d17b2caafc5c618cf5a441f1))
- docs(exl3): both cpumoe headers stated a CPU-resident share the default had outgrown ([8c41137](https://github.com/noonghunna/club-3090/commit/8c41137e2c23de89b96440aa69869cb0236ad66f))
- docs(agents): sharpen the test-sweep scoping rule with the three cases that bite ([5a8be46](https://github.com/noonghunna/club-3090/commit/5a8be4654f592ecce0be6575ae80916b2eb20d7b))
- docs(bonsai-ternary): record that the 8192 reasoning budget TRUNCATES ([1d408cf](https://github.com/noonghunna/club-3090/commit/1d408cfaf47640c700042ecd5ee3ec15d67fad92))
- docs(exl3): retract the stale "container is ~9% slower" status_note ([0916a11](https://github.com/noonghunna/club-3090/commit/0916a11d32c1d101e043e892545668e364ad9b6a))
- docs(qwen3.8-27b): caveat the multi4/multi8 composes — fa2-fp8kv runs outside its validated envelope ([e5a212d](https://github.com/noonghunna/club-3090/commit/e5a212d66683c93aab917fd7c49ce3d694b9ac34))
- docs(prism-mtp): record the measured 8-pack in the compose header ([362ed54](https://github.com/noonghunna/club-3090/commit/362ed5410c7ade4541b1eb06aeeb4dc0b88dd5ae))
- docs(upstream): sglang #37500 + #36507 shipped in v0.5.20 ([552dd9e](https://github.com/noonghunna/club-3090/commit/552dd9ec47f9f3536ac3cd36c66eae2aa434946a))
- docs(p2p): re-land the #1332 sections, with the three wrong claims corrected ([fa79165](https://github.com/noonghunna/club-3090/commit/fa79165737ca29d76f8cff2fea3dea56d0b8d052))
- docs(p2p): the hard-reset failure mode, a ladder tier, and the DKMS initramfs trap (#1332) (#1335) ([#1335](https://github.com/noonghunna/club-3090/pull/1335) by @noonghunna)
- docs(qwen3.8-27b): the fp8 header table was the int4 sibling's, not a measurement ([af169b1](https://github.com/noonghunna/club-3090/commit/af169b1f93f6a69729e3fa94907e63a212f01397))
- docs(qwen3.8-27b): retract the dual-fast decode regression — it was the gate harness ([539860f](https://github.com/noonghunna/club-3090/commit/539860ffa0cbb9ec55a45965275b41a0b8e8f0d1))
- docs(qwen3.8-27b): refresh dual-fast citations after the 2-session default ([51606fd](https://github.com/noonghunna/club-3090/commit/51606fd118be62fe46b1a8125ff3a5e5d27cb1c3))
- docs(sglang): rewrite SGLANG.md for the shipped state; archive the 2026-05 EAGLE-3 page ([813b18d](https://github.com/noonghunna/club-3090/commit/813b18dfee5977eda8dc2369149856929cf79a12))
- docs: record the measured fp8-vs-bf16 decode A/B for dual-ultrafast ([68e8f30](https://github.com/noonghunna/club-3090/commit/68e8f3024e89c0eb15278b4f4aaa3e81ebc21d1e))
- docs(upstream): close the v0.29.0 mamba-align trigger — it fires on DFlash2 and buys +0.1% ([8e3f153](https://github.com/noonghunna/club-3090/commit/8e3f1533deb5aadd6fadd708899484281dc7380a))
- docs(sglang): record the measured mamba-state-slot / concurrency arithmetic in the dual composes (#1292) ([#1292](https://github.com/noonghunna/club-3090/pull/1292) by @noonghunna)
- docs(upstream): the align/DFlash2 crash was already filed AND is fixed in v0.29.0 ([c3551f5](https://github.com/noonghunna/club-3090/commit/c3551f52357111ae59cf46fd0d2eeda848a0aafb))
- docs(sglang): the DFlash2 headers named a drafter that stopped being the default in #1237 (#1266) ([#1266](https://github.com/noonghunna/club-3090/pull/1266) by @noonghunna)
- docs(qwen3.8/vllm): correct the --prefix-match-unit comment — pmu is also inert under MTP (#1262) ([#1262](https://github.com/noonghunna/club-3090/pull/1262) by @noonghunna)
- docs(sglang): warn that return_token_ids / return_prompt_token_ids / return_meta_info are refused under streaming (#1257) ([#1257](https://github.com/noonghunna/club-3090/pull/1257) by @noonghunna)
- docs(upstream): track ggml-org/llama.cpp#28786 (minja numeric dotted access) (#1256) ([#1256](https://github.com/noonghunna/club-3090/pull/1256) by @noonghunna)
- docs(upstream): track sglang#39096 — preferred-sampling-params inert on the chat path ([54bce70](https://github.com/noonghunna/club-3090/commit/54bce708bcba3537839b454eed5ddeea999f1015))
- docs(img): add SGLang-vs-vLLM chart + sgl c3 catalog screenshot ([a46d716](https://github.com/noonghunna/club-3090/commit/a46d716de8095abb3dbffede999c3b5ca2a6968e))
- docs(glm-5.3-flash): flag that -ub 2048 can crash long prefill (#1238) (#1241) ([#1241](https://github.com/noonghunna/club-3090/pull/1241) by @noonghunna)
- docs(qwen3.8-27b): fix reasoning-effort and thinking-default drift (#1239) (#1240) ([#1240](https://github.com/noonghunna/club-3090/pull/1240) by @noonghunna)


### 🧹 Maintenance

- test(c3): derive the curated profile-template count from the registry (#1496) ([#1496](https://github.com/noonghunna/club-3090/pull/1496) by @noonghunna)
- test(c3): stop tests leaving temp dirs on sys.path (#1493) ([#1493](https://github.com/noonghunna/club-3090/pull/1493) by @noonghunna)
- chore(settings): point stale hints at settings.sh (#1466) (#1488) ([#1488](https://github.com/noonghunna/club-3090/pull/1488) by @noonghunna)
- chore(services): bump and pin LiteLLM, Qdrant, Open WebUI, SearXNG (#1436) ([#1436](https://github.com/noonghunna/club-3090/pull/1436) by @noonghunna)
- test(engine-detection): assert sglang is in report.sh's override arm, not its exact shape (#1423) ([#1423](https://github.com/noonghunna/club-3090/pull/1423) by @noonghunna)
- test(spec-toggle): ship the real fa2 envelope helper into the stubbed /etc (#1358) ([1ff5ef6](https://github.com/noonghunna/club-3090/commit/1ff5ef68f1ecffdea82907347ce05c8e058a4038))
- chore(club3090): migrate 28 composes --no-mmap -> --load-mode none (#1370 follow-up) ([47eb544](https://github.com/noonghunna/club-3090/commit/47eb5444eadc1716d9d84a7e2e774995e1fe74c8))
- refactor(launch): retire the #246 Phase 1 KV-dtype injector — it was inert on every card (#1371) ([d367b10](https://github.com/noonghunna/club-3090/commit/d367b1014165e3ce0aaf72366e90027212f7732c))
- test(launch): neutralize the double-invocation harness for test-tests-never-launch ([e0b63af](https://github.com/noonghunna/club-3090/commit/e0b63af4837e1a525fdb7f9cd40ba4771c695f0f))
- test(launch): #1363 matrix guard — every slug x every hardware profile ([8085383](https://github.com/noonghunna/club-3090/commit/808538372e4a9fd7245827596899d7b17e720eb1))
- refactor(launch): key the concurrency knob by EngineProfile.type, not engine id ([ffb655f](https://github.com/noonghunna/club-3090/commit/ffb655fad42043dffccc53f5ab19cea0263fd70c))
- chore(sglang): bump the stable pin v0.5.19 -> v0.5.20 ([a2a3dea](https://github.com/noonghunna/club-3090/commit/a2a3deaaef85c0114bb532213ccdaf5104ac476e))
- test(engine-kind): gate hand-listed container prefixes (arm 5) ([702c89e](https://github.com/noonghunna/club-3090/commit/702c89e8ffe59a029f3fd3bc4cff1822b71f11dc))
- chore(owui): bump Open WebUI v0.11.0 -> v0.11.3 ([3520076](https://github.com/noonghunna/club-3090/commit/35200765a080e07e36fa4ba28722947b0e00a379))
- test: move the remaining fixture ports above the product port space ([397dd82](https://github.com/noonghunna/club-3090/commit/397dd82ca37ade92d0f6f07c5a3aaeb26b5cba34))
- test(bench-capture): move fixture ports above the product port space ([d117763](https://github.com/noonghunna/club-3090/commit/d117763657da0de53341be3ab8f4fd08c7855de7))
- test(compose): gate env vars that are declared but read by nothing ([3086161](https://github.com/noonghunna/club-3090/commit/3086161a3dca53e2297f9886357d8c3ca494fd28))
- test(compose): gate malformed array quoting, and fix a blind spot that hid it ([69f017a](https://github.com/noonghunna/club-3090/commit/69f017aa3f4b084e8d7ec8b228c35b0651970275))
- test(fa2): import importlib.metadata before patching pathlib.Path ([3c27e8e](https://github.com/noonghunna/club-3090/commit/3c27e8eb4c22bc36e718e3ce3b60e69c1959ba61))
- test(qwen38): record native FA2 validation and memory limits ([099bbe4](https://github.com/noonghunna/club-3090/commit/099bbe43112cfe8b2e1c8adcb8b1c37c9f7d75a3))
- test(qwen38): finish hypermax context vision and quality validation ([eae04ac](https://github.com/noonghunna/club-3090/commit/eae04ace695533104a123eaf985460e0df6dddba))
- test(probe): cover the wall basis and pin the basis order ([eb36423](https://github.com/noonghunna/club-3090/commit/eb36423bad2c62e64df3268ec8f015e72ae919f1))


### 🧹 Other

- agents: Hermes Agent setup (scripts/hermes-setup.sh + docs), tested through the gateway (#1459) ([#1459](https://github.com/noonghunna/club-3090/pull/1459) by @noonghunna)
- agents: pi setup (scripts/pi-setup.sh + docs), tested through the gateway (#1451) ([#1451](https://github.com/noonghunna/club-3090/pull/1451) by @noonghunna)
- omp: don't limit omp to club models; meter section; Claude Code status on vLLM (#1449) ([#1449](https://github.com/noonghunna/club-3090/pull/1449) by @noonghunna)
- agents: statusline cache meter, gateway/models.yml snippets, fallback set-up + enabledModels (#1448) ([#1448](https://github.com/noonghunna/club-3090/pull/1448) by @noonghunna)
- omp: pin the Qwen3.8 reply cap; document what the gateway sets; link the doug.sh articles (#1445) ([#1445](https://github.com/noonghunna/club-3090/pull/1445) by @noonghunna)
- litellm: move rig-specific routes out of the tracked catalog into a gitignored config.local.yaml (#1446) ([#1446](https://github.com/noonghunna/club-3090/pull/1446) by @noonghunna)
- perf(sglang): --sleep-on-idle on every SGLang compose (idle CPU ~2 cores -> <0.5) (#1443) ([#1443](https://github.com/noonghunna/club-3090/pull/1443) by @noonghunna)
- Fix ExLlamaV3 benchmark telemetry (#1420) ([#1420](https://github.com/noonghunna/club-3090/pull/1420) by @TreyThomasCodes)
- Fix test-bench-capture triad branch for numpy-less rigs (#1422) ([#1422](https://github.com/noonghunna/club-3090/pull/1422) by @paulp83)
- perf(registry-emit): parse composes with libyaml's CSafeLoader when available (#1382) ([6290828](https://github.com/noonghunna/club-3090/commit/6290828e3d31bbfec774c45a4580ee6f1d679c6e))
- perf(setup): picker reads the catalog, GPUs and registry once (#1382) ([fcf7090](https://github.com/noonghunna/club-3090/commit/fcf7090fe2a7daf899f6004a556672c9a16ffecd))
- perf(compose-meta): read header fields without forking per line (#1382) ([121e80c](https://github.com/noonghunna/club-3090/commit/121e80cc8bfd8f9ecf39fb37a6b337830c5d7e34))
- litellm: emit hosted_vllm provider for local vLLM routes ([d63bb8d](https://github.com/noonghunna/club-3090/commit/d63bb8d9e27f3b449c05e5e8e081bf90af020faa))
- Revert "docs(p2p): the hard-reset failure mode, a ladder tier, and the DKMS initramfs trap (#1332) (#1335)" ([5596a92](https://github.com/noonghunna/club-3090/commit/5596a92daafb850fbfbccb2c26a1a815fed65a85))
- Track sglang#32468 — draft embed/lm_head freed after KV pool sizing ([1e4f6e2](https://github.com/noonghunna/club-3090/commit/1e4f6e245ab3b09316effcd3313fd94c4c8a6faa))
- Retract our #33713 root cause; #33450 does not apply to GDN ([c69618f](https://github.com/noonghunna/club-3090/commit/c69618fb4cfe9a4fcd0795a09c6447b7eb9dc0b0))
- Track five SGLang upstream rows from the concurrency investigation ([080c86d](https://github.com/noonghunna/club-3090/commit/080c86d9959e59c4077acab99ed210f5b9c97004))
- qwen3.8-27b: measure W4A8 on vLLM ultrafast, ship it ON, and correct the SGLang W4A8 comments (#1315) ([#1315](https://github.com/noonghunna/club-3090/pull/1315) by @noonghunna)
- Merge #1313: match the spec-sweep container to the arm's engine (@paulp83) ([#1313](https://github.com/noonghunna/club-3090/pull/1313) by @noonghunna)
- Merge #1314: the bare-grep scanner must not fire on comments ([#1314](https://github.com/noonghunna/club-3090/pull/1314) by @noonghunna)
- Merge #1312: fix the gemma setup-then-switch journey (#1303, #1304, #1305) ([#1312](https://github.com/noonghunna/club-3090/pull/1312) by @noonghunna)
- Merge #1311: dual-ultrafast gains fp8 KV + FlashAttn via the FA2 plugin ([#1311](https://github.com/noonghunna/club-3090/pull/1311) by @noonghunna)
- Merge #1310: run cache-mounting vLLM composes with the host GID ([#1310](https://github.com/noonghunna/club-3090/pull/1310) by @noonghunna)
- Merge #1274: FlashAttention FP8 KV on consumer SM — lands the ultramax tier (@AntonProkopyev) ([#1274](https://github.com/noonghunna/club-3090/pull/1274) by @noonghunna)
- Merge #1307: preflight — stop capturing a trailing backslash from escaped JSON drafter paths ([#1307](https://github.com/noonghunna/club-3090/pull/1307) by @noonghunna)
- Merge #1302: probe concurrent mode — two deep sessions, then compact one ([#1302](https://github.com/noonghunna/club-3090/pull/1302) by @noonghunna)
- Merge #1298: deep-context-probe — an instrument that reaches 140K, and four fixes to itself ([#1298](https://github.com/noonghunna/club-3090/pull/1298) by @noonghunna)
- Merge #1301: emit prefix-cache hits, fix the SGLang healthcheck, honour ESTATE_PORT ([#1301](https://github.com/noonghunna/club-3090/pull/1301) by @noonghunna)
- Merge #1248: vendor @A1RM4X's SGLang W4A8 patch and wire it to every sgl/ slug ([#1248](https://github.com/noonghunna/club-3090/pull/1248) by @noonghunna)
- sglang: AutoRound W4A8 v0.5.19 patch + installer + patches.yml entry (shape-guard fix) ([71e8ae9](https://github.com/noonghunna/club-3090/commit/71e8ae9232cd7bf76af0bb293406d8d03d5d0563))



[Pin: `git checkout v0.12.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.11.0...v0.12.0)
## v0.11.0 — 2026-09-10


### ⚠️ Cliffs, gotchas, regressions

- Merge #1150: allow --spec-file in the quality-test doc drift guard (regression from #1143) ([#1150](https://github.com/noonghunna/club-3090/pull/1150) by @noonghunna)


### ✨ Features

- feat(glm-5.3-flash): add static-offload tier for low-host-RAM rigs (#1235) ([#1235](https://github.com/noonghunna/club-3090/pull/1235) by @noonghunna)
- feat(glm-5.3-flash): add DevQuasar Q2_K + Q3_K_M K-quant slugs (#1231) ([#1231](https://github.com/noonghunna/club-3090/pull/1231) by @noonghunna)
- feat(engines): register sglang-stable + define the sglang patch contract (#1228) ([#1228](https://github.com/noonghunna/club-3090/pull/1228) by @noonghunna)
- feat(scripts): add compaction-probe — does TPS drop AFTER a compaction? ([1f8181b](https://github.com/noonghunna/club-3090/commit/1f8181bc2ec7eb9056c3ea3eafb8d0091e0d07be))
- feat(c3): manage the local layer from the cockpit — list, rename, edit, remove (#1153) (#1210) ([#1210](https://github.com/noonghunna/club-3090/pull/1210) by @noonghunna)
- feat(catalog): rename + update for local entries — the shadowing remedy we owed (#1209) ([#1209](https://github.com/noonghunna/club-3090/pull/1209) by @noonghunna)
- feat(switch): `--local` filter and a provenance marker on local rows (#1207) ([#1207](https://github.com/noonghunna/club-3090/pull/1207) by @noonghunna)
- feat(catalog): scripts/catalog.sh + a local ENGINE layer, so a user's own build can register (#1202 P4) (#1206) ([#1206](https://github.com/noonghunna/club-3090/pull/1206) by @noonghunna)
- feat(profiles): hard-cut the `local/` namespace — local slugs take `<engine>/<name>` (#1205) ([#1205](https://github.com/noonghunna/club-3090/pull/1205) by @noonghunna)
- feat(profiles): make catalog provenance a first-class `origin` field; core wins (#1204) ([#1204](https://github.com/noonghunna/club-3090/pull/1204) by @noonghunna)
- feat(c3): used/total anchor line + full-width warnings in the VRAM split ([f39f2a5](https://github.com/noonghunna/club-3090/commit/f39f2a52ae8c16769e37aa5bd127229ca0344707))
- feat(qwen3.8-27b): port the MAMBA_BLOCK_SIZE knob to the other seven vLLM composes ([4ce708f](https://github.com/noonghunna/club-3090/commit/4ce708f34b3558906c46461927501f7e70b4f993))
- feat(qwen3.8-27b): dual-fast MAMBA_BLOCK_SIZE knob — recovers ~20% effective KV pool on hybrid-GDN (2x242K concurrent, 0 preemptions) ([9805097](https://github.com/noonghunna/club-3090/commit/98050979e3820dab99eb445aeacd53beda454f57))
- feat(vram-breakdown): join CUDA ordinals to GPUs by PCI bus id (#1118 §4 option A) + RESULT-1118 ([8368bd7](https://github.com/noonghunna/club-3090/commit/8368bd75f417ed2ed16c76dac360c33396c43850))
- feat(c3): estate-bar VRAM breakdown with per-GPU drill-down (#1118) ([ee8126d](https://github.com/noonghunna/club-3090/commit/ee8126d2e9100a83cf286174f1faf4bea1167fe3))
- feat(vram-breakdown): --json mode + negative-unaccounted clamp (#1118) ([53e7090](https://github.com/noonghunna/club-3090/commit/53e70901cdfe54daffb87c9e593c3f2c40ff8d53))
- feat(glm-5.3-flash): wire KV_TYPE on the dual moecache compose (default f16) ([138cfc9](https://github.com/noonghunna/club-3090/commit/138cfc9c11243e06ef568cb69fe1a94c0dd730ff))
- feat(profiles): demote.py — remove a local model, with an end-to-end lifecycle test ([68e5fe4](https://github.com/noonghunna/club-3090/commit/68e5fe434d33784eca16bb920b595a637c75ada0))
- feat(c3): view the compose behind a slug — [c] opens it, read-only ([d2e0d56](https://github.com/noonghunna/club-3090/commit/d2e0d56375863c349f2b4746086572dca64b718d))
- feat(c3): Doctor's checks are a keyboard list — ↑/↓ pick, ⏎ runs ([1d6c753](https://github.com/noonghunna/club-3090/commit/1d6c75338fbc5d8694e777dc61a2852bd5fe49cc))
- feat(c3): Route-K — ① accepts a compose you already wrote (#1153) ([8ee1c08](https://github.com/noonghunna/club-3090/commit/8ee1c080811bfe77cfb02cba672f738ade619c24))
- feat(promote): state the written layer, pose the default, and un-break the test fixture (#1142) ([f248b2d](https://github.com/noonghunna/club-3090/commit/f248b2d5321bc697d6dbcb75e1bc3b08f2723651))
- feat(byom): keep local models out of the curated port band; warn what destroys the layer ([514040f](https://github.com/noonghunna/club-3090/commit/514040f12c335a1b29d89d0195db3e36bd199f0b))
- feat(qwen3.8-27b): wire ASYNC_SCHED=off on dual-max — vllm#50021 mitigation (1), drafter kept ([cc6a494](https://github.com/noonghunna/club-3090/commit/cc6a4940b122875882f1ad1cd6ce2a740f2a8dfc))
- feat(qwen3.8-27b): bare passthroughs for VLLM_CACHE_ROOT and VLLM_LOG_STATS_INTERVAL ([a9061d9](https://github.com/noonghunna/club-3090/commit/a9061d96adaf8c48b963f5163d94b6126cdebfe3))
- feat(qwen3.8-27b): ship thinking by default across all 22 composes ([19e3e82](https://github.com/noonghunna/club-3090/commit/19e3e8230d3c7e682e2be92ea71f8c856b5d0a26))
- feat(bench): break the VRAM figure down by component in CAPTURE: VRAM ([2d78472](https://github.com/noonghunna/club-3090/commit/2d784720f44fa93e25268e747ef0d513dd7686ff))
- feat(deepseek-vision): catalog the model; make -t portable across 19 composes ([6f4958a](https://github.com/noonghunna/club-3090/commit/6f4958a8fb42878972fbdefc4ecf9710b74ca0ef))
- feat(engine): pin GLM + Qwen Flash to moe-cache v1.6-rc0 ([9383525](https://github.com/noonghunna/club-3090/commit/9383525410dba40403f858aa23f617c58a86ce43))
- feat(bench): add the decode-at-depth leg the suite was missing ([73064e4](https://github.com/noonghunna/club-3090/commit/73064e434920f89a95bef0429d7cdbdc438b4a6b))
- feat(preflight,report): detect THP shmem misconfiguration on offload slugs ([402d326](https://github.com/noonghunna/club-3090/commit/402d326c7c19834e41c7d7e7541b43a98ca06673))
- feat(concurrency-probe): warn when served slots < requested N ([005f92f](https://github.com/noonghunna/club-3090/commit/005f92f03652ac602cfe7359e8d136e32385b027))
- feat(scripts): add hugepages.sh — THP check/apply for CPU-offload MoE ([0091e54](https://github.com/noonghunna/club-3090/commit/0091e5420d1d541b106b97cd9049785589735d83))
- feat(glm-5.3-flash): add the UD-IQ3_XXS quant (dual/multi4/multi8) ([dfd4917](https://github.com/noonghunna/club-3090/commit/dfd49173f9f5614cc134215bc5f097a6996ff90d))
- feat(inkling): migrate to the v1.5 engine; set the vendor sampler ([0d1ed5d](https://github.com/noonghunna/club-3090/commit/0d1ed5d5b15c1c0ffcb93f1d1cd3588823404017))
- feat(deepseek): migrate the moecache slugs to the v1.5 engine ([8bcdb7b](https://github.com/noonghunna/club-3090/commit/8bcdb7b7341a5185d51ce6e103d61dd9869f2056))
- feat(qwen3.8-flash-next): ship ngram-mod speculation ON by default ([c39fad8](https://github.com/noonghunna/club-3090/commit/c39fad8790769bad882ea0ff3d998459903de74e))
- feat(qwen3.8-flash-next): catalog the model (dual/multi4/multi8) ([0472a19](https://github.com/noonghunna/club-3090/commit/0472a19d5e2d8cce1f202f092afb48861a7af7a2))
- feat(verify-full): add capability-probed vision check [10/10] ([7765403](https://github.com/noonghunna/club-3090/commit/776540368454ffc2c8ac2c59bcc3e8c87131427f))
- feat(catalog): add GLM-5.3-Flash — 3 slugs on moe-cache engine v1.5 ([3144113](https://github.com/noonghunna/club-3090/commit/314411365a160c1721de6e15de755e9ba6333e21))
- feat(concurrency-probe): make the sampler configurable, default unchanged ([a22be4b](https://github.com/noonghunna/club-3090/commit/a22be4b8c001b17aa63cd35371177278de491201))
- feat(qwen3.8-27b): mamba-align prefix caching on MTP composes — cuts between-turn TTFT (#1093) ([#1093](https://github.com/noonghunna/club-3090/pull/1093) by @noonghunna)
- feat(kv-calc): llama.cpp VRAM projection — kills kvcalc_key SKIP for priced llama slugs ([4d409c8](https://github.com/noonghunna/club-3090/commit/4d409c87694dd09bb98d8bd92e18a8213e9c33cd))
- feat(deriver): ModelSpec M5 — GDN/SWA/MLA family extractors (GGUF verified) ([5edc339](https://github.com/noonghunna/club-3090/commit/5edc339af0df3ebcf140f1b495af8be3cea1d98e))
- feat(promote): ModelSpec M4 — typed spec is the canonical write-path input ([84144e0](https://github.com/noonghunna/club-3090/commit/84144e0739d69167ac15c1bb6e6c822583c66542))
- feat(deriver): ModelSpec M5-MoE — expert facts from config.json AND GGUF headers ([852d0bd](https://github.com/noonghunna/club-3090/commit/852d0bdacaab02b066dd6bda17db9d4e29ec710e))
- feat(qwen3.8-27b): seqs=8 fast-tier default + crash-fixes on all vLLM composes (#1091) ([#1091](https://github.com/noonghunna/club-3090/pull/1091) by @noonghunna)
- feat(concurrency-probe): opt-in WARMUP gate for the live --sweep path (#1088) ([#1088](https://github.com/noonghunna/club-3090/pull/1088) by @noonghunna)
- feat(qwen3.8-27b/dual-fast): vendor FlashInfer decode-buffer unpin (#1051) — unlocks MTP concurrency (#1089) ([#1089](https://github.com/noonghunna/club-3090/pull/1089) by @noonghunna)
- feat(deriver): ModelSpec M1–M3 — typed, provenance-labeled specs through Bring→Promote ([4a29ab5](https://github.com/noonghunna/club-3090/commit/4a29ab57d42a1d587de1042fa5dfd9535f94a063))
- feat(catalog): one-sentence description on every model profile ([cea3c00](https://github.com/noonghunna/club-3090/commit/cea3c00510d0f76e089648e2f599dabf33cf1bff))
- feat(c3): log-follow underline tracks only the newest batch ([9f7e451](https://github.com/noonghunna/club-3090/commit/9f7e451e6c02ef8b9c61f39d2e114e00fdc8297f))
- feat(c3): underline tint + colored following/paused follow state ([5af538c](https://github.com/noonghunna/club-3090/commit/5af538c978865f1d4ed0e7a89fe6e6fe674cab1e))
- feat(c3): [f] log-follow tick — 2s poll with anchor dedupe ([7749588](https://github.com/noonghunna/club-3090/commit/77495887b0ce81e796aa014dc2c409b04fa8cf9b))
- feat(c3): arm/pause/disarm the [f] log-follow with live title ([e1dc078](https://github.com/noonghunna/club-3090/commit/e1dc078f05031592d70e858801f7ecd30468d130))
- feat(c3): wire [f] log-follow binding, context gate, palette + hint ([78f878e](https://github.com/noonghunna/club-3090/commit/78f878e7994d4f462c9b6f9064f2b20c68342e9f))
- feat(tui-core): LivePane tail-reader scroll-follow + set_title ([a23c01e](https://github.com/noonghunna/club-3090/commit/a23c01e9573915888151bd860918070ad84fbd50))
- feat(c3): catalog column sort + first-run guided path ([a3ed372](https://github.com/noonghunna/club-3090/commit/a3ed3723efc617c8c115d3c818bf99f9c226af7d))
- feat(quality): #983+#981 — both-modes flag, version-stamped Quality lines, card wiring ([e758ca3](https://github.com/noonghunna/club-3090/commit/e758ca39a253a1d174772cb6b5fd04b493d0b582))
- feat(c3): your-rig TPS/8pk columns + estate KV-pool line + quit guard ([04d358d](https://github.com/noonghunna/club-3090/commit/04d358db2c24ec2dbd3ee0f5ff3e0586b91c8b46))
- feat(quality): #987+#1023 — pass-through + promoted flags + drift guard ([8afb751](https://github.com/noonghunna/club-3090/commit/8afb7511a7aa88f7b1d3b488f88811dd786db59a))
- feat(export): export_pr adapted to registry.yaml storage + sys.path guard port ([2246259](https://github.com/noonghunna/club-3090/commit/22462598c8fb5d47f03e3c6877bd23ecfe44b317))
- feat(registry): registry-as-data — catalog moves to registry.yaml, compose_registry.py becomes loader+API shim ([c423258](https://github.com/noonghunna/club-3090/commit/c423258a5c2685606ea120730b26e81c3e082fd5))
- feat(c3): boot-log KV back-solve [K] + ADDING_MODELS contract-reference rewrite ([fd539c0](https://github.com/noonghunna/club-3090/commit/fd539c0bbf8e467975dc92d19c872cd4649d465c))
- feat(sampler): llama.cpp rows in registry + guard argv mode; thinking-pin persistence ([6612554](https://github.com/noonghunna/club-3090/commit/661255493b33c163d439705ec05634bca7ff298b))
- feat(c3): PR-export bundle + optimizer brain + sys.path contamination fix ([1542c6a](https://github.com/noonghunna/club-3090/commit/1542c6aecca366495a845272c73e80c473fbb0b9))
- feat(deriver): #984-adjacent P3 — GGUF header KV extraction ([7d5ce31](https://github.com/noonghunna/club-3090/commit/7d5ce3103cdca365337d4c849f6e5e9b7d6acf25))
- feat(gateway): registry-derived routes for gemma/deepseek/35b/gemma-12b/deckard ([6613fa6](https://github.com/noonghunna/club-3090/commit/6613fa6203f274e995e65e977c678466af49882f))
- feat(c3): #1014 Layer 3 — tri-state thinking toggle + reset-to-card-defaults ([27c89e7](https://github.com/noonghunna/club-3090/commit/27c89e77fda3e7c4690bc22448fc5938d6594d45))
- feat(c3): HF search browser on the Bring lane — search the Hub before Inspect ([6ea7734](https://github.com/noonghunna/club-3090/commit/6ea773400f333bb9c5a151744f5a71a1112a3dd0))
- feat(registry): shared lookup helper + fix two live hand-copy drift bugs ([4192695](https://github.com/noonghunna/club-3090/commit/4192695ab59c349b8498531b40ecb09b33c3ab6b))
- feat(sampler): #984/#1014 L1+L2 — sampler follows ENABLE_THINKING; profiles in registry ([ea24343](https://github.com/noonghunna/club-3090/commit/ea24343dfd98f89777ac6c5d73bcd6cd0642f7b1))
- feat(preflight): #1042 — catch missing weight shards before the engine does ([fdc7fbd](https://github.com/noonghunna/club-3090/commit/fdc7fbdc44e554d2df5ddc85333e5bd96865c757))
- feat(gateway): #1078 LiteLLM local config generated from the registry ([16d3b56](https://github.com/noonghunna/club-3090/commit/16d3b56a238f9ba4e81be91dcd11c514f6ab9130))
- feat(registry): served_name as a first-class emitted fact ([0dd6ed8](https://github.com/noonghunna/club-3090/commit/0dd6ed8e1b1d7fab503219ed246b11d1b6ba3a71))
- feat(registry): strict profile-key validation — unknown YAML keys fail loudly ([d65126c](https://github.com/noonghunna/club-3090/commit/d65126c2b3b4fa580ceba948424bbbb6dc8b9928))
- feat(c3): smooth animated horizontal scroll on wide tables (shift+←/→) ([24afc71](https://github.com/noonghunna/club-3090/commit/24afc71aa67141e5e496c25497f4d7477f09386a))
- feat(c3): model-info popup, default markers, real promote flow, degraded-catalog surfacing ([bad5913](https://github.com/noonghunna/club-3090/commit/bad59135176c73e74f978ff974f4e3e90c3bc9e8))
- feat(registry): profiles-local community layer + promote executor ([5d800e9](https://github.com/noonghunna/club-3090/commit/5d800e99de26dae78da159d0da964dbba33432e2))
- feat(setup): registry-derived front door + scoped add-model preflight ([cb6d261](https://github.com/noonghunna/club-3090/commit/cb6d26115f88a655b9a95f53eebf69061debc3a9))
- feat(tests): gate litellm gateway ports resolve to registry (#1062) ([df2bdcd](https://github.com/noonghunna/club-3090/commit/df2bdcdb7370edd352f7e64f89ffccda954754f1))
- feat(qwen3.8): DFlash2 speed×fidelity tiers + iq4xs slug + port hygiene (#1072) ([#1072](https://github.com/noonghunna/club-3090/pull/1072) by @noonghunna)
- feat(qwen3.8-27b): swap single-card llama.cpp slug to UD-IQ4_XS ([dbbf733](https://github.com/noonghunna/club-3090/commit/dbbf7339378864e34e6590b7ff8140bb29e8b540))
- feat(concurrency-probe): live N×ctx --sweep matrix, card, compose rec (#1057) ([#1057](https://github.com/noonghunna/club-3090/pull/1057) by @noonghunna)
- feat(qwen3.8-27b): default reasoning_effort to medium on the llama.cpp slugs (#1021) ([#1021](https://github.com/noonghunna/club-3090/pull/1021) by @noonghunna)
- feat(qwen3.8-27b): default reasoning_effort to medium when thinking is on (#1020) ([#1020](https://github.com/noonghunna/club-3090/pull/1020) by @noonghunna)
- feat(baselines): record vllm/qwen38-27b-dual-fast on the v0.27.1 pin (#1016) ([#1016](https://github.com/noonghunna/club-3090/pull/1016) by @noonghunna)
- feat(qwen3.8-27b): ship the fast tier W4A8 by default (#1008) ([#1008](https://github.com/noonghunna/club-3090/pull/1008) by @noonghunna)
- feat(qwen3.8-27b): add the NVFP4 tier — single + dual (#1007) ([#1007](https://github.com/noonghunna/club-3090/pull/1007) by @noonghunna)
- feat(qwen3.8-27b): add the AutoRound INT4 "fast" tier — dual/multi4/multi8 (#1003) ([#1003](https://github.com/noonghunna/club-3090/pull/1003) by @noonghunna)
- feat(concurrency-probe): emit tail latency and engine-side admitted concurrency (#1002) ([#1002](https://github.com/noonghunna/club-3090/pull/1002) by @noonghunna)
- feat(qwen3.8-27b): add the model catalog — 5 slugs, 2 engines, 3 booted (#990) ([#990](https://github.com/noonghunna/club-3090/pull/990) by @noonghunna)
- feat(catalog): llamacpp-club3090 engine + DeepSeek moe-cache slugs ([3fb98b4](https://github.com/noonghunna/club-3090/commit/3fb98b46ffff15178137d33e5c3de0e51f0d993d))
- feat(launch-compat): per-card expert-cache reserve floor ([75e3cd2](https://github.com/noonghunna/club-3090/commit/75e3cd23b1332ae8ed000da6bf4e63d70a9e152d))
- feat(residency): additive auto-sizer calibrated from #931 — replaces the x0.55 guard (#937) ([#937](https://github.com/noonghunna/club-3090/pull/937) by @noonghunna)
- feat: auto-detect club-3090 endpoint for Claude Code (#898) ([#898](https://github.com/noonghunna/club-3090/pull/898) by @paulp83)
- feat(p2p-validate): report peer vs host-staged bandwidth, subordinate to the verdict (#926) ([#926](https://github.com/noonghunna/club-3090/pull/926) by @noonghunna)
- feat(c3): surface offload slugs properly + wire setup.sh + fix two #905 regressions (#908) ([#908](https://github.com/noonghunna/club-3090/pull/908) by @noonghunna)
- feat(deepseek-flash): CPU-offload slugs + marker-scoped offload guards (#905) ([#905](https://github.com/noonghunna/club-3090/pull/905) by @noonghunna)
- feat(scripts): p2p-validate — collective-level P2P check (#902) ([#902](https://github.com/noonghunna/club-3090/pull/902) by @noonghunna)
- feat(bench): --quick preset for A/B sweeps (#832) ([c657e67](https://github.com/noonghunna/club-3090/commit/c657e67d6683a16ffe9136dc156ee8c153bca580))
- feat(owui): bump v0.9.6 -> v0.11.0 + DeepSeek lane + key-count fix (#807) ([e4abbb1](https://github.com/noonghunna/club-3090/commit/e4abbb129e93d440d5073641c335d81b0fdd6df9))
- feat(dual-nvfp4): fold #849 — first native-FP4 validation + envelope correction ([fa502b4](https://github.com/noonghunna/club-3090/commit/fa502b44bf8a1f2e11242cace72297f0f67ac0be))
- feat(gemma): production-gate Google QAT TP4 ([f698189](https://github.com/noonghunna/club-3090/commit/f698189796a4bb83ec8f94dd030b9d15c6db7b6f))
- feat(gemma): add official QAT TP4 profile ([b8b714f](https://github.com/noonghunna/club-3090/commit/b8b714f2e461eb2a820c9da4dd6650b5d4551dab))
- feat(kv-calc): model the GDN chunked-prefill scratch (batch-scaled, not ctx-scaled) ([c145b90](https://github.com/noonghunna/club-3090/commit/c145b908a706ed4afa5ec7a6c1e3e663547d096b))
- feat(card): render PCIe on non-offload snapshot cards (#841 remainder) ([827df27](https://github.com/noonghunna/club-3090/commit/827df277242bda098e991bde9adafcefa955f4d7))
- feat(capture): generalize the lib to serve both callers; retire the deferral note ([0ee1b36](https://github.com/noonghunna/club-3090/commit/0ee1b36d5bd2d33df6bf40bd8686997422840a12))
- feat(bench): CARD= toggle + live-run calibration fixes ([57def5a](https://github.com/noonghunna/club-3090/commit/57def5aa9fdad79848122329225d787107c206c2))
- feat(bench): add scripts/lib/card.sh — render a BENCH_CARD from a run ([e47aafd](https://github.com/noonghunna/club-3090/commit/e47aafdffb99a741e25fd9948cd6a769039f6057))
- feat(bench): wire the capture layer into bench.sh (11-item capture backlog) ([b9d9e6c](https://github.com/noonghunna/club-3090/commit/b9d9e6c2bcd3ac3d761de33e7f18d403aa8df17b))
- feat(bench): add scripts/lib/capture.sh — shared measurement-capture primitives ([aec124a](https://github.com/noonghunna/club-3090/commit/aec124a6258a485b8c6f308219ed8ffc2b4c1b51))
- feat(pull): actionable GGUF hint on the unsupported-format abort (#794) ([#794](https://github.com/noonghunna/club-3090/pull/794) by @noonghunna)
- feat(c3): persistent download logs + download preflight (2026-07-27 triage) (#793) ([#793](https://github.com/noonghunna/club-3090/pull/793) by @noonghunna)
- feat(thinkingcap-27b): add ThinkingCap-Qwen3.6-27B W4A8 dual compose + catalog ([9515a4c](https://github.com/noonghunna/club-3090/commit/9515a4c1dbfb7cc8ba47c8bde776f6d8304c7263))
- feat(quality): cloud/proxy endpoint support + qwen3.8-max cloud reference route (#746) ([#746](https://github.com/noonghunna/club-3090/pull/746) by @noonghunna)
- feat(nemotron-3-puzzle-75b): add 2-card vllm/nemotron-75b-dual-w4a16 (W4A16, 262K, N=4) (#721) ([#721](https://github.com/noonghunna/club-3090/pull/721) by @MIkamal88)
- Vendor Google's canonical Gemma 4 chat template (2026-07-09 fix) — repoint all 11 gemma vLLM composes (#737) ([#737](https://github.com/noonghunna/club-3090/pull/737) by @noonghunna)


### 🎯 New models + serving paths

- Add Qwen AgentWorld 35B production profile (#868) ([#868](https://github.com/noonghunna/club-3090/pull/868) by @Whamp)
- compose: fix orphaned pre-reframe fragment contradicting the stock-pin KV block (#765 round-2 review catch) ([25e54b7](https://github.com/noonghunna/club-3090/commit/25e54b746cf1b46976610c3a44682bb94a6cfb96))


### 🐛 Bug fixes

- fix(qwen3.8-27b): drop the retracted #1096 decode-cliff claim from 20 composes (#1232) ([#1232](https://github.com/noonghunna/club-3090/pull/1232) by @noonghunna)
- fix(concurrency-probe): a -1 MB VRAM delta must not FAIL the fit verdict (#1224) ([#1224](https://github.com/noonghunna/club-3090/pull/1224) by @noonghunna)
- fix(detect): classify engines from the REGISTRY, not container-name prefixes (#1223) ([#1223](https://github.com/noonghunna/club-3090/pull/1223) by @noonghunna)
- fix(concurrency-probe): SWEEP_DRY must not boot the slug (#1222) ([#1222](https://github.com/noonghunna/club-3090/pull/1222) by @noonghunna)
- fix(cockpit): render one GPU card per card, and default to multi4/multi8 (#1221) ([#1221](https://github.com/noonghunna/club-3090/pull/1221) by @noonghunna)
- fix(compaction-probe): continue the session, add correctness canaries ([5fef088](https://github.com/noonghunna/club-3090/commit/5fef088bfde13a4a1f1ba9894a79c01a391df7ff))
- fix(bench-agentic): measure decode correctly on reasoning models (#1218) ([#1218](https://github.com/noonghunna/club-3090/pull/1218) by @noonghunna)
- fix(catalog): derive what a real third-party recipe actually states (#1216) ([#1216](https://github.com/noonghunna/club-3090/pull/1216) by @noonghunna)
- fix(compose): ship the measured n=2 drafter depth on GLM dual (#1215) ([#1215](https://github.com/noonghunna/club-3090/pull/1215) by @noonghunna)
- fix(cockpit): re-read the catalog after a registry write (#1214) ([#1214](https://github.com/noonghunna/club-3090/pull/1214) by @noonghunna)
- fix(catalog): unbreak --weights <gguf>, surface the local-layer view, keep the (#1213) ([#1213](https://github.com/noonghunna/club-3090/pull/1213) by @noonghunna)
- fix(c3): read the FULL boot log, both streams, for the VRAM split ([a807bd7](https://github.com/noonghunna/club-3090/commit/a807bd787ffd6aec5939a152dd8b5d10c4bd43e9))
- fix(preflight): judge thinking levels by reasoning length, not "did it answer" (#1199) ([#1199](https://github.com/noonghunna/club-3090/pull/1199) by @noonghunna)
- fix(preflight): give the thinking probe enough budget to see a thinking-only model (#1197) ([#1197](https://github.com/noonghunna/club-3090/pull/1197) by @noonghunna)
- fix(verify): detect thinking-only models instead of assuming a dial means OFF (#1196) ([#1196](https://github.com/noonghunna/club-3090/pull/1196) by @noonghunna)
- fix(verify): stop reporting a crash when the model returns no content (#1194) ([#1194](https://github.com/noonghunna/club-3090/pull/1194) by @noonghunna)
- fix(tests): repair the generate-compose fixtures #1188 broke ([206ce02](https://github.com/noonghunna/club-3090/commit/206ce029a1898e50d86c46334e45810e5cb15537))
- fix(preflight): the gpu-fit failure gives Linux-only advice that is a dead end on WSL (#1134) ([51b531d](https://github.com/noonghunna/club-3090/commit/51b531df319f742d14477918bf2dd85fb4a83985))
- fix(patches): two dormant entries stop claiming load-bearing status (#1012) ([dd665b0](https://github.com/noonghunna/club-3090/commit/dd665b0b7403f193e8200af84330fe7311ee2eb4))
- fix(tests): test-bench-capture must start the bench right after the first stats sample (#1137) ([01ef968](https://github.com/noonghunna/club-3090/commit/01ef968e7af943f617f4c48c3845a4a8fdf7e3ff))
- fix(tests): args-array-scope gate must export PYTHONUTF8 (#779) ([bebf5e9](https://github.com/noonghunna/club-3090/commit/bebf5e91d9444b28a35759231f10084d2e9a6d81))
- fix(qwen3.8-27b): map reasoning_effort high -> xhigh, not medium ([a2ca899](https://github.com/noonghunna/club-3090/commit/a2ca899a11d048608a25402d73167427f5ca319a))
- fix(qwen3.8): map reasoning_effort `high` -> `medium` on all 20 vLLM slugs ([f8dda49](https://github.com/noonghunna/club-3090/commit/f8dda4989415110c11abd051179016cc14022e65))
- fix(litellm): regenerate config for the #1175 status change, and stop the test hard-coding a status ([a668c6a](https://github.com/noonghunna/club-3090/commit/a668c6a388e0e9bc939608c5f4a819a052949a1e))
- fix(hf-fetch): missing hf binary escalates to rung 3; CLI announces failure (#1132) ([69bc378](https://github.com/noonghunna/club-3090/commit/69bc378fc6ee3eecc4c6f7f301752ffdfcda4a2c))
- fix(setup): skip non-numeric WEIGHT_SIZE_GB in the disk gate instead of crashing (#1131) ([0a3f189](https://github.com/noonghunna/club-3090/commit/0a3f1891fa8401d517d652e3700be929ea1a45c1))
- fix(vram-breakdown): count drafter weights and GLM recurrent state (#1171) ([49afe82](https://github.com/noonghunna/club-3090/commit/49afe82663d36bb888b7d923b28540353028d67b))
- fix(cockpit): deferred tab focus must not reach past a modal ([f49dc87](https://github.com/noonghunna/club-3090/commit/f49dc87f6bd1f26a938b14be96dd98952e90ff87))
- fix(cockpit): deferred tab-activation focus must not steal the tab bar ([b46fb44](https://github.com/noonghunna/club-3090/commit/b46fb4421a32540b51865df60ea7877701fb52bf))
- fix(cockpit): Help title says 'club3090 cockpit', matching the app header ([855c534](https://github.com/noonghunna/club-3090/commit/855c53498bcc7c374332d646f6ff83a91b4209b9))
- fix(cockpit): drop the confirm body line duplicating the modal footer ([51e0d75](https://github.com/noonghunna/club-3090/commit/51e0d75459b8530ef2d18197f3972af5e7c01d78))
- fix(cockpit): hide dead KV/Apply controls on the unavailable Optimize card ([b9be0d5](https://github.com/noonghunna/club-3090/commit/b9be0d5bf253bc93d20a25335801bfd46140709b))
- fix(cockpit): state confirm-gating once in the Orchestration hint ([9bf3e36](https://github.com/noonghunna/club-3090/commit/9bf3e36dafbd3c4c95483d341c37bda7b114266a))
- fix(c3): read the resize EVENT's width in the footer width gate ([66859e2](https://github.com/noonghunna/club-3090/commit/66859e2991cf9e02c869cc9ec7ab77e86687f37d))
- fix(c3): fill the lane focus black holes + teach the six hidden Catalog keys ([de400ee](https://github.com/noonghunna/club-3090/commit/de400eeae15f3b52a4cd541c41fd814da36f3391))
- fix(c3): make 80x24 and 100x30 usable (review #16-#22) ([8c8522b](https://github.com/noonghunna/club-3090/commit/8c8522b0e2c48750583ec449ed37fc5c8a14df68))
- fix(c3): Explain falls back to the catalog row instead of showing dashes ([3e2a7f2](https://github.com/noonghunna/club-3090/commit/3e2a7f2941130eecb13d7adf2826f57cb911fa43))
- fix(c3): make Settings saveable at 80x24 ([d8ce320](https://github.com/noonghunna/club-3090/commit/d8ce3200a8864458f231fcbf563326d45f8a7fb9))
- fix(c3): land focus on Fit-check after Inspect, and keep the verdict on screen ([f43a31c](https://github.com/noonghunna/club-3090/commit/f43a31c5fb0fa8d0451199342ab20a80040b8625))
- fix(c3): advertise ⏎ in one consistent place instead of half the panes ([215910f](https://github.com/noonghunna/club-3090/commit/215910fc5c89fb7d5b17942bbfa21085ced71d28))
- fix(c3): repaint ⑤ Promote's footer when the stage gate opens ([af6b9fa](https://github.com/noonghunna/club-3090/commit/af6b9faf32ff75bf00b407050d34b9a3134b3199))
- fix(c3): escape key hints so Textual markup stops deleting them ([ef86b0f](https://github.com/noonghunna/club-3090/commit/ef86b0f67d3503722f6e3e4ba5be7b313c4fc483))
- fix(moecache): close the engine-knob gaps; leave the shell-knob drift alone ([1dbc629](https://github.com/noonghunna/club-3090/commit/1dbc62995a7b21fd9f9ee0907ebaacb98d780e93))
- fix(moecache): declare LLAMA_GRAPH_REUSE_DISABLE on all 16 composes, not 1 ([d6f0122](https://github.com/noonghunna/club-3090/commit/d6f01220d256a1b4f531db2c541f3024ceac00eb))
- fix(c3,bench): stop claiming things the code and the record don't support ([5b81b5f](https://github.com/noonghunna/club-3090/commit/5b81b5fd28815bef06fe5823b8aa6968c9ca391d))
- fix(c3): Bring & Validate UX pass — visible focus, honest copy, working stages ([2a2b1d3](https://github.com/noonghunna/club-3090/commit/2a2b1d369f4276b5b31f41b5740b061c73d5d0bd))
- fix(c3): ⑤ Promote never passed the compose, so every LOCAL write was refused (#1156) ([e03f768](https://github.com/noonghunna/club-3090/commit/e03f768c5349e16871874ca5f03bf5e3ba5bfe02))
- fix(bench): make the RAM-derivation refusal loud, and split its two failure causes (#1137) ([8cdb64b](https://github.com/noonghunna/club-3090/commit/8cdb64bd6466e5c3b12357ab7bc019cdf60e0a7c))
- fix(tests): allow --spec-file in the quality-test doc drift guard (regression from #1143) ([80aa25e](https://github.com/noonghunna/club-3090/commit/80aa25e9dcc10abf08a71a8837acda98a95b92b4))
- fix(promote): honour repo-root .env so the core gate stops being a silent no-op (#1142) ([56afa2a](https://github.com/noonghunna/club-3090/commit/56afa2aff302f5fea05157752af0326650a51100))
- fix(deepseek-vision): correct the vision rationale in the model profile too ([677115d](https://github.com/noonghunna/club-3090/commit/677115d59c30daf27dde5a9b912be19a5b4dfff6))
- fix(deepseek-vision): the model HAS vision — the GGUF conversion lost it ([c33a2f9](https://github.com/noonghunna/club-3090/commit/c33a2f9ab3d0a39aa58462ddb5c2d26e38c9f981))
- fix(deepseek-vision): replace the swap-confounded numbers with a controlled re-run ([8844f0f](https://github.com/noonghunna/club-3090/commit/8844f0f51e38c07c0aeeb3a19aebeb44402a966d))
- fix(capture): the moe-cache pool census double-counted on drafter runs ([56d8f4a](https://github.com/noonghunna/club-3090/commit/56d8f4ae6371b36e18ab75a2b13b5076d5cd2d97))
- fix(deepseek-vision): align both composes with the GLM/Qwen Flash siblings ([e955c64](https://github.com/noonghunna/club-3090/commit/e955c643b29048f1563a2ebfb2f2a1bb558496e6))
- fix(bench): give the depth leg a decode floor so terse models measure ([c77f345](https://github.com/noonghunna/club-3090/commit/c77f34539ff8033157b5db2f1e7917016d09fc31))
- fix(glm): ubatch 2048 on dual, reasoning-effort header, status drift ([7ede960](https://github.com/noonghunna/club-3090/commit/7ede960b13104c7e129ab7cdc9324fed6ab55cb2))
- fix(compose): declare VLLM_ENFORCE_EAGER and MMPROJ; empty the debt register ([5ce47c6](https://github.com/noonghunna/club-3090/commit/5ce47c68bfb009b7f04533d8d9e0c4a1c5d41494))
- fix(glm): forward THREADS to the container; guard the whole class ([8dc460f](https://github.com/noonghunna/club-3090/commit/8dc460ffdd7da0af3999c01c410a58e1992a9ada))
- fix(compose): make -np operator-settable via NPARALLEL (17 composes) ([90b9768](https://github.com/noonghunna/club-3090/commit/90b97689718d821c045aa6c5b0aa3c4fe7509aa6))
- fix(preflight): probe whether the top-level effort field defeats the kwarg ([c8e3ef2](https://github.com/noonghunna/club-3090/commit/c8e3ef254d2814eae142f18cd30b7246b900cfeb))
- fix(catalog): offload column shows static/dynamic; correct 4 drifted entries ([4ad9517](https://github.com/noonghunna/club-3090/commit/4ad95179672740af98f55caf2b2d9fb873ac58d6))
- fix(engines): declare q8_0 KV support on llamacpp-club3090-v1.5 ([49f1f26](https://github.com/noonghunna/club-3090/commit/49f1f264b0b655908526491aac26f202fff3c710))
- fix(tests): sampler-profiles gate mishandled non-vLLM llama.cpp engines ([150f758](https://github.com/noonghunna/club-3090/commit/150f7586ffa03c5259f55fe3467f39b8b053d26b))
- fix(c3): reap timed-out subprocesses so the loop closes cleanly ([def39b4](https://github.com/noonghunna/club-3090/commit/def39b4bb32d93fbe62f19c25a57a7b8dd76a3b7))
- fix(inkling): pin GGML_EXPERT_PREFETCH=0 explicitly on all three slugs ([d06fd75](https://github.com/noonghunna/club-3090/commit/d06fd75b00ab330891400c94428ae350037980e6))
- fix(cockpit): reap subprocesses on timeout so the loop can close cleanly ([5c0d6d3](https://github.com/noonghunna/club-3090/commit/5c0d6d3504d8fa641e45ca77eadf986adce58601))
- fix(preflight): probe reasoning-effort as a ladder, not one hardcoded level ([247b21e](https://github.com/noonghunna/club-3090/commit/247b21eaaa1d4818f0dcea01c64dc4cc60249506))
- fix(grammar-eval): replace a hardcoded maintainer-rig tokenizer default ([5a89766](https://github.com/noonghunna/club-3090/commit/5a89766a4c5532251f3820727bec15a8af1d0291))
- fix(moe-cache): make telemetry reachable on all five cache composes, opt-in by default ([199d296](https://github.com/noonghunna/club-3090/commit/199d296f14663c485dfe8f3a0eafd415b1921e5d))
- fix(moe-cache): make cache telemetry reachable, and stop reporting its absence as zero ([1d92942](https://github.com/noonghunna/club-3090/commit/1d92942f1b575b54e43cf4f5009508b6f7322c04))
- fix(switch): catch crash-loops and prove generation before ready (#1103) ([#1103](https://github.com/noonghunna/club-3090/pull/1103) by @noonghunna)
- fix(deepseek-v4-flash): reap zombies with init:true, resolve -t in the entrypoint ([9e1644d](https://github.com/noonghunna/club-3090/commit/9e1644d2ed27be7949fb501da08ea1be8c9e6188))
- fix(gpu-mode): status-probe labels match registry truth (:8013/:8030/:8032) ([bcabbb2](https://github.com/noonghunna/club-3090/commit/bcabbb2da7bc235c66f116074476d5ef2806bf5b))
- fix(verify-stress): #1017 — salted haystacks + cache-hit guard + --save-json ([4961286](https://github.com/noonghunna/club-3090/commit/496128606d3017c29d50ec88e4b832ab5acd37b5))
- fix(studio): setup-ai-studio connections match the openwebui→gateway collapse ([2f31984](https://github.com/noonghunna/club-3090/commit/2f31984ab61b48bc77eb82f2b0009a330a3b4772))
- fix(scripts): default engine URLs derive from the registry; openwebui routes via gateway ([4264065](https://github.com/noonghunna/club-3090/commit/4264065b5700d07a65c39751b699c713baa5d84d))
- fix(c3): catalog ←/→ now page horizontally; horizontal wheel handlers added ([154ea03](https://github.com/noonghunna/club-3090/commit/154ea03d4d8a74464377fb14334751e2743c0f9e))
- fix(c3): #1010 — int8 toggle no-op/backwards on ship-int8 slugs ([de0064b](https://github.com/noonghunna/club-3090/commit/de0064b20aa308e38e18331ef3436d50e4f3ba1a))
- fix(tests): #1009 — classifier/dedup tests tolerate schema-2 capture leftovers ([6d4ac93](https://github.com/noonghunna/club-3090/commit/6d4ac93d56c06c3500a156dec7649adfd2158a5b))
- fix(tests): export PYTHONUTF8 in test-setup-picker.sh (#779 guard) ([8e7a429](https://github.com/noonghunna/club-3090/commit/8e7a42981986d0878c570d34eb6165e24751f88e))
- fix(c3): mouse UX — click-on-highlighted-row no longer fires the serve confirm; copyable scaffold/compose modals; Help mouse section ([223ebfe](https://github.com/noonghunna/club-3090/commit/223ebfe3526b56f9a7965a54358e4f37978f81c7))
- fix(c3): [|] columns-picker key was silently dead — wrong Textual key name ([8d5b993](https://github.com/noonghunna/club-3090/commit/8d5b99370ed6f9acd66b747914b19dade3583bcd))
- fix(tests): update stale spec-sweep port 8020 -> 8115 (#1077 follow-up) ([df4338d](https://github.com/noonghunna/club-3090/commit/df4338d724f69292d072f92e8a6612c31cf3f9e0))
- fix(deepseek-moecache): fail loud when the DSpark drafter GGUF is missing (#1054) ([9a50ea6](https://github.com/noonghunna/club-3090/commit/9a50ea68f596a81a6ffc8e75338f3299b37db203))
- fix(verify-full): respect ENGINE_KIND, detect llama.cpp fingerprint, guard docker none (#1067) ([ba77fed](https://github.com/noonghunna/club-3090/commit/ba77fed42b5bc02c1f8a2654a08c2da668ca5111))
- fix(report): respect inherited CONTAINER + special-case CONTAINER=none (#1066) ([3785e19](https://github.com/noonghunna/club-3090/commit/3785e19a2afba409c73cf8bdf3f0a37ccfd996e1))
- fix(tests): add missing PYTHONUTF8 guard to test-concurrency-probe.sh (#779) ([df52709](https://github.com/noonghunna/club-3090/commit/df527091204a9e0743e83f187905d91685595c42))
- fix(litellm): register local qwen3.8-27b routes on :8091 (#1062) ([86aa73f](https://github.com/noonghunna/club-3090/commit/86aa73f5deba312967da0ebf98dba4441b00c186))
- fix: resolve 8020/8032 cross-model port collisions (#1077) ([#1077](https://github.com/noonghunna/club-3090/pull/1077) by @noonghunna)
- fix(qwen3.8): swap FAST-tier weights Avuja → Frozenlock (#1052 acceptance collapse) (#1070) ([#1070](https://github.com/noonghunna/club-3090/pull/1070) by @noonghunna)
- fix(qwen3.8): patch GDN+MTP async wild-write crash on dual-fast (#1052) (#1061) ([#1061](https://github.com/noonghunna/club-3090/pull/1061) by @noonghunna)
- fix: make qwen3.8-27b reachable from setup.sh, truncate preflight notes, correct a stale weights claim (#1043) ([#1043](https://github.com/noonghunna/club-3090/pull/1043) by @noonghunna)
- fix(switch): truncate status_note in terminal warnings (reported via #1036) (#1041) ([#1041](https://github.com/noonghunna/club-3090/pull/1041) by @noonghunna)
- fix: remove leaked absolute paths (username in a public repo) (#1038) ([#1038](https://github.com/noonghunna/club-3090/pull/1038) by @noonghunna)
- fix(qwen3.8-27b): default reasoning_effort low, was medium (#1029) ([#1029](https://github.com/noonghunna/club-3090/pull/1029) by @noonghunna)
- fix(verify-stress): split the summary into boundary vs recall verdicts (#1018) ([#1018](https://github.com/noonghunna/club-3090/pull/1018) by @noonghunna)
- fix(qwen3.8-27b): vision works — correct the headers, trim duplicated prose (#1015) ([#1015](https://github.com/noonghunna/club-3090/pull/1015) by @noonghunna)
- fix(qwen3.8-27b): mark the fast tier act8_capable so c3 offers the int8 knob (#1006) ([#1006](https://github.com/noonghunna/club-3090/pull/1006) by @noonghunna)
- fix(qwen3.8-27b): bf16 KV on the multi4/multi8 max slugs (#1001) ([#1001](https://github.com/noonghunna/club-3090/pull/1001) by @noonghunna)
- fix(c3): only require reconcile for GPU-holding services in service_start (#941) ([#941](https://github.com/noonghunna/club-3090/pull/941) by @paulp83)
- fix(verify-stress): make probe-6 reasoning timeout configurable (#934) ([#934](https://github.com/noonghunna/club-3090/pull/934) by @noonghunna)
- fix(deepseek-flash): derive multi4's residency constants for 4 cards, not 2 (#927) ([#927](https://github.com/noonghunna/club-3090/pull/927) by @noonghunna)
- fix(p2p): classify user-disabled custom-AR; document the wrong-data failure mode (#924) ([#924](https://github.com/noonghunna/club-3090/pull/924) by @noonghunna)
- fix(deepseek-flash): map host port to container 8080, restoring endpoint autodetect (#923) ([#923](https://github.com/noonghunna/club-3090/pull/923) by @noonghunna)
- fix(report): capture memory CHANNELS and MEASURED bandwidth, not slots and rated MT/s (#919) ([#919](https://github.com/noonghunna/club-3090/pull/919) by @noonghunna)
- fix(preflight): catch weights reachable only through a symlink out of MODEL_DIR (#918) ([#918](https://github.com/noonghunna/club-3090/pull/918) by @noonghunna)
- fix(report): capture what we ask users for — CPU topology, DIMM config, P2P status (#916) ([#916](https://github.com/noonghunna/club-3090/pull/916) by @noonghunna)
- fix(preflight): see list-form compose args, so the deps guard stops false-greening (#915) ([#915](https://github.com/noonghunna/club-3090/pull/915) by @noonghunna)
- fix(setup): size the disk gate from the actual fetch; stop crashing on exit (#914) ([#914](https://github.com/noonghunna/club-3090/pull/914) by @noonghunna)
- fix(deepseek-flash): gate readiness on the DSpark drafter (#912) ([#912](https://github.com/noonghunna/club-3090/pull/912) by @noonghunna)
- fix(deepseek-flash): scope the weight fetch to the quant we serve (#911) ([#911](https://github.com/noonghunna/club-3090/pull/911) by @noonghunna)
- fix(deepseek-flash): declare verify_glob on the GGUF weights entries (#910) ([#910](https://github.com/noonghunna/club-3090/pull/910) by @noonghunna)
- fix(p2p): scope the +10-22% gain to vLLM; record llama.cpp's measured zero (#889) ([#889](https://github.com/noonghunna/club-3090/pull/889) by @noonghunna)
- fix(p2p): llama.cpp DOES have a runtime P2P toggle -- GGML_CUDA_P2P (#888) ([#888](https://github.com/noonghunna/club-3090/pull/888) by @noonghunna)
- fix(p2p): stop telling llama.cpp users to set NCCL_P2P_DISABLE (#887) ([#887](https://github.com/noonghunna/club-3090/pull/887) by @noonghunna)
- fix(bench): gate the log-scraped PP tok/s on plausibility instead of printing it unconditionally (#817) ([bc4af65](https://github.com/noonghunna/club-3090/commit/bc4af653cd664bbe68536a25ab46b8080ee42694))
- fix(bench): never divide by an epsilon decode window; classify canvas-granularity models (#809) ([ce5aba0](https://github.com/noonghunna/club-3090/commit/ce5aba095c5859698330029c39a38986d7d44e25))
- fix(report): propagate inner check verdicts to the exit code (#813) ([eede9dc](https://github.com/noonghunna/club-3090/commit/eede9dcac44a0fd9965ae957378a744085894e82))
- fix(report): stop running stages into a dead engine (#830) ([c2e0379](https://github.com/noonghunna/club-3090/commit/c2e037925d74327e00efa66d8644bb77b418b38f))
- fix(soak): derive wall TPS for canvas-granularity turns instead of 0.0 (#809) ([795b903](https://github.com/noonghunna/club-3090/commit/795b9036fb0180defa86081fd08c1c206fa00383))
- fix(soak): anchor the warm VRAM baseline on the first CLEAN session (#829) ([0ef049e](https://github.com/noonghunna/club-3090/commit/0ef049ee4a892bcdb3c1c9714afd97b6107c2044))
- fix(qwen-27b-dual-nvfp4): derate the authored-blind 262K envelope (#838) ([f46eb54](https://github.com/noonghunna/club-3090/commit/f46eb549f31c75650e143a99dfea20adfe3e6b60))
- fix(composes): keep the Status<->Caveats contract when recording the #50021 risk ([cfd1878](https://github.com/noonghunna/club-3090/commit/cfd1878913d18e33cfc3417c7499ef07a89fdc18))
- fix(offload-matrix): reconcile the rebase over #835 + port branch-era guards ([23e1d76](https://github.com/noonghunna/club-3090/commit/23e1d76e8eefbb862e1f0eae8cd513b77d9edb6b))
- fix(probe): validate SWEEP/SLUG args before environment probing ([378eb4d](https://github.com/noonghunna/club-3090/commit/378eb4d4b6df3cb0aa5c36406618f94fb330c535))
- fix(spark-dashboard): enable multi-GPU support and fix Docker GID detection ([dde343e](https://github.com/noonghunna/club-3090/commit/dde343e4d353d0ccf4a907c7fce8b223e0a890bf))
- fix(bench): correct the cache-health pass condition; live run disproved the spec ([5598569](https://github.com/noonghunna/club-3090/commit/5598569d454b97f24e8e175e21a1786608c5c6a1))
- fix(tess): lower MTP default n=5 -> n=3, precautionary (#758) ([7c31b17](https://github.com/noonghunna/club-3090/commit/7c31b176b262a3ed3fdd0b9a57c8e40c79ab80c7))
- fix(thinkingcap): lower MTP default n=5 -> n=3 (engine crash, #758) ([70a1418](https://github.com/noonghunna/club-3090/commit/70a1418d36350f94443a084ebf191bd328bb383b))
- hotfix: default prefix caching OFF on both nvfp4 MTP slugs — unpatched vllm#43559 pair (#810) (#811) ([#811](https://github.com/noonghunna/club-3090/pull/811) by @noonghunna)
- fix(c3): GGUF-only repos redirect to the quant picker instead of dead-ending (#792) ([#792](https://github.com/noonghunna/club-3090/pull/792) by @noonghunna)
- fix(thinkingcap): #736 prefix-caching parity — pr48375 + prefix-ON default (#790) (#791) ([#791](https://github.com/noonghunna/club-3090/pull/791) by @noonghunna)
- fix(p2p): nccl_only verdict state — never claim custom-AR-ON that vLLM vetoes at world>2 (#786) (#789) ([#789](https://github.com/noonghunna/club-3090/pull/789) by @noonghunna)
- fix(preflight): gate qwen-35b-a3b-dual-nvfp4 on homogeneous arch (#783) (#784) ([#784](https://github.com/noonghunna/club-3090/pull/784) by @noonghunna)
- fix(beellama): correct a false claim in the qwen-dflash-dual caveats ([d0136dd](https://github.com/noonghunna/club-3090/commit/d0136ddef98b87cc0294c973210178d7fd01fa9c))
- fix(patch-attribution): decode `docker compose config` as utf-8 (#779) (#781) ([#781](https://github.com/noonghunna/club-3090/pull/781) by @noonghunna)
- fix(preflight): refuse mixed-architecture TP for arch-gated composes (#762) (#775) ([#775](https://github.com/noonghunna/club-3090/pull/775) by @noonghunna)
- fix(qwen3.6-27b): DFlash is native on mainline; fix nonexistent drafter default (#759) (#774) ([#774](https://github.com/noonghunna/club-3090/pull/774) by @noonghunna)
- fix(qwen3.6-27b): FlashInfer sampler OFF on the 2x3090 MTP composes (#772) ([#772](https://github.com/noonghunna/club-3090/pull/772) by @noonghunna)
- fix(thinkingcap-27b): correct the hermesagent attribution (variance, not tightening) ([0f8a9ba](https://github.com/noonghunna/club-3090/commit/0f8a9ba58fd59e1f3404de8cd628e013bb5a5d99))
- fix(thinkingcap-27b): re-run 8-pack on benchlocal-cli v0.9.8 (114/126) ([0d781cf](https://github.com/noonghunna/club-3090/commit/0d781cf0220350781cf900e04681ea87b5494fc2))
- fix(thinkingcap-27b): add the missing baselines.yml row (c3 catalog columns) ([7c1f72a](https://github.com/noonghunna/club-3090/commit/7c1f72a988e91d48a64e796177c817c3c1b5dfdd))
- fix(nemotron-3-puzzle-75b): bump dual-w4a16 image v0.24.0->v0.25.1 (image-drift) ([#748](https://github.com/noonghunna/club-3090/pull/748) by @noonghunna)


### 📊 Benchmarks + cross-rig data

- bench: bank five @paulp83 2x5090 rows (#851 #858 #859 #833 #766) ([caa6ad1](https://github.com/noonghunna/club-3090/commit/caa6ad18af4da3cfdc3b27d0162d8837b86ba124))
- bench(diffusiongemma): first Blackwell row — paulp83 2x5090 (#822) ([33caf31](https://github.com/noonghunna/club-3090/commit/33caf31a8f55e5e811995b7bc2b586f111ab3e9c))
- bench: record paulp83 power A/B on mixed-arch 5090+3090Ti row (#761 — cap non-binding, clean null) ([4f77f35](https://github.com/noonghunna/club-3090/commit/4f77f35247c52c8ced8adf62ac65bd6ea6cc73ba))
- bench: add @henrykrinkle01 cross-rig 8-pack, thinking ON vs OFF (#770) ([03e1396](https://github.com/noonghunna/club-3090/commit/03e13966b1e9c1531fc9fac8067895e72a008b3b))
- bench: add vllm-stable v0.25.1 pin-bump validation row (dual.yml) ([999881e](https://github.com/noonghunna/club-3090/commit/999881eb6c9b4ff2157562e3ac3c7cee6b3d4152))
- bench: add heterogeneous uneven-TP=3 section (@efschu 2×3080+5090, #707) ([d580a87](https://github.com/noonghunna/club-3090/commit/d580a875bd8741b8b48a33d56615e3eb17ea4c94))


### 📝 Documentation

- docs(upstream): correct #52816 status, record the v0.28.0 retention regression ([6b8fdc7](https://github.com/noonghunna/club-3090/commit/6b8fdc7d7574afd496a08a7cd6b8e9cc7f59e6a7))
- docs+test(catalog): document the local workflow; pin that a local entry is never a default (#1208) ([#1208](https://github.com/noonghunna/club-3090/pull/1208) by @noonghunna)
- docs: RESULT-1118 follow-up — full-log both-streams read (tail+stderr root cause) ([143023e](https://github.com/noonghunna/club-3090/commit/143023e833fe729aa96eb5fb36130a0c99237440))
- docs(benchmarks): dual-fast + MAMBA_BLOCK_SIZE=8192 sub-row (ref 2x3090, rebench-full 2026-09-04) (#1198) ([#1198](https://github.com/noonghunna/club-3090/pull/1198) by @metaoutfitter)
- docs(qwen3.8-27b): vision headers from MEASUREMENT — all three dual tiers see ([ad23182](https://github.com/noonghunna/club-3090/commit/ad231821fc72a3569c1c67be90a2535295a9f6f6))
- docs(qwen3.8-27b): correct the stale "Vision: ✅ WORKING" header on all 8 vLLM composes ([16c6ace](https://github.com/noonghunna/club-3090/commit/16c6aced75c0962645fbec1dcdc17a903c81e498))
- docs(qwen3.8-27b): MAMBA_BLOCK_SIZE has no per-turn tail-block cost — 2K..200K sweep at 1616/4096/8192 ([b5271c1](https://github.com/noonghunna/club-3090/commit/b5271c1c9467dd778ea89bf6a68fd588bc417e93))
- docs(qwen3.8-27b): record rebench-full gate results for the MAMBA_BLOCK_SIZE=8192 config ([5023004](https://github.com/noonghunna/club-3090/commit/502300487524a735ac1c119df07b728a2cc518ef))
- docs(cockpit): LanePromotePane docstring — the write is real, not mock-only ([f4ac7e4](https://github.com/noonghunna/club-3090/commit/f4ac7e40f9080e43dc0ea3324d7da1970b9e8c42))
- docs(moe-cache): the reserve is NOT the lever — more slots measured 12.5% slower ([cb4d03b](https://github.com/noonghunna/club-3090/commit/cb4d03b4506fabfbef1020dfa91fc44ffb64ddb0))
- docs(moe-cache): two v1.6 engine findings, both measured on the rig ([9562eab](https://github.com/noonghunna/club-3090/commit/9562eab5ddb7d67e40a73a56b9212735434897ef))
- docs(qwen3.8-27b): correct the multi4/multi8-max wild-write caveat (#1147) ([57dbe74](https://github.com/noonghunna/club-3090/commit/57dbe747cc8cd55e411b9aa088ee69997fed4b94))
- docs(qwen3.8-27b): correct the dual-max wild-write caveat — two faults, one patched ([2b72904](https://github.com/noonghunna/club-3090/commit/2b72904eedc533144edc4a89fd30614f35b74093))
- docs: registry.yaml is the source of truth, not compose_registry.py ([38ba322](https://github.com/noonghunna/club-3090/commit/38ba322c511ced886e57e48d9a418f05e437900b))
- docs: route BYOM to the local model layer, not the curated catalog (#1142) ([4e80019](https://github.com/noonghunna/club-3090/commit/4e8001953571ec693603a0729dbb328a8bb91741))
- docs(drafter): flag the DFlash2 figures as stale on v1.6 ([2aa4a34](https://github.com/noonghunna/club-3090/commit/2aa4a34c8595b0d0e211197103f5b004aa860313))
- docs(glm): close the CUDA0 drafter-placement question (maintainer decision) ([1ae9d0f](https://github.com/noonghunna/club-3090/commit/1ae9d0f003a607dac52d862a47a2131739007deb))
- docs: correct stale engine provenance after testing DeepSeek on v1.5 ([4c257be](https://github.com/noonghunna/club-3090/commit/4c257be3ffb27ec205485d0c2ba728cffd587896))
- docs(benchmarks): the qwen3.8-flash-next canonical row is stale on TWO axes ([30f2a04](https://github.com/noonghunna/club-3090/commit/30f2a0413cb073eba796d2d1daac9bd33573b393))
- docs(glm-5.3-flash): trim compose history, fix stale MMPROJ_DEVICE claim ([ebeaa76](https://github.com/noonghunna/club-3090/commit/ebeaa76e95b5c9e9bb1c0eabe49fd8b6b9739fbe))
- docs(glm): retract the withdrawn prefetch figure from the multi-card headers ([5e43c50](https://github.com/noonghunna/club-3090/commit/5e43c50d1186924e3a32cd4dcf640aa2354a5cd9))
- docs(upstream): record b10648 as the v1.4.0 rebase target ([3673bb6](https://github.com/noonghunna/club-3090/commit/3673bb6fa8f0f95c9f47b5f80a6c3b1325607df0))
- docs(moe-cache): correct the prefetch claim — it is inert on the pinned image ([c235947](https://github.com/noonghunna/club-3090/commit/c235947e8c865d179867a44da902c5e083122f71))
- docs(upstream): pin #1096↔ReplaySSM and #1052↔hoist as distinct re-test triggers ([dbd97fb](https://github.com/noonghunna/club-3090/commit/dbd97fb202e9f3a3c06b528dd9958c68b48f1900))
- docs(qwen3.8-27b): correct spec-dec collapse caveats across DFlash2+MTP composes (#1096) ([b7c6958](https://github.com/noonghunna/club-3090/commit/b7c6958d544e9e8b11e9a29dda86efada8536bac))
- docs(upstream): add #40756 row — FlashInfer decode-pin vendored (accepts #1051) ([191e3ad](https://github.com/noonghunna/club-3090/commit/191e3ad6cfac61182195f4ac0c45ad72c489fd5b))
- docs(c3): document the [f] log-follow keybinding ([7f226fa](https://github.com/noonghunna/club-3090/commit/7f226fab89c82360818595d96d762e4d1cb7b882))
- docs(specs): design c3 container log-follow ([f]) for the Containers drill ([99ab322](https://github.com/noonghunna/club-3090/commit/99ab322b3954d8b608722ce87614acfe5c6c8811))
- docs(upstream): NVIDIA engaged on nccl#2335 — internal case #6637419 logged ([863a157](https://github.com/noonghunna/club-3090/commit/863a157cf11e40f1cb47ad9080eaabe7e24b9187))
- docs(img): add DFlash2 throughput card for the announcement (#1076) ([b2a539b](https://github.com/noonghunna/club-3090/commit/b2a539b84bdca0b2493c7a79c0f03581e69b2afc))
- docs(img): add c3 catalog screenshot for the DFlash2 announcement (#1076) ([4c99937](https://github.com/noonghunna/club-3090/commit/4c99937ff169e3cf4dce8c4248575353a4caa306))
- docs(upstream): correct declined ASYNC_SCHED-knob phrasing in #50021 row (#1052/#1059) ([4e6c336](https://github.com/noonghunna/club-3090/commit/4e6c336330c5ded0bce45a218ec72b96596f529b))
- docs(pcie-p2p): fold @fkrutko's two-rig confirmation into the §7a wrong-data row (#922) ([e858103](https://github.com/noonghunna/club-3090/commit/e8581033cd07a77c023fa880808a7edaabeec311))
- docs(upstream): #50021 async-scheduling mitigation + first field crash (#1059) ([9f61283](https://github.com/noonghunna/club-3090/commit/9f612834a19297d4eaeec5f688833a8a6ec5ab3b))
- docs(upstream): close #52873 — acceptance-collapse is checkpoint-specific ([b85efd8](https://github.com/noonghunna/club-3090/commit/b85efd8d46e3d89a4a85a2c30ca4081a3714e6e8))
- docs: purge Genesis from user-facing docs, close the Qwen3.8 gaps, fix the broken FAQ ladder (#1034) ([#1034](https://github.com/noonghunna/club-3090/pull/1034) by @noonghunna)
- docs: restructure the landing + three audience pages (−59%, zero new pages) (#1033) ([#1033](https://github.com/noonghunna/club-3090/pull/1033) by @noonghunna)
- docs: fix commands that cannot run + the TP head counts (#1031) ([#1031](https://github.com/noonghunna/club-3090/pull/1031) by @noonghunna)
- docs(qwen3.8-27b): correct pin references left stale by the v0.27.1 bump (#1022) ([#1022](https://github.com/noonghunna/club-3090/pull/1022) by @noonghunna)
- docs(club3090-env): add Claude Code settings.json configuration instructions (#947) ([#947](https://github.com/noonghunna/club-3090/pull/947) by @paulp83)
- docs(p2p): name verify-full as the correctness tier §7a already implied (#922) ([970a9f1](https://github.com/noonghunna/club-3090/commit/970a9f1b7cca84b36668622ddac394ffaf19deff))
- docs(AGENTS): warn both directions on reasoning-mode/leg matching ([24d4552](https://github.com/noonghunna/club-3090/commit/24d4552fef71a1844af0440c6ee7f36fb651fcef))
- docs: restructure SINGLE_CARD + IK_LLAMA after the single-card retirements (#967) (#970) ([#970](https://github.com/noonghunna/club-3090/pull/970) by @noonghunna)
- docs: quality tables carry pass@1 AND pass@3, per pack ([4673465](https://github.com/noonghunna/club-3090/commit/4673465f05fa88f7a2ac20a2320f497f1baca8b1))
- Document the llamacpp-club3090 engine for public release ([962301b](https://github.com/noonghunna/club-3090/commit/962301b92cd8589ed5e2624c5eeb5a70a1d84d80))
- docs(deepseek-q8): record why -ub stays 4096 on the stock slug ([7d5c94f](https://github.com/noonghunna/club-3090/commit/7d5c94fd6c6403667ba668daaa4efd322b0da480))
- docs(p2p): clique-granted aperture is a MIRROR on VFIO — correct the 'copies work' tier ([d0476a3](https://github.com/noonghunna/club-3090/commit/d0476a3ef43f63cd1f78d21bcc82b84b84b5ad1b))
- docs(upstream): NVIDIA/nccl#2335 filed — VFIO P2P visibility-contract question ([f616b44](https://github.com/noonghunna/club-3090/commit/f616b44ba27605027e531faf4d839d1d019fcdb3))
- docs(faq): fix contradictory wording in NVFP4 requirements line ([84d4738](https://github.com/noonghunna/club-3090/commit/84d4738aab182b9262292a6b1f9bfa6ddb1f95e5))
- docs(faq): refresh 5090 section with current Blackwell state (#942) ([#942](https://github.com/noonghunna/club-3090/pull/942) by @paulp83)
- docs(deepseek): first canonical bench published for both dual slugs ([d14feca](https://github.com/noonghunna/club-3090/commit/d14feca45984464f808e223b2245f8b0d646a0e0))
- docs(upstream): moe-cache v2 non-gated validation done on mainline fork; ggml-org agent-contribution policy row ([1ee3e49](https://github.com/noonghunna/club-3090/commit/1ee3e49ff0e27051b9686ab4344d5d2ce35be98e))
- docs(upstream): track leloch's moe-cache RFC — v2 rebased, validation landed, prefill is the open cost ([789c41d](https://github.com/noonghunna/club-3090/commit/789c41d88cb37f779675c1f4067971ade00d87fe))
- docs(p2p): decode gain is the KERNEL and we auto-enable it; add the engine split (#928) ([#928](https://github.com/noonghunna/club-3090/pull/928) by @noonghunna)
- docs(p2p): stop overselling the patched-P2P gain; lead with prefill and the risk (#925) ([#925](https://github.com/noonghunna/club-3090/pull/925) by @noonghunna)
- docs(upstream): track the ik-llama pin bump for the hybrid-GDN np>1 fix ([f1bfa1f](https://github.com/noonghunna/club-3090/commit/f1bfa1f615ab909180c2ceee12776c1771996311))
- docs(ik-llama): NP=1 is REQUIRED on the hybrid-GDN slug, not merely defaulted (#920) ([#920](https://github.com/noonghunna/club-3090/pull/920) by @noonghunna)
- docs(dual-card): drop stray blank line from the cherry-picked sampling note ([3314b1b](https://github.com/noonghunna/club-3090/commit/3314b1bfa0234e0c6730073c3219e973826b7813))
- docs(dual-card): temperature is best controlled per-task by the agent/harness, not the server default (#662) ([aa3589c](https://github.com/noonghunna/club-3090/commit/aa3589c0af635c70a4421c82b79bce1684a07697))
- docs(dual-card): document Qwen3.6-27B sampling defaults (coding temp 0.6) + TEMP=1.0 reasoning override, min-p 0 caveat (#662) ([00fcd4d](https://github.com/noonghunna/club-3090/commit/00fcd4db85039d28a49c7781d61ef9db448d2b27))
- docs(agents): two c3 test traps that both produce false green/red ([777c34f](https://github.com/noonghunna/club-3090/commit/777c34f5ff5ad9f5b14fde2ae832f8c8ffc4768e))
- docs(adding-models): cover the acquisition path, not just serving ([05a9c41](https://github.com/noonghunna/club-3090/commit/05a9c410d755f27c3b4fe7e51fb8c964ae1fa4d8))
- docs: #24489 was never our bug -- one root cause, not two (#897) ([#897](https://github.com/noonghunna/club-3090/pull/897) by @noonghunna)
- docs(p2p): physical layer -- CPU vs chipset lanes, real PLX switches, risers (#895) ([#895](https://github.com/noonghunna/club-3090/pull/895) by @noonghunna)
- docs(p2p): per-engine enablement, bare-metal vs VM paths, and their pitfalls (#894) ([#894](https://github.com/noonghunna/club-3090/pull/894) by @noonghunna)
- docs(p2p): layer-stack + TP/PP/EP diagrams, and the clique's real verdict (#893) ([#893](https://github.com/noonghunna/club-3090/pull/893) by @noonghunna)
- docs(p2p): NCCL correction + symptom-first gotcha reference for the whole arc (#892) ([#892](https://github.com/noonghunna/club-3090/pull/892) by @noonghunna)
- docs(p2p): a passing transfer test is NOT sufficient -- measured (#891) ([#891](https://github.com/noonghunna/club-3090/pull/891) by @noonghunna)
- docs(p2p): the WORKING Proxmox recipe -- x-nv-gpudirect-clique, verified (#890) ([#890](https://github.com/noonghunna/club-3090/pull/890) by @noonghunna)
- docs(p2p): the exact chipset gate behind CNS, and two no-compile escapes (#886) ([#886](https://github.com/noonghunna/club-3090/pull/886) by @noonghunna)
- docs(p2p): NVreg override measured and REFUTED on a virtualised rig (#885) ([#885](https://github.com/noonghunna/club-3090/pull/885) by @noonghunna)
- docs(p2p): add virtualised-rig path; correct a false VBIOS-cap claim (#884) ([#884](https://github.com/noonghunna/club-3090/pull/884) by @noonghunna)
- docs: bank the #873 P2P A/B, caveat its absolutes, credit @vladie (#883) ([#883](https://github.com/noonghunna/club-3090/pull/883) by @noonghunna)
- docs(p2p): add the Blackwell P2P A/B row, retire the "does not exist" claim (#882) ([#882](https://github.com/noonghunna/club-3090/pull/882) by @noonghunna)
- docs(p2p): scope the Blackwell registry override, add per-card P2P paths ([00e994a](https://github.com/noonghunna/club-3090/commit/00e994a37a6763fe44e4f4c6caad6c9bde05b4d3))
- docs: the serving tests auto-detect MODEL — correct the stale gotcha ([86aa893](https://github.com/noonghunna/club-3090/commit/86aa8931dec4d5d915e1b75a1ad07f0e1c0a9eb2))
- docs(nvfp4): prefix-caching-OFF is policy, not pending wiring (#810) ([74e63db](https://github.com/noonghunna/club-3090/commit/74e63db8dca5c8163f5847c5a5bc5c67d6dd833a))
- docs: Results Card v2 — henrykrinkle01's quality table + enriched Serving (#806) ([ecb093b](https://github.com/noonghunna/club-3090/commit/ecb093babb2500c2bcf3b241ee41fc6eb5be6f7b))
- docs(upstream): vllm#50021 row — sean's patched-build sustained confirmation ([34c1c59](https://github.com/noonghunna/club-3090/commit/34c1c5951924be9c7ec849f5cf59a8d7abe45809))
- docs(composes): caveat the vllm#50021 MTP x hybrid-GDN exposure on all 9 MTP-on slugs ([5d19929](https://github.com/noonghunna/club-3090/commit/5d19929324f3a6d301de4ddc99eda349833a1b04))
- docs(upstream): track vllm#50021 (MTP x hybrid-GDN wild write) + vllm#44209 envelope ([7f9f6d1](https://github.com/noonghunna/club-3090/commit/7f9f6d1ae117b38503eec54973cec2504d0032fd))
- docs(offload-matrix): equal n-max does not make drafters comparable ([759101d](https://github.com/noonghunna/club-3090/commit/759101dec3014a06fa5287bd9a5351803ff3079b))
- docs(p2p): explain WHY layer 3's gate is NVLink-only; record the bypass decision ([ef2467c](https://github.com/noonghunna/club-3090/commit/ef2467c1563161cc3a2887bfc4530f0155b7891a))
- docs(bench): grow both card templates for offload/PCIe/RAM telemetry ([89cfa56](https://github.com/noonghunna/club-3090/commit/89cfa5659ee74f67b67d520bfb81718f2b3271b0))
- docs(bench): record which card fields auto-fill + the new capture knobs ([0e19967](https://github.com/noonghunna/club-3090/commit/0e1996746b62ad4cb79cbb8238ad1ae4745ed5bf))
- docs: add BENCH_CARD.md — per-run bench.sh card templates (Snapshot + A/B) ([fc96f4c](https://github.com/noonghunna/club-3090/commit/fc96f4c932adabe793ad3a320ce4f26a0ce1385a))
- docs(p2p): patched-module auto-enable can silently hang vLLM at pynccl init ([fd28f7b](https://github.com/noonghunna/club-3090/commit/fd28f7b288ac0754119185c3550a3c3ab1296802))
- docs(offload-matrix): correct the between-boot variance figure ([921f58c](https://github.com/noonghunna/club-3090/commit/921f58caa11fbce8791f112208d6e33228709db5))
- docs(multi-card): the matched-recipe TP pair lands in the scoped section (#773) ([4bd960e](https://github.com/noonghunna/club-3090/commit/4bd960e2bb3be3b77c58726d3bfe2bad776eaee6))
- docs: 5090 NVFP4-KV thread round 2 — V-scale root cause + the owed 35B 8-pack (disc #765) ([9c125ec](https://github.com/noonghunna/club-3090/commit/9c125ec193c0e00216144191c68b485921ca882f))
- docs(p2p): three-layer overview up top + retire the stale ~+15% NVLink figure ([a872025](https://github.com/noonghunna/club-3090/commit/a872025c87eaadcc57db270735c11ddb8adb8b1b))
- docs(dtype): re-land the #773 backend-tiers row — its A/B gate has fired ([8ffa898](https://github.com/noonghunna/club-3090/commit/8ffa898667f8275c5adf3b53442f1f863f7aa957))
- docs(dtype): #594 backend-selection — cross-rig confirmation + TQ depth tiers (#773) ([f7ccce3](https://github.com/noonghunna/club-3090/commit/f7ccce3d0f7985e91d38d3a7717d23bcc463f7bb))
- docs(engines): vllm-stable notes read two pins out of date ([a61d7a6](https://github.com/noonghunna/club-3090/commit/a61d7a67fa35758abf93347506b306edf446a3f6))
- docs(bench): the P2P-engagement gap is historical, not a tooling gap ([0e2a364](https://github.com/noonghunna/club-3090/commit/0e2a36496aad344ce0ca9892d9cd4367c9248adf))
- docs: correct four claims the community disproved (disc #765, #773) ([8a19292](https://github.com/noonghunna/club-3090/commit/8a19292e7f72558b1bc3753b6c8284b2c05123b2))
- docs(agents): lead the encoding rule with the UTF-8-mode guarantee ([f9897a8](https://github.com/noonghunna/club-3090/commit/f9897a8a2596f5f7edb276ea15ca278feeab0ad1))
- Document vllm-gemma-stable x UUID-pinning incompatibility (#750) ([a929d96](https://github.com/noonghunna/club-3090/commit/a929d9631e8067699e77ae0074a170bb5992b4a3))
- docs: cloud/proxy endpoint testing + cloud references table (qwen3.8-max-preview) (#754) ([#754](https://github.com/noonghunna/club-3090/pull/754) by @noonghunna)
- docs(thinkingcap-27b): record the v0.9.7 harness provenance on the baseline row ([c3dab09](https://github.com/noonghunna/club-3090/commit/c3dab096ef6c19978ea2c26b4254b527ccbbe700))
- docs(nemotron-3-puzzle-75b): record maintainer validation for dual-w4a16 ([f2f8da1](https://github.com/noonghunna/club-3090/commit/f2f8da1d13c51493f9b3988333c6ed4c07181066))
- docs: canonical 262K fast-vs-max numbers — tiers are decode-tied, retire cross-session spread (#662) ([fbb858c](https://github.com/noonghunna/club-3090/commit/fbb858cec1fb042b698e436fd2454d50e42faba2))
- docs(quality-test): cli-40 variance is mode-dependent — think-off near-deterministic, think-on churny (#662) ([0a19a20](https://github.com/noonghunna/club-3090/commit/0a19a2030b455c3548daf14ca726f2e6c46ef902))
- docs(dual-card): revise fast/max decode numbers with same-session ABBA A/B (#662) ([9cbc2f1](https://github.com/noonghunna/club-3090/commit/9cbc2f1eb3b8b002e41c88c595cb6dc0f8d4b87e))
- docs(quality-test): note loopback-bound engines refuse sandbox connections (hermes 0/20 signature) (#741) ([0bf81b6](https://github.com/noonghunna/club-3090/commit/0bf81b6da726cfd4e9e23141268ffb5a2d6e28af))
- docs: DUAL_CARD.md — mark archived Carnice/dual-turbo rows, gate beellama dflash-dual on v0.4.0 bump (#740) ([35b2c0b](https://github.com/noonghunna/club-3090/commit/35b2c0b426ff833536b72974fb9639ff57abe354))
- docs(pcie-p2p): VBIOS gates ReBAR/BAR1 on Ampere consumer cards (#734) ([31268fc](https://github.com/noonghunna/club-3090/commit/31268fcdff92b48eb0ea72e4121c0fc4c6fbb179))
- docs(upstream): record the write-side proposal posted on vllm#43559 ([ae0c188](https://github.com/noonghunna/club-3090/commit/ae0c1882ab95193c70236a2c13843869bce09d5e))
- docs(tess): same-rig prefill A/B — fill PP cells + baselines prefill_tps ([1021474](https://github.com/noonghunna/club-3090/commit/1021474a18060eaf16242f9d5499e2c96040936f))
- docs(upstream): dedicated tracking rows for the filed W4A8 bugs (vllm#48904, #48905) ([3a4e63a](https://github.com/noonghunna/club-3090/commit/3a4e63a08c81a4a7697070151e439f3bcab7e027))
- docs: record upstream W4A8 bug filings (vllm#48904 INC input_dtype, vllm#48905 unsigned scale read) ([c2ce99c](https://github.com/noonghunna/club-3090/commit/c2ce99c9bb524815c4f634ac68ebd3ae00e2e182))
- docs(nemotron): add util→KV-pool headroom note to the compose (#717) ([#717](https://github.com/noonghunna/club-3090/pull/717) by @noonghunna)
- docs(upstream): beellama DFlash-on-Ada FILED — Anbeeld#91 (broken on v0.3.1 stable too; not a preview regression) ([c120fca](https://github.com/noonghunna/club-3090/commit/c120fca3a74ea296e8364fcf45bb8047eac2355e))


### 🔧 Pin bumps + upstream

- Bump vllm-stable pin v0.24.0 → v0.25.1 (arm waived; single-card live-validated) (#682) ([#682](https://github.com/noonghunna/club-3090/pull/682) by @noonghunna)


### 🧹 Maintenance

- refactor(profiles): lift derive_compose_facts out of the cockpit into shared profiles (#1203) ([#1203](https://github.com/noonghunna/club-3090/pull/1203) by @noonghunna)
- chore(patches): delete the pr35936 required-fallback patch — verified unnecessary (#1189) ([3ba8816](https://github.com/noonghunna/club-3090/commit/3ba88160314b5ae40384bf9303adb6c33ed4de85))
- chore(registry): moe-cache slugs incubating -> experimental, engine label v1.5 -> v1.6 ([c207b93](https://github.com/noonghunna/club-3090/commit/c207b93af19f4949a1e543fe916803edfb86e624))
- test(c3): tidy the new UX-review test file ([3a2b714](https://github.com/noonghunna/club-3090/commit/3a2b7143a6e55ec48b66fda661fcc30344a3a732))
- chore(scripts): make the 30 shebang scripts that are executed +x, and guard it ([265e3a0](https://github.com/noonghunna/club-3090/commit/265e3a0207a10a01f0aa5720d2adf1ee674f1906))
- test: guard against a caveat promising an upstream fix we already patch (#1147) ([77ca4fe](https://github.com/noonghunna/club-3090/commit/77ca4fe77bdf94e7655510e087badfb0a73a4ba2))
- test(profiles): engine count 16 -> 17 for the v1.6 profile ([ff2ea24](https://github.com/noonghunna/club-3090/commit/ff2ea24971cbcb5c190fe25ec98ec490dc8a2901))
- test(preflight): map the GLM IQ3_XXS slugs to their composes ([4aa2ed8](https://github.com/noonghunna/club-3090/commit/4aa2ed82f2ffa67dec29b032a818dabf2279aed7))
- test(catalog): drift-guard the registry `offload` facet ([8fb5194](https://github.com/noonghunna/club-3090/commit/8fb5194dff8754967e9eb5bcbd68efac1b198a4a))
- test(list-topology-filter): neutralize per-model default pins ([125c54d](https://github.com/noonghunna/club-3090/commit/125c54d8a20d58cda044fc3ae3e1aa2f690add67))
- chore(genesis): #1040 — remove dead Genesis code from the tooling ([541a945](https://github.com/noonghunna/club-3090/commit/541a9458e7ff8161534fdf9860e9e83f0e8160b7))
- test(route-g): exclude boot-residue cache dirs from the throwaway copy ([c7a93ac](https://github.com/noonghunna/club-3090/commit/c7a93ac83ac515ead93fef0052cbefde5e4e3bda))
- test(route-g): end-to-end all-legs walk — bring GGUF → fit → scaffold → promote local ([6cd6732](https://github.com/noonghunna/club-3090/commit/6cd6732581b2442274c033b81bd6b3e105c13e5b))
- test(spec-toggle): stub draft-flag paths so the #1054 fail-loud check stays inspectable ([68a8944](https://github.com/noonghunna/club-3090/commit/68a8944113cfa57ae72727726a9cdc05c27cd79e))
- test: add test-docs-slugs-resolve — assert documented commands can actually run (#1035) ([#1035](https://github.com/noonghunna/club-3090/pull/1035) by @noonghunna)
- test(compose): forbid maintainer-rig paths as env defaults ([2c0a93a](https://github.com/noonghunna/club-3090/commit/2c0a93a13cc8bc45407873614465aba9fa2d6cab))
- test: add the PYTHONUTF8 export the locale gate requires to 4 capture-era suites ([5e898db](https://github.com/noonghunna/club-3090/commit/5e898db4a25d17afa5fa1afc964b74bcff8c0500))
- test: guard the adoption — device-count detection, lib consumption, both remainders ([b0517ff](https://github.com/noonghunna/club-3090/commit/b0517ff603d4b7a98088bdc4a99272da8a2194e1))
- refactor(offload-matrix): adopt scripts/lib/capture.sh, delete the private copies ([7e234df](https://github.com/noonghunna/club-3090/commit/7e234df7b13ad0b89faa453f1db058b847b16e25))
- test(bench): card suite (19 checks) + capture guards for the corrected spec ([fb66cac](https://github.com/noonghunna/club-3090/commit/fb66cacd84d78b9dc4f777e5cdd2294097dd6e94))
- test(bench): mocked guards for the capture layer, extending the #835 pattern ([50bb67b](https://github.com/noonghunna/club-3090/commit/50bb67b28807df79e9d39418fd9f4f71ab0660e8))
- test(offload-matrix): 3-tier suite + fix CACHE_DISABLED per-device hole (#824) ([95d7a61](https://github.com/noonghunna/club-3090/commit/95d7a61295d41be3ff10ed8d7fb4047e359c3d65))


### 🧹 Other

- Merge #1193: delete the pr35936 required-fallback patch — verified unnecessary (#1189) ([#1193](https://github.com/noonghunna/club-3090/pull/1193) by @noonghunna)
- Merge #1192: repair the generate-compose fixtures #1188 broke ([#1192](https://github.com/noonghunna/club-3090/pull/1192) by @noonghunna)
- Merge #1190: gpu-fit failure gives Linux-only advice that is a dead end on WSL (#1134) ([#1190](https://github.com/noonghunna/club-3090/pull/1190) by @noonghunna)
- Merge #1188: two dormant patch entries stop claiming load-bearing status (#1012) ([#1188](https://github.com/noonghunna/club-3090/pull/1188) by @noonghunna)
- Merge #1187: test-bench-capture must start the bench right after the first stats sample (#1137) ([#1187](https://github.com/noonghunna/club-3090/pull/1187) by @noonghunna)
- Merge #1186: qwen3.8-27b vision headers from measurement — all three dual tiers see (#1181) ([#1186](https://github.com/noonghunna/club-3090/pull/1186) by @noonghunna)
- Merge #1185: correct the stale "Vision: ✅ WORKING" header on all 8 qwen3.8-27b vLLM composes (#1181) ([#1185](https://github.com/noonghunna/club-3090/pull/1185) by @noonghunna)
- Merge #1184: args-array-scope gate must export PYTHONUTF8 (#779) ([#1184](https://github.com/noonghunna/club-3090/pull/1184) by @noonghunna)
- Merge #1183: qwen3.8-27b reasoning_effort high -> xhigh, not medium ([#1183](https://github.com/noonghunna/club-3090/pull/1183) by @noonghunna)
- Merge #1094: accept reasoning_effort "high" on the Qwen3.8 vLLM slugs ([#1094](https://github.com/noonghunna/club-3090/pull/1094) by @noonghunna)
- Merge #1182: port the MAMBA_BLOCK_SIZE knob to the other seven qwen3.8-27b composes (+ args-array scope gate) ([#1182](https://github.com/noonghunna/club-3090/pull/1182) by @noonghunna)
- Merge #1170: qwen3.8-27b dual-fast MAMBA_BLOCK_SIZE knob — recovers ~20% effective KV pool on hybrid-GDN ([#1170](https://github.com/noonghunna/club-3090/pull/1170) by @noonghunna)
- Merge #1180: c3 estate-bar VRAM breakdown with per-GPU drill-down (#1118) ([#1180](https://github.com/noonghunna/club-3090/pull/1180) by @noonghunna)
- Merge #1179: regenerate litellm config for the #1175 status change; stop the test hard-coding a status ([#1179](https://github.com/noonghunna/club-3090/pull/1179) by @noonghunna)
- Merge #1177: glm-5.3-flash — wire KV_TYPE on the dual moecache compose (default f16) ([#1177](https://github.com/noonghunna/club-3090/pull/1177) by @noonghunna)
- Merge #1176: glm-5.3-flash dual moecache drafter depth SPEC_N 3 -> 2 (+8-10% decode) ([#1176](https://github.com/noonghunna/club-3090/pull/1176) by @noonghunna)
- perf(glm-5.3-flash): dual moecache drafter depth SPEC_N 3 -> 2 (+8-10% decode) ([ff3f12f](https://github.com/noonghunna/club-3090/commit/ff3f12f64c5c1bad8affdf63fffa707da01776df))
- Merge #1175: moe-cache slugs incubating -> experimental, engine label v1.5 -> v1.6 ([#1175](https://github.com/noonghunna/club-3090/pull/1175) by @noonghunna)
- Merge #1174: hf_fetch — missing hf binary escalates to rung 3, CLI announces failure (#1132) ([#1174](https://github.com/noonghunna/club-3090/pull/1174) by @noonghunna)
- Merge #1173: setup.sh — skip non-numeric WEIGHT_SIZE_GB in the disk gate (#1131) ([#1173](https://github.com/noonghunna/club-3090/pull/1173) by @noonghunna)
- Merge #1172: vram-breakdown — count drafter weights and GLM recurrent state (#1171) ([#1172](https://github.com/noonghunna/club-3090/pull/1172) by @noonghunna)
- Merge #1169: c3 — deferred tab-activation focus must not steal the tab bar or reach past a modal ([#1169](https://github.com/noonghunna/club-3090/pull/1169) by @noonghunna)
- Merge #1168: c3 UX cleanup — five small fixes ([#1168](https://github.com/noonghunna/club-3090/pull/1168) by @noonghunna)
- Merge #1167: c3 UX review — key-hint markup, footer honesty, focus traps, narrow terminals ([#1167](https://github.com/noonghunna/club-3090/pull/1167) by @noonghunna)
- Merge #1166: the reserve is NOT the lever — more slots measured 12.5% slower ([#1166](https://github.com/noonghunna/club-3090/pull/1166) by @noonghunna)
- Merge #1165: declare the engine-read knobs on all 16 moe-cache composes ([#1165](https://github.com/noonghunna/club-3090/pull/1165) by @noonghunna)
- Merge #1164: two v1.6 moe-cache engine findings, both measured on the rig ([#1164](https://github.com/noonghunna/club-3090/pull/1164) by @noonghunna)
- Merge #1163: stop claiming things the code and the record don't support ([#1163](https://github.com/noonghunna/club-3090/pull/1163) by @noonghunna)
- Merge #1162: demote.py — remove a local model, with an end-to-end lifecycle test ([#1162](https://github.com/noonghunna/club-3090/pull/1162) by @noonghunna)
- Merge #1161: view the compose behind a slug — [c] opens it, read-only ([#1161](https://github.com/noonghunna/club-3090/pull/1161) by @noonghunna)
- Merge #1160: Doctor's checks are a keyboard list — ↑/↓ pick, ⏎ runs ([#1160](https://github.com/noonghunna/club-3090/pull/1160) by @noonghunna)
- Merge #1159: Bring & Validate UX pass — visible focus, honest copy, working stages ([#1159](https://github.com/noonghunna/club-3090/pull/1159) by @noonghunna)
- Merge #1158: Route-K — ① accepts a compose you already wrote ([#1158](https://github.com/noonghunna/club-3090/pull/1158) by @noonghunna)
- Merge #1157: ⑤ Promote never passed the compose, so every LOCAL write was refused ([#1157](https://github.com/noonghunna/club-3090/pull/1157) by @noonghunna)
- Merge #1155: state the written layer, pose the default, and un-break the test fixture ([#1155](https://github.com/noonghunna/club-3090/pull/1155) by @noonghunna)
- Merge #1154: make the RAM-derivation refusal loud, and split its two failure causes ([#1154](https://github.com/noonghunna/club-3090/pull/1154) by @noonghunna)
- Merge #1152: keep local models out of the curated port band; document what destroys the layer ([#1152](https://github.com/noonghunna/club-3090/pull/1152) by @noonghunna)
- Merge #1151: make the 30 shebang scripts that are executed +x, and guard it ([#1151](https://github.com/noonghunna/club-3090/pull/1151) by @noonghunna)
- Merge #1149: guard against a caveat promising an upstream fix we already patch ([#1149](https://github.com/noonghunna/club-3090/pull/1149) by @noonghunna)
- Merge #1148: correct the multi4/multi8-max wild-write caveat — same two-fault split as the dual ([#1148](https://github.com/noonghunna/club-3090/pull/1148) by @noonghunna)
- Merge #1146: correct the dual-max wild-write caveat — two faults, one patched, one still live ([#1146](https://github.com/noonghunna/club-3090/pull/1146) by @noonghunna)
- Merge #1139: wire ASYNC_SCHED=off on dual-max — vllm#50021 mitigation (1), drafter kept ([#1139](https://github.com/noonghunna/club-3090/pull/1139) by @noonghunna)
- Merge #1145: honour repo-root .env so the core-promote gate stops being a silent no-op ([#1145](https://github.com/noonghunna/club-3090/pull/1145) by @noonghunna)
- Merge #1143: route BYOM to the local model layer, not the curated catalog ([#1143](https://github.com/noonghunna/club-3090/pull/1143) by @noonghunna)
- Merge #1138: bare passthroughs for VLLM_CACHE_ROOT and VLLM_LOG_STATS_INTERVAL ([#1138](https://github.com/noonghunna/club-3090/pull/1138) by @noonghunna)
- Merge #1135: ship thinking by default across all 22 qwen3.8-27b composes ([#1135](https://github.com/noonghunna/club-3090/pull/1135) by @noonghunna)
- Merge #1136: DeepSeek-V4-Flash-Vision-Exp HAS vision — correct catalog + profile rationale ([#1136](https://github.com/noonghunna/club-3090/pull/1136) by @noonghunna)
- Merge #1121: compose alignment, census double-count fix, corrected DeepSeek-Vision numbers ([#1121](https://github.com/noonghunna/club-3090/pull/1121) by @noonghunna)
- Merge #1119: DeepSeek-V4-Flash-Vision-Exp, portable -t defaults, VRAM component split ([#1119](https://github.com/noonghunna/club-3090/pull/1119) by @noonghunna)
- Merge #1116: GLM-5.3-Flash + Qwen3.8-Flash-Next on the moe-cache engine, pinned to v1.6 ([#1116](https://github.com/noonghunna/club-3090/pull/1116) by @noonghunna)
- perf(bench): per-depth PREFILL_RUNS, default 3,1 ([c9c3b49](https://github.com/noonghunna/club-3090/commit/c9c3b49d8cfc7112657769d454a87d0e49fe20d9))
- perf(setup): skip SHA re-verify when sha+size+mtime+revision are unchanged ([7e963d8](https://github.com/noonghunna/club-3090/commit/7e963d89b1897a5ac81f719c84c67a1d406d881a))
- perf(deepseek-v4-flash): default -ub/-b 2048 -> 4096 after re-measurement ([38a1b81](https://github.com/noonghunna/club-3090/commit/38a1b811ac20022747c64eca35381ac0a3bcf91f))
- Merge #1030: c3 Containers log-follow ([f]) — live tail with pause/resume ([#1030](https://github.com/noonghunna/club-3090/pull/1030) by @noonghunna)
- Merge #1046: test(list-topology-filter) — neutralize per-model default pins ([#1046](https://github.com/noonghunna/club-3090/pull/1046) by @noonghunna)
- Merge c3/add-model-ux: registry uplift + c3 add-model experience ([4d0ce4b](https://github.com/noonghunna/club-3090/commit/4d0ce4bc832af2868bd91b2438e32df92e9a9000))
- Merge master (4e6c3363) into c3/add-model-ux ([65680b1](https://github.com/noonghunna/club-3090/commit/65680b17e6314798a222e6d738fdb5701e15792f))
- Give the llama.cpp lineage the same drafter toggle (closes #1049) (#1050) ([#1050](https://github.com/noonghunna/club-3090/pull/1050) by @noonghunna)
- Unify the spec-decode drafter toggle across all 27 vLLM composes (#1048) ([#1048](https://github.com/noonghunna/club-3090/pull/1048) by @noonghunna)
- promote(qwen3.8-27b): dual-max incubating -> experimental after first boot + verify-full + bench (#1032) ([#1032](https://github.com/noonghunna/club-3090/pull/1032) by @noonghunna)
- bump(vllm-stable): v0.25.1 -> v0.27.1 (#1013) ([#1013](https://github.com/noonghunna/club-3090/pull/1013) by @noonghunna)
- Gate the Inkling moe-cache slugs + ship a residency sibling (#978) (#979) ([#979](https://github.com/noonghunna/club-3090/pull/979) by @noonghunna)
- Gate the moe-cache DeepSeek slugs: they had no host-RAM header (#977) ([#977](https://github.com/noonghunna/club-3090/pull/977) by @noonghunna)
- docs/UPSTREAM: #954 closed without upstream filing; this row is now the tracker ([0e9efad](https://github.com/noonghunna/club-3090/commit/0e9efad69a3bc6c931a4f44c5d9b54a32c175c6d))
- residency: split the drafter out of the static reserve (#953) (#969) ([#969](https://github.com/noonghunna/club-3090/pull/969) by @noonghunna)
- Harness integrity: BENCHMARKS.md false-fail, incomplete bench sampler, hermes reachability preflight (#968) ([#968](https://github.com/noonghunna/club-3090/pull/968) by @noonghunna)
- Retire all single-card llama.cpp + ik-llama qwen slugs and diffusiongemma (#966) ([#966](https://github.com/noonghunna/club-3090/pull/966) by @noonghunna)
- c3: add [w] downloaded-only catalog filter (#965) ([#965](https://github.com/noonghunna/club-3090/pull/965) by @noonghunna)
- Retire two ubergarm-iq4ks and all four mudler-apex slugs (#964) ([#964](https://github.com/noonghunna/club-3090/pull/964) by @noonghunna)
- Retire Ex0bit, byteshape, prithivMLmods/VibeThinker and bytkim slugs (#956) ([#956](https://github.com/noonghunna/club-3090/pull/956) by @noonghunna)
- Detect the model's reasoning switch instead of assuming Qwen's (#957) ([#957](https://github.com/noonghunna/club-3090/pull/957) by @noonghunna)
- Add Inkling-Small: two moe-cache slugs on a dedicated engine pin (#958) ([#958](https://github.com/noonghunna/club-3090/pull/958) by @noonghunna)
- Collapse repeated `-ot` into one comma-separated arg (fixes #948) (#949) ([#949](https://github.com/noonghunna/club-3090/pull/949) by @noonghunna)
- Add 90K prefill, TTFT, peak VRAM and draft acceptance to the DeepSeek row ([75c460a](https://github.com/noonghunna/club-3090/commit/75c460a0fbb56b8ae0d994d22f4c5b4280a79635))
- Record DeepSeek moe-cache quality + canonical bench numbers ([acf8fa0](https://github.com/noonghunna/club-3090/commit/acf8fa075c02c65826dbf2cd0f533ce55df5cca4))
- Add RTX A6000 hardware profile (GA102 / SM 8.6 / 48 GB) (#950) ([#950](https://github.com/noonghunna/club-3090/pull/950) by @noonghunna)
- Ignore .claude/ agent working state ([37d71e8](https://github.com/noonghunna/club-3090/commit/37d71e88cedc2534e89841c11bb2ac408cbe2c8e))
- Print applied residency (and its source) at launch (#933) ([#933](https://github.com/noonghunna/club-3090/pull/933) by @noonghunna)
- Let explicit OT_G<i> env win over auto-sized residency (#932) ([#932](https://github.com/noonghunna/club-3090/pull/932) by @noonghunna)
- Make the CPU-offload RAM gate residency-aware (#930) ([#930](https://github.com/noonghunna/club-3090/pull/930) by @noonghunna)
- services(litellm): route the DeepSeek-Flash slug through the gateway ([3061914](https://github.com/noonghunna/club-3090/commit/3061914e289b1ab8966e42f18a4f96a7e63ec578))
- bump(llama.cpp): server-cuda-b9967 → b10236 (DSpark; unblocks DeepSeek-Flash slugs) (#904) ([#904](https://github.com/noonghunna/club-3090/pull/904) by @noonghunna)
- p2p: scope the runtime messages to the card they apply to (#873 follow-up) ([01d8649](https://github.com/noonghunna/club-3090/commit/01d86496ac7a6fcb3dd3c4f03608912663aae7a6))
- report: tell 2-card PCIe rigs which P2P gate they are behind (#873) ([49ea265](https://github.com/noonghunna/club-3090/commit/49ea2657d502f0b532c2ff18691f64bfed767c2e))
- p2p: wire the transfer check, correct the auto-detect advisory (#873) ([17ca5b5](https://github.com/noonghunna/club-3090/commit/17ca5b517577237f553e2669cde4e3c4bd3a4bb4))
- p2p: correct the BAR1 story with #873's measured numbers ([1cca5e0](https://github.com/noonghunna/club-3090/commit/1cca5e0f0426b7a47bb840be29645d80b1bcc9c2))
- p2p: warn when BAR1 can't back the static-BAR1 P2P mapping (#873) ([ac4f4b1](https://github.com/noonghunna/club-3090/commit/ac4f4b1501b4414e4081378107c165035d3612b7))
- Probe the unlisted scene ports in gpu-mode status (#865) ([d992dca](https://github.com/noonghunna/club-3090/commit/d992dca404c961b9fca7bbe4804dbe2bfa5fe416))
- gpu-mode: say what the status line actually means (#865) ([2e22b28](https://github.com/noonghunna/club-3090/commit/2e22b282b1638da8adee23b9bd9a093225424ef7))
- bench+fix: htsglang mixed-VRAM row (#845) · gpu-mode status drift (#865) ([0cf0dd7](https://github.com/noonghunna/club-3090/commit/0cf0dd785d9d3c0d88b298613d649a2cd5a40113))
- profiles: promote decode_granularity into the model schema (#809 residual) ([81f76eb](https://github.com/noonghunna/club-3090/commit/81f76eba61873b62e35330916e38eb8fbd3a7590))
- bench-agentic: kill the epsilon divide, mirror the #854 ratio guard (#809 residual) ([439fc2e](https://github.com/noonghunna/club-3090/commit/439fc2e0758efa0a532037c623e88e446b02d9a1))
- c3: route the GGUF Bring download through the hf_fetch ladder (#804) ([af7a6e6](https://github.com/noonghunna/club-3090/commit/af7a6e69489e51c9fd6f05548555e49d491c4f01))
- setup: stop counting unverifiable files as SHA-verified (#857) ([27be701](https://github.com/noonghunna/club-3090/commit/27be70115a72f145d2dcf8682f525e6a1e7ad9bd))
- bench/rebench: three-layer interconnect capture + agentic & concurrency parity (#805) ([ab6108c](https://github.com/noonghunna/club-3090/commit/ab6108c43264f3ae83a274e424d6eb6d3c501126))
- downloader: three-rung resilience ladder for the >50 GB refusal (#804) ([5198c0d](https://github.com/noonghunna/club-3090/commit/5198c0d7a47c14a4bb0ec10614f2e494012720d3))
- downloader: verify weights in place + announce why a re-download starts (#812) ([7fe64ae](https://github.com/noonghunna/club-3090/commit/7fe64ae0be8690490410a7bb999820520b2b4947))
- status: flip the six vllm#50021-exposed slugs to ⚠️ Production w/ caveats ([1b2e386](https://github.com/noonghunna/club-3090/commit/1b2e38642b515557a0f2af228ac3086f2efa1db4))
- render: surface pool / hits / evictions in the default perf view ([f7e964d](https://github.com/noonghunna/club-3090/commit/f7e964de10606abc9a5e64c6cd2f342a8b2c3b9b))
- offload-matrix: stop INVALID_BYPASS overstating what it proves ([96fc191](https://github.com/noonghunna/club-3090/commit/96fc191eda5982676c094eaab5d8f18430df551a))
- offload-matrix: reap the layer probe's server on every exit path ([2f9d29f](https://github.com/noonghunna/club-3090/commit/2f9d29f4099c0665d44cfb441fc136a6a8b6fda2))
- offload-matrix: fix the three defects the first real matrix exposed ([a0313a5](https://github.com/noonghunna/club-3090/commit/a0313a53636debe112dc4e4bd434540bf39a818f))
- offload-matrix: make prefix caching an explicit, recorded dimension ([81928a1](https://github.com/noonghunna/club-3090/commit/81928a1e2252728b28ce3e35f964bb12db0c48c5))
- concurrency-probe: report NaN aggregate when a round had errors ([28a1494](https://github.com/noonghunna/club-3090/commit/28a1494062a2f9a37d6fc7bf9b03d1b19f81ee02))
- fixup(spark-dashboard): keep DOCKER_GID parameterized, drop unrelated UPSTREAM.md row ([e9b5595](https://github.com/noonghunna/club-3090/commit/e9b5595bc94d479ff4a94bbd301886dd63ff3d46))
- concurrency-probe: report TTFT + derived prefill tok/s per round and in verdict/RESULT ([6f52fef](https://github.com/noonghunna/club-3090/commit/6f52fef40de2727b3490c3216875711e700cab76))
- add offload-matrix: sweep CPU-offloaded MoE serving configs ([e94f6fa](https://github.com/noonghunna/club-3090/commit/e94f6fa96fdb739643e390a22f96230010dfa0be))
- probe: fail loudly when slot detection fails; add -np and /props detection (#818) (#819) ([#819](https://github.com/noonghunna/club-3090/pull/819) by @noonghunna)
- upstream: record #49757 do-not-vendor-on-v0.25.1 guard (sean's arm-H crash data, #810) ([4f712bf](https://github.com/noonghunna/club-3090/commit/4f712bf8ab39fcf2e523f393891ed9ad68f91b95))
- housekeeping: DTYPE_MATRIX V-scale retraction correction (#765), 43562 re-test trigger amendment, 35B nvfp4 KV stock-pin note ([8cb31b8](https://github.com/noonghunna/club-3090/commit/8cb31b896eca4ae83dd8a4c9e82c65bb9e856d50))
- compose caveats: complete the NVFP4-KV stock-pin reframe on the two sibling slugs ([a5f71b8](https://github.com/noonghunna/club-3090/commit/a5f71b8575892801e260041bf437f2063c83c0e6))
- compose caveats: NVFP4-KV stock-pin reframe + 65K-pin FP8-consequent + WSL allocator + #619 trap set (#765 #613 #617 #619) ([597f642](https://github.com/noonghunna/club-3090/commit/597f64228c3df7ec9e01278e1deb9efd54096d98))
- UPSTREAM: vllm#46329 row — SM120 NVFP4-KV V-scale write fix (jethac); the fix behind #765's 131K+MTP result ([6a4385b](https://github.com/noonghunna/club-3090/commit/6a4385bef8d318b164252898f056608c788d7ae4))
- BENCHMARKS: mixed-arch row corrections — 3090 Ti designation, 290 W cap, parity claim precision (#761) ([e048acd](https://github.com/noonghunna/club-3090/commit/e048acd89b8745f716c02aceafa9375e2f519f75))
- Fix power-cap sweep metrics and GPU limits (#802) ([#802](https://github.com/noonghunna/club-3090/pull/802) by @noonghunna)
- c3: add opt-in master logging (#801) ([#801](https://github.com/noonghunna/club-3090/pull/801) by @noonghunna)
- retire(beellama): deprecate all 10 slugs, remove DEFAULTS + walk entries (#98 won't-fix) (#799) ([#799](https://github.com/noonghunna/club-3090/pull/799) by @noonghunna)
- BENCHMARKS: paulp83's 5090+3090 mixed-arch dual — decode identical to 2x3090 (#761) ([1015622](https://github.com/noonghunna/club-3090/commit/10156225947c2fd03f2b131517aed3846b7da044))
- BENCHMARKS+MULTI_CARD: dual-fast v0.25.1 first-party re-run — version confound resolved (#773) ([7cbdd51](https://github.com/noonghunna/club-3090/commit/7cbdd5148e1d20406ea5a3c9b024ecd00c2e0516))
- BENCHMARKS+DTYPE: #773 round 3 — matched TP pair lands, Whamp v0.25.1 KV depth A/B, stale P2P cells fixed ([343a8bf](https://github.com/noonghunna/club-3090/commit/343a8bffb353637ce6ab83219ff33b4e24363f3d))
- BENCHMARKS: Whamp recovered his P2P state — three-way confound narrows to two ([79bc424](https://github.com/noonghunna/club-3090/commit/79bc424c2404d45759a6c2158cde7778f9fd02a0))
- Revert "docs(dtype): #594 backend-selection — cross-rig confirmation + TQ depth tiers (#773)" ([37502e1](https://github.com/noonghunna/club-3090/commit/37502e17f2256fe722153eec25a2857ab00d04f0))
- status: beellama/qwen-dflash-dual 🧪 -> ⏸️ upstream-gated (#740) ([c5b1db9](https://github.com/noonghunna/club-3090/commit/c5b1db901ca3b97449ee28493ae20550b30cdb1f))
- Guarantee UTF-8 mode for every python3 the scripts run (#779) (#782) ([#782](https://github.com/noonghunna/club-3090/pull/782) by @noonghunna)
- c3: add catalog "offload" column (weight-offload backend facet) (#757) ([#757](https://github.com/noonghunna/club-3090/pull/757) by @noonghunna)
- Make submit-bench.sh work on non-UTF-8 locales, atomically (#777) (#780) ([#780](https://github.com/noonghunna/club-3090/pull/780) by @noonghunna)
- Make test-submit-bench self-contained instead of rig-dependent (#776) (#778) ([#778](https://github.com/noonghunna/club-3090/pull/778) by @noonghunna)
- Route every compose port through ${BIND_HOST:-0.0.0.0} + guard test (#764) ([#764](https://github.com/noonghunna/club-3090/pull/764) by @datanerdie)
- Publish canonical 8-pack pair 118/123; record the +/-3 n=1 noise band ([0d6baad](https://github.com/noonghunna/club-3090/commit/0d6baad4e269153d085313141e56a466dd8cda0c))
- Correct hermesagent attribution: confounded, not variance ([a2ac2fa](https://github.com/noonghunna/club-3090/commit/a2ac2fac7793f3d04b45d5be7b24475d086325b1))
- Wire froggeric template onto the 4 native 35B-A3B vLLM composes (#739) ([#739](https://github.com/noonghunna/club-3090/pull/739) by @noonghunna)
- c3: catalog search covers every display column (raw + label forms) ([23ec939](https://github.com/noonghunna/club-3090/commit/23ec939d1dbccad02a712e8ac275a04c1464270d))
- registry: chat_template facet — template regime queryable per slug ([51eb8d4](https://github.com/noonghunna/club-3090/commit/51eb8d4c03efc90089d26737eeacd206906b233b))
- gpu-mode: gemma scene off the deprecated compose; Tess hybrid corrections; kevin canary row ([a6a214f](https://github.com/noonghunna/club-3090/commit/a6a214f42d929c3253dac894a08faec2bf726974))
- Re-vendor froggeric chat template v19 -> v21.3 (#671: VSCode agent fix) (#738) ([#738](https://github.com/noonghunna/club-3090/pull/738) by @noonghunna)
- gpu-mode: start spark-dashboard in all serving scenes (+ off stops it) ([da68f06](https://github.com/noonghunna/club-3090/commit/da68f065703c7905158b49a9d90bc1858bfd8062))
- spark-dashboard: default DOCKER_GID 999 (community common case) ([4ed7833](https://github.com/noonghunna/club-3090/commit/4ed7833b8bd079e44abf044888c66b78a9df261b))
- services: add spark-dashboard — live GPU + vLLM runtime metrics (:3010) ([9ce4adf](https://github.com/noonghunna/club-3090/commit/9ce4adf72dd57d620d43dc7abc9f5660d8b0dc3c))
- Vendor vllm#48375 + flip prefix-caching default back ON (tiered) — ends the #720 interim (#736) ([#736](https://github.com/noonghunna/club-3090/pull/736) by @noonghunna)
- Add vllm/tess-dual-w4a16: the MTP-revival slug (262K, MTP n=5, #662) (#735) ([#735](https://github.com/noonghunna/club-3090/pull/735) by @noonghunna)
- c3: W4A8 int8-activation opt-in on the serve-confirm modal (#609) (#732) ([#732](https://github.com/noonghunna/club-3090/pull/732) by @noonghunna)
- W4A8 knob: wire multi-fast + document the nvfp4/fp8 exclusion (#609 follow-up) (#731) ([#731](https://github.com/noonghunna/club-3090/pull/731) by @noonghunna)
- W4A8 wiring: shipped serve-time knob on vllm/dual + vllm/minimal (#609) (#730) ([#730](https://github.com/noonghunna/club-3090/pull/730) by @noonghunna)
- Close out the #686 residuals: HF_TOKEN from .env + MoppelMat's 4-card row (#729) ([#729](https://github.com/noonghunna/club-3090/pull/729) by @noonghunna)
- hf(): stall watchdog + stale-lock clearing — fix the #726 lock-wait hang (#728) ([#728](https://github.com/noonghunna/club-3090/pull/728) by @noonghunna)
- Harden the AI Studio installer: prevent the #686 failure classes (#715) (#727) ([#727](https://github.com/noonghunna/club-3090/pull/727) by @noonghunna)
- c3 catalog: provider/GB/act columns + [|] column picker (closes #723, closes #724) (#725) ([#725](https://github.com/noonghunna/club-3090/pull/725) by @noonghunna)
- Deprecate vllm/qwen-27b-dual-balanced (tier-space review) ([c88cca3](https://github.com/noonghunna/club-3090/commit/c88cca337307d4d156f0a7a017f5cd875ee006a7))
- Qwen3-Next: prefix-caching OFF by default (MTP×prefix-cache #710) (#720) ([#720](https://github.com/noonghunna/club-3090/pull/720) by @noonghunna)
- nvfp4: note turbo4_nc KV craters recall on scale-less checkpoint ([0848dfa](https://github.com/noonghunna/club-3090/commit/0848dfa86825b63777586be58d34a163397764cc))
- Promote nemotron-75b-multi-mtp: experimental -> production w/ caveats (#706) (#716) ([#716](https://github.com/noonghunna/club-3090/pull/716) by @noonghunna)
- Harden setup-ai-studio.sh: fail loud on OWUI port-8080 conflict (#686) (#714) ([#714](https://github.com/noonghunna/club-3090/pull/714) by @noonghunna)
- Switch Qwen vLLM KV fp8_e5m2->fp8_e4m3 + HOL threshold on by default (#713) ([#713](https://github.com/noonghunna/club-3090/pull/713) by @noonghunna)
- Add --long-prefill-token-threshold 2048 to gemma-4-26b-a4b concurrent lanes (on-rig validated) (#712) ([#712](https://github.com/noonghunna/club-3090/pull/712) by @noonghunna)
- Env-ify --max-num-batched-tokens across 22 vLLM composes (behavior-identical) (#709) ([#709](https://github.com/noonghunna/club-3090/pull/709) by @noonghunna)
- Fix Nemotron OOM on 4x3090: chunked prefill on + 200K + fp8 KV (#708) ([#708](https://github.com/noonghunna/club-3090/pull/708) by @noonghunna)
- Add nemotron-3-puzzle-75b: experimental vllm/nemotron-75b-multi-mtp (4x3090 NVFP4) (#704) ([#704](https://github.com/noonghunna/club-3090/pull/704) by @noonghunna)



[Pin: `git checkout v0.11.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.10.2...v0.11.0)
## v0.10.2 — 2026-07-13


### ✨ Features

- feat(resolver): arch-gate the beellama DFlash single-card default off non-sm_86 (#693) (#696) ([#696](https://github.com/noonghunna/club-3090/pull/696) by @noonghunna)
- feat(c3): route-G [D] downloads GGUF files directly, not via pull.sh (#660) ([#660](https://github.com/noonghunna/club-3090/pull/660) by @noonghunna)
- feat(c3): route-G supports embedded MTP, not just external drafters (#659) ([#659](https://github.com/noonghunna/club-3090/pull/659) by @noonghunna)
- feat(c3): GGUF route-G fit + compose emit (#650) ([#650](https://github.com/noonghunna/club-3090/pull/650) by @noonghunna)
- feat(c3): UI/UX phase 3 — download preflight, jobs chip, route language (#649) ([#649](https://github.com/noonghunna/club-3090/pull/649) by @noonghunna)
- feat(c3): UI/UX phase 2 — B&V stage hierarchy (state → action → details) (#648) ([#648](https://github.com/noonghunna/club-3090/pull/648) by @noonghunna)
- feat(c3): ② Serve spec-dec — engine-driven drafter SELECTOR (not just on/off) (#638) ([#638](https://github.com/noonghunna/club-3090/pull/638) by @noonghunna)
- feat(c3): ② Serve editor — custom values, engine KV, real spec, preview (#637) ([#637](https://github.com/noonghunna/club-3090/pull/637) by @noonghunna)
- feat(c3): ② Serve override editor — retune served-name/ctx/KV/spec/util (#636) ([#636](https://github.com/noonghunna/club-3090/pull/636) by @noonghunna)
- feat(byo): apply-swap — download + serve a Route-C fine-tune (#628) ([#628](https://github.com/noonghunna/club-3090/pull/628) by @noonghunna)
- feat(c3): add Spec Dec column to Catalog + fold into funnel labels ([a62784c](https://github.com/noonghunna/club-3090/commit/a62784c132d559fd0e6328e8f86e788418cf2720))
- feat(nvfp4): SPEC=off toggle for the 27B nvfp4 composes (#617) ([f50db81](https://github.com/noonghunna/club-3090/commit/f50db81ee8bdd8882e3651daf62089167081021f))
- feat(c3): New-cluster setup modal — C2 (#610 Phase C, complete) ([6ea2531](https://github.com/noonghunna/club-3090/commit/6ea2531db829251f5508c4376850e01c5b2ae4b8))
- feat(c3): cluster view in the Operate pane — C1 (#610 Phase C) ([ee573f6](https://github.com/noonghunna/club-3090/commit/ee573f6cc46e47f9639cc6be769ea7fec36dca12))
- feat(cluster): scripts/cluster.sh — GPU-cluster management CLI (#610 Phase A′) ([70c87a1](https://github.com/noonghunna/club-3090/commit/70c87a139b8b1d14ad3fa7ee26dc37ad53269d86))
- feat(estate): UUID-pin estate GPUs + placement assertion (#610 Phase A) ([3970c2d](https://github.com/noonghunna/club-3090/commit/3970c2d7c50c80f000c8b752f569918e210a1b26))
- feat(qwen-moe): NVFP4 35B-A3B community slugs — the unified-memory pairing ([1ba1a89](https://github.com/noonghunna/club-3090/commit/1ba1a89d7ca65e93a3ed95fdb553968f514db7be))
- feat(quality): sandbox preflight hardening + benchlocal-cli in report.sh ([ea9c233](https://github.com/noonghunna/club-3090/commit/ea9c233fefcb406c9553a326ffc5135fc6091e67))
- feat(c3): hide hardware-incompatible slugs by default + warn-before-download ([e09eb3f](https://github.com/noonghunna/club-3090/commit/e09eb3f0afcc38fa2c350694f7e111e1464476e8))
- feat(qwen): NVFP4 community-validated slugs for Hopper/Blackwell (2 composes) ([34b1797](https://github.com/noonghunna/club-3090/commit/34b17975686290b5eabe9ca9202086a1c11352d9))
- feat(c3): add Weights + KV columns to the catalog ([18fcedb](https://github.com/noonghunna/club-3090/commit/18fcedb4fe4e26871a586c8446f64c65a718e48c))
- feat(qwen): flip multi-max to fp8/e4m3 KV + weights-conditional Ampere compat ([fabf9ce](https://github.com/noonghunna/club-3090/commit/fabf9ce1eab19331603912ba1dd0db4497f2bbc5))
- feat: switch dual-max KV from int8_per_token_head to fp8 ([6eaeb2b](https://github.com/noonghunna/club-3090/commit/6eaeb2bd447e3491b47bc2030cb7172411c6290e))


### 🐛 Bug fixes

- fix: restore pre-sweep power limits (#699) ([#699](https://github.com/noonghunna/club-3090/pull/699) by @kevinb361)
- fix(studio): setup-ai-studio no longer silently no-ops when .env lacks LANIP (#686) (#703) ([#703](https://github.com/noonghunna/club-3090/pull/703) by @noonghunna)
- fix(setup): consent-gated hf-CLI install — fixes PEP 668 externally-managed wall on WSL/Ubuntu 24.04 (#701) ([#701](https://github.com/noonghunna/club-3090/pull/701) by @noonghunna)
- fix(nvlink): pcie_p2p no longer claims "engaged" without verifying the driver granted it (#695) ([#695](https://github.com/noonghunna/club-3090/pull/695) by @noonghunna)
- fix(compat): C5 wrongly rejects nvfp4 + fp8_e4m3 KV on Ampere (#686) (#694) ([#694](https://github.com/noonghunna/club-3090/pull/694) by @noonghunna)
- fix(c3): put repo root on sys.path so ② Serve emit can import scripts (#657) ([#657](https://github.com/noonghunna/club-3090/pull/657) by @noonghunna)
- fix(test): sync test-pull-swap.sh emit asserts with P2b env-gating (#656) ([#656](https://github.com/noonghunna/club-3090/pull/656) by @noonghunna)
- fix(c3): route-C swap compose — absolute mounts + runtime-dir location (#655) ([#655](https://github.com/noonghunna/club-3090/pull/655) by @noonghunna)
- fix(c3): route-G GGUF serve — single /models mount + runtime-dir compose (#654) ([#654](https://github.com/noonghunna/club-3090/pull/654) by @noonghunna)
- fix(c3): honest "won't fit" verdict + reachable custom-slug hatch (#653) ([#653](https://github.com/noonghunna/club-3090/pull/653) by @noonghunna)
- fix(c3): honest ② Serve copy + GB disk-fit labels (post-#647/#649 nits) (#651) ([#651](https://github.com/noonghunna/club-3090/pull/651) by @noonghunna)
- fix(c3): UI/UX phase 1 — serve honesty, footer labels, promote preview (#647) ([#647](https://github.com/noonghunna/club-3090/pull/647) by @noonghunna)
- fix(ik-llama): driver-aware cu13/cu12 image select + preflight hint + docs (#633) (#640) ([#640](https://github.com/noonghunna/club-3090/pull/640) by @noonghunna)
- fix(launcher): GGUF verify-glob (#634) + .env engine-image passthrough (#632) (#639) ([#639](https://github.com/noonghunna/club-3090/pull/639) by @noonghunna)
- fix(c3): ② Serve honest for Route-C + [s] advance key (kill the dead-end) (#635) ([#635](https://github.com/noonghunna/club-3090/pull/635) by @noonghunna)
- fix(c3): ⏎ on ① Bring advances to ② Serve when weights present (#631) ([#631](https://github.com/noonghunna/club-3090/pull/631) by @noonghunna)
- fix(c3): hide [D] when brought weights on disk; ② Serve emits swap (#630) ([#630](https://github.com/noonghunna/club-3090/pull/630) by @noonghunna)
- fix(nvfp4): disable deepgemm on consumer cards ([fbf6ab9](https://github.com/noonghunna/club-3090/commit/fbf6ab9022a1f692c68b656ee7553b0469f2c8a7))
- fix(launch): runtime-agnostic GPU pinning via UUIDs — CDI/NixOS support (#610) ([510a76c](https://github.com/noonghunna/club-3090/commit/510a76c885cb83c55d47ea25e9ff6eba1b06efc2))
- fix(quality): precise benchlocal-cli source (sha/describe) — version is blind ([f6a344c](https://github.com/noonghunna/club-3090/commit/f6a344cf4f37ca2c499e91c423990e0323c6aa06))
- fix(c3): real GGUF quant for custom-named packs via quant_label ([d6416a5](https://github.com/noonghunna/club-3090/commit/d6416a55404162a87f3384cfc742d5c5a16332a6))
- fix(c3): derive Weights labels by pattern, not hand-map + ⑂ legend ([1dcba14](https://github.com/noonghunna/club-3090/commit/1dcba14ef6fc078e81393c4c6a181ff2dac646f7))
- fix(c3): width-stable status glyphs + reorder catalog columns ([e60a7ed](https://github.com/noonghunna/club-3090/commit/e60a7eddb845c1877b01533bed477568b61f0372))
- fix(launch): make the switch/launch table derivation stdlib-only (#584) ([b1562dd](https://github.com/noonghunna/club-3090/commit/b1562dd1c77bcbb76205f13202b67980dbd6bc94))
- fix(c3): surface submission-only slugs in the catalog TPS column (⑂-labelled) ([b0c5bc1](https://github.com/noonghunna/club-3090/commit/b0c5bc1d473786a57fe00efd6f94b6a04f108131))
- fix(launcher): read YAML as UTF-8 in registry-emit (switch broke on non-UTF-8 locales) ([0ecf839](https://github.com/noonghunna/club-3090/commit/0ecf839450b2df6364937d9ca2641d4b798d22a4))
- fix(c3): show submission-only baselines in the funnel card + 8pk on ⑂ lines ([c792e7d](https://github.com/noonghunna/club-3090/commit/c792e7ddc1fc02d604028edf47b7b20ad8b3e8fe))
- fix(#535): fail fast + actionable when gpu_memory_utilization doesn't fit free VRAM ([05f1076](https://github.com/noonghunna/club-3090/commit/05f10762659a723f84eae40f4df9e4b83c378b4a))


### 📝 Documentation

- docs(upstream): mark club-3090 #548 CLOSED (cache-untrack fix #572 shipped; upstream AOT-cache-key residual remains) ([59705e2](https://github.com/noonghunna/club-3090/commit/59705e2a9038f54b103f7fb3948c1cefb12c0277))
- docs(bench): fold #642 — internalcore2's virtualized 2×3090 Gen4 x8/x8 (Proxmox passthrough) dual row ([e8d04fc](https://github.com/noonghunna/club-3090/commit/e8d04fc4cbd4c648c92b5c17703e8fc059b96da8))
- docs(tools): dedicated repack_prefix.md — scope, usage, benefits (#700 follow-up) ([180f69c](https://github.com/noonghunna/club-3090/commit/180f69c91d769b4607df05ed237ae123f863cdff))
- docs(upstream): #178 lead — kevinb361 can't repro qwen3_coder corruption (froggeric template + v0.25.0 confounds) ([d2624ca](https://github.com/noonghunna/club-3090/commit/d2624cafa897c6affc2f9295af5badf8a8541c8a))
- docs(upstream): beellama — cameronr running v0.3.1-stable retest; preview tag 404s (digest-pin unaffected) ([40c8bd9](https://github.com/noonghunna/club-3090/commit/40c8bd9d83c5d44806f43ed9a39b1fe74d7dec30))
- docs(upstream): beellama row — launch-gate PR #696 + sm_89-natively-compiled correction ([148e94c](https://github.com/noonghunna/club-3090/commit/148e94cb82c5e5909ac8fb1e50750604129ba077))
- docs: record #693 — beellama/dflash DFlash broken on sm_89 (Ada); steer 4090 to ik-llama ([11bebde](https://github.com/noonghunna/club-3090/commit/11bebde5bec65393b3a4d9c2a8cbb3c39fa28a7a))
- docs: refresh expired Discord invite link (FAQ + README + issue template) ([5eff4eb](https://github.com/noonghunna/club-3090/commit/5eff4eb61bff9b9214f7ece05245a8e09dd9f897))
- docs: cross-link Cliff 3 ↔ LMCache — offload IS the mitigation, not a victim ([101077f](https://github.com/noonghunna/club-3090/commit/101077fdf215f837886f59fed9952903958ab8c5))
- AGENTS.md: log-file rule for long-running tests (no tail/grep pipes) ([2d7c1d0](https://github.com/noonghunna/club-3090/commit/2d7c1d06d74a869639012fdc834a3f4856ce99de))
- AGENTS.md: add 'Running a full eval — two non-overlapping passes' to Tests ([11c979d](https://github.com/noonghunna/club-3090/commit/11c979df9c892a8b2dbe5dc43ef14078cc8d99be))
- docs(pull): document MODEL_DIR storage convention (curated vs BYO tiers) ([3599fab](https://github.com/noonghunna/club-3090/commit/3599fab24d731df3445be0b66b126d080073ada8))
- docs(qwen): sync multi-max fp8 kv header ([23fc84f](https://github.com/noonghunna/club-3090/commit/23fc84f0795a465c25889d76a91a3ec91e6a65a7))
- docs: dedicated CLUSTERS.md — creating & managing multi-model clusters (#610) ([89fa15a](https://github.com/noonghunna/club-3090/commit/89fa15a3b704cd61704231032d4f1fd2912d2bd5))
- docs(nvfp4): correct the KV-scales story — declared, NOT shipped, both models ([efcf81c](https://github.com/noonghunna/club-3090/commit/efcf81c0c42029728138252f027f6e7431c4ad9b))
- docs(dual): de-stale the dual-max row — fp8/e4m3 KV + Production post-#594 ([2e05264](https://github.com/noonghunna/club-3090/commit/2e05264c4b3a3042d133717c8d87cacdaef941f2))
- docs(agents): fix stale guidance + add user-rig framing to AGENTS.md ([196d18a](https://github.com/noonghunna/club-3090/commit/196d18a213ba40c263a44b827c6ddafe248d4873))
- docs: note W8A8 INT8 is Ampere/Ada/Hopper-only (dead on Blackwell sm>=10.0) ([78798eb](https://github.com/noonghunna/club-3090/commit/78798eb6598584cf6953e28706cb7f0760ca9e2e))
- docs(compose): de-stale vLLM version in 5 qwen headers (v0.21/v0.22 -> v0.24) ([0f3ca1c](https://github.com/noonghunna/club-3090/commit/0f3ca1c4cb3aa0c8e8b1d43285b824981966c4b9))
- docs(multi-max): caveat — fp8 KV flip needs fresh 4-card re-validation ([ffbcb64](https://github.com/noonghunna/club-3090/commit/ffbcb64dcff86ef873506c6e10d88a0b2bf87bab))
- docs: fp8/e4m3 KV finding for dual-max (#594) — backend, scale, quality tie ([b56b7bd](https://github.com/noonghunna/club-3090/commit/b56b7bdce37a49d7c9f812ccfb18165960c258cd))
- docs(dual-max): accurate fp8/e4m3 KV header — scale=1.0, FlashInfer, quality tie, soak PASS ([605b8a6](https://github.com/noonghunna/club-3090/commit/605b8a6f9467d3fd86072c1ca9b812f8b0c54fb4))
- docs: cross-engine note — the consumer-vs-datacenter KV limit is vLLM-only ([6af5ccf](https://github.com/noonghunna/club-3090/commit/6af5ccfbf5fdd2b0ebf8db2bc56666d318ba4be6))
- docs: document the weights-vs-KV and consumer-vs-datacenter quant splits ([b0872f5](https://github.com/noonghunna/club-3090/commit/b0872f59898a6335dc48781cff5d45ca9de44c5b))


### 🔧 Pin bumps + upstream

- Add engine-pin-bump.sh — mechanical half of an engine image-pin bump (#681) ([#681](https://github.com/noonghunna/club-3090/pull/681) by @noonghunna)
- Bump llama.cpp pin to server-cuda-b9967 across all composes (+4 think-ON) (#680) ([#680](https://github.com/noonghunna/club-3090/pull/680) by @noonghunna)


### 🛠️ Scripts + tooling

- report.sh: capture motherboard + BIOS in the System section (#690) (#692) ([#692](https://github.com/noonghunna/club-3090/pull/692) by @noonghunna)
- preflight: warn on single-card GPU_MEMORY_UTILIZATION override above default (#641) ([#641](https://github.com/noonghunna/club-3090/pull/641) by @noonghunna)
- tools: add HTTP model-switch service (thin wrapper over switch.sh) ([c22a9d2](https://github.com/noonghunna/club-3090/commit/c22a9d2d84cfe13c14a6784387f7e59f59188de9))


### 🧹 Maintenance

- refactor(pods): rename cluster → pod (#610) + heterogeneous-rig guidance ([65eb109](https://github.com/noonghunna/club-3090/commit/65eb10981289d2d2403ff6fd1e5773a9baa92036))


### 🧹 Other

- Add repack_prefix.py — safetensors key-rename tool for AutoRound INT4 checkpoints (#700) ([#700](https://github.com/noonghunna/club-3090/pull/700) by @BlackBox-Labs)
- docs/nvlink: correct the NVLink decode uplift — it's a prefill lever, not a decode one (#698) (#702) ([#702](https://github.com/noonghunna/club-3090/pull/702) by @noonghunna)
- QUALITY_TEST: methodology — which probe for which comparison question ([c74d626](https://github.com/noonghunna/club-3090/commit/c74d626a45e279148f486b438c70354266c5a685))
- BENCHMARKS: de-blind single-nvfp4 ceiling on the #613 5090 row (@paulp83 #617) ([f86e063](https://github.com/noonghunna/club-3090/commit/f86e06393a83ec5cdbbf9a0aba0e42fba7a7e21e))
- De-blind single-nvfp4 ceiling: MTP-on ~98K on headless 5090 (#617 @paulp83) ([655bde1](https://github.com/noonghunna/club-3090/commit/655bde1b696c7df192e54fba5e5e9db0591794c5))
- Record Tess vLLM recipe arms: precision is the lever (FP8 111/117, nvfp4 recipe a wash) ([969382d](https://github.com/noonghunna/club-3090/commit/969382daa1a2be1e718bf58e629a2ce9186f1a28))
- QUALITY_TEST: pass@1 vs pass@N — the churn-harvest ceiling ([8244b21](https://github.com/noonghunna/club-3090/commit/8244b21920aa187c70fdf9d81dc8666212636d02))
- Re-tier tess4-model-floor per Sean's b9967 x3 data + the A0 amendment ([11af94a](https://github.com/noonghunna/club-3090/commit/11af94a1130cfba8484e16184642865bbcd56732))
- Record Tess vLLM A0 baseline: 106 off / 113 on — fallback triggered, slug stays 🧪 ([334b20c](https://github.com/noonghunna/club-3090/commit/334b20cf017160c5d31872ca55c324c434d10325))
- Promote Tess dual llama.cpp compose to Production (refresh: OFF 116 / ON 117) ([5621d9a](https://github.com/noonghunna/club-3090/commit/5621d9a12922b3497a0d85f5d43d62dac8733eb5))
- nvfp4 composes: document the unsloth (compressed-tensors) provider variant ([f19139f](https://github.com/noonghunna/club-3090/commit/f19139fbef61e0b725497a3d815da7167accfa3c))
- QUALITY_TEST: both-modes probe example + measured scenario-set runtimes ([be2ce99](https://github.com/noonghunna/club-3090/commit/be2ce99223cb98abf81bb7a6ecb3913635e30356))
- Wire benchlocal scenario selection + incremental/resume through the quality stack (#683) ([#683](https://github.com/noonghunna/club-3090/pull/683) by @noonghunna)
- BENCHMARKS: Tess dual b9967 re-bench + EAGLE3-vs-MTP external A/B (MTP wins) ([fed2ff7](https://github.com/noonghunna/club-3090/commit/fed2ff75e6cd9011da2b7bbfc64da433f94a37f0))
- Docs: pin policy trigger (2) — stability pins; fix stale llama.cpp/vLLM pin rows ([f9667e9](https://github.com/noonghunna/club-3090/commit/f9667e9e98f395d725bd80732c1dbeadffcd049b))
- Tess dual compose: date the streaming+thinking caveat as non-repro on b9967 ([c02c28e](https://github.com/noonghunna/club-3090/commit/c02c28e2d37556d2faa7b2e794b0d8c66c91d007))
- BENCHMARKS: add EAGLE3-GGUF draft provenance to the #674 single-4090 row ([6da2456](https://github.com/noonghunna/club-3090/commit/6da2456b4d9e2c179fe1ab4fedef4a40dd9ffbc2))
- BENCHMARKS: fix stale Tess intro pin (b9246 → b9967, missed by #680) ([f2345fc](https://github.com/noonghunna/club-3090/commit/f2345fc4f17cf990ee348fd235c24ad47629f76a))
- BENCHMARKS: add single-4090 Tess-4 + Eagle3 8-pack quality row (#674) ([#674](https://github.com/noonghunna/club-3090/pull/674) by @seanyourhighness)
- Add vllm/tess-dual-nvfp4: first vLLM Tess slug (fastest Tess on 2x24GB) (#679) ([#679](https://github.com/noonghunna/club-3090/pull/679) by @noonghunna)
- Add rerun-failed-packs.sh: re-test only failing packs + flake verdict (#678) ([#678](https://github.com/noonghunna/club-3090/pull/678) by @noonghunna)
- tess-dual-mtp: record first-party REASONING_BUDGET A/B result in header ([e8f5c3d](https://github.com/noonghunna/club-3090/commit/e8f5c3d689955c2714f482f29232e8ccec522b09))
- tess-dual-mtp: default REASONING_BUDGET=16384 (inert while thinking off) ([e3f6f02](https://github.com/noonghunna/club-3090/commit/e3f6f023566d3b00b13b86cd6923f8e157c8dced))
- c3: render caveats status as an orange checkmark instead of ❗ ([525f5a0](https://github.com/noonghunna/club-3090/commit/525f5a00cb40669b47e641e28102b2e1c7de24a6))
- Promote vllm/qwen-35b-a3b-dual-nvfp4-fast: experimental -> caveats (#676) ([#676](https://github.com/noonghunna/club-3090/pull/676) by @noonghunna)
- KV scales settled: unsloth checkpoint scales LOAD on the hybrid (and tie) ([86fb581](https://github.com/noonghunna/club-3090/commit/86fb58156906f4b4a5319f54536a0d7499a7f7c9))
- Add vllm/qwen-35b-a3b-dual-nvfp4-fast: Ampere-validated unsloth NVFP4 MoE slug (#675) ([#675](https://github.com/noonghunna/club-3090/pull/675) by @noonghunna)
- Add BENCHMARKS row: unsloth 27B NVFP4 provider A/B — tie with nvidia export ([f0c773e](https://github.com/noonghunna/club-3090/commit/f0c773e44760d5125e049b8221e2487c7af288a4))
- Docs pass: lightweight-path checklist + retire nightly/Genesis examples ([87627fd](https://github.com/noonghunna/club-3090/commit/87627fdf54cbbdd7e4f1e0256a57e039b04e6a30))
- Add BENCHMARKS row: unsloth 35B-A3B NVFP4-Fast ties AutoRound tier on 2x3090 ([280a4e8](https://github.com/noonghunna/club-3090/commit/280a4e847572e930fd7c691244c7888cc7ec76ad))
- Correct Tess-4-27B arch description: hybrid attention, not uniform GQA ([8b68541](https://github.com/noonghunna/club-3090/commit/8b68541af08e1780f3c2bbbaeaa7babab608cbe7))
- Add spec-sweep.sh: standardized draft-depth n-sweep for spec-decode drafters (#673) ([#673](https://github.com/noonghunna/club-3090/pull/673) by @noonghunna)
- PROVENANCE: record froggeric v21.3 rejection (hermes-timeout gate failure) ([fee2b40](https://github.com/noonghunna/club-3090/commit/fee2b40340596f94ae484a73d22762b5b14d903c))
- BENCHMARKS: NVFP4-on-Ampere row (Marlin W4A16 fallback, 2x3090) ([76dbc00](https://github.com/noonghunna/club-3090/commit/76dbc009a9fe6a301a95abc1930c778012123895))
- NVFP4: unhide on fallback-capable hardware (fallback_sm + hw_fallback badge) (#670) ([#670](https://github.com/noonghunna/club-3090/pull/670) by @noonghunna)
- concurrency-probe: report aggregate tok/s (verdict + RESULT + sweep) (#669) ([#669](https://github.com/noonghunna/club-3090/pull/669) by @noonghunna)
- bench-agentic: don't let a truncated tool call poison the ramp (#665) (#667) ([#667](https://github.com/noonghunna/club-3090/pull/667) by @noonghunna)
- Promote qwen-35b-a3b-single-nvfp4 → ⚠️ Production w/ caveats (#666) ([#666](https://github.com/noonghunna/club-3090/pull/666) by @noonghunna)
- announcement template: add §7 'Run the evals' section ([da063d7](https://github.com/noonghunna/club-3090/commit/da063d7714d527c1c2f4f541227f607b4a2e842c))
- rebench-full: replace fragile --help with a self-contained usage() (#664) ([#664](https://github.com/noonghunna/club-3090/pull/664) by @noonghunna)
- Record Tess-4-27B MTP n-sweep: n=2 is the sweet spot ([977d34f](https://github.com/noonghunna/club-3090/commit/977d34fe8d6f9d785b37930823e864378711a8a4))
- Add Tess-4-27B to the catalog (llama.cpp dual, external MTP, 262K) (#661) ([#661](https://github.com/noonghunna/club-3090/pull/661) by @noonghunna)
- deriver: resolve HF_HOME from MODEL_DIR so bare pull.sh lands on the model disk (#646) ([#646](https://github.com/noonghunna/club-3090/pull/646) by @noonghunna)
- deriver: include a dedicated MTP head in the weight download set (#645) ([#645](https://github.com/noonghunna/club-3090/pull/645) by @noonghunna)
- c3+pull: detect in-progress downloads + per-repo lock (#617) (#644) ([#644](https://github.com/noonghunna/club-3090/pull/644) by @noonghunna)
- c3: bring [D] download parity with the catalog path (#617) (#643) ([#643](https://github.com/noonghunna/club-3090/pull/643) by @noonghunna)
- Re-derate 27B nvfp4 single default: SPEC=on + 65K (keep MTP's 2x) ([f4cbd5a](https://github.com/noonghunna/club-3090/commit/f4cbd5a5a2f7147640a059a4675f2344e69e45f2))
- Detect MTP head in BYO Route-C swap instead of blanket spec-drop ([fdbd68b](https://github.com/noonghunna/club-3090/commit/fdbd68bc3a66401ae8d0016844b45028f5a7b0ae))
- Promote vllm/qwen-27b-multi-max to Production (v0.24.0 4-card gate) ([10f5b55](https://github.com/noonghunna/club-3090/commit/10f5b55adb250e4a6b2d13f7bb642fbda788b017))
- data(nvfp4): 35B-A3B 5090 baseline — corroborate #619 with #612 (120K NIAH) ([ef51f77](https://github.com/noonghunna/club-3090/commit/ef51f7778f5af4c4db9f7d88d45f7d8b5e840780))
- data(nvfp4): first NVFP4 validation — 35B-A3B single on RTX 5090 (#619) ([c3f32f8](https://github.com/noonghunna/club-3090/commit/c3f32f8fd642e1d880f6ca4b65354c8d7fb4d33e))
- data(baselines): ingest guybrush's full 8-pack on 2x5090 dual-max — 109/150, cross-arch parity ([55c468d](https://github.com/noonghunna/club-3090/commit/55c468d15c095c3115cd185fdff713bfb6edfc19))
- Record dual-max's 5090 fp8 quality (102/150, guybrush01 #571) ([7cb11cd](https://github.com/noonghunna/club-3090/commit/7cb11cda912761226c4b569c77ef4d7af3453d24))
- Record multi-fast's measured 4-card quality (108/150, @ryanmpelletier #584) ([cbe544a](https://github.com/noonghunna/club-3090/commit/cbe544a3c63ac8a57aa7210a69a8303e0b44cebb))
- Promote vllm/qwen-27b-multi-max to Production w/ caveats (@Whamp #446) ([796ceaf](https://github.com/noonghunna/club-3090/commit/796ceaf6af80397c0b962be42039bc9c8ab86fb7))
- Promote vllm/qwen-27b-dual-max to Production (soak completes the gate) ([7174ad9](https://github.com/noonghunna/club-3090/commit/7174ad91c46af4e0c3e60954ee4b536da088565e))
- DeepGEMM: cover fp8-dynamic weights too (agents-a1) — all fp8 slugs 5090-safe ([7e474f4](https://github.com/noonghunna/club-3090/commit/7e474f4c2b96a123f32328b06b409d15f0f71d8d))
- fp8 composes: add VLLM_USE_DEEP_GEMM pass-through parity + drift guard ([f3b55a0](https://github.com/noonghunna/club-3090/commit/f3b55a03afc70e6969e26c030c5d82c8468dfcdf))
- Promote vllm/qwen-27b-multi-fast to Production + induct 4x3090 baseline (#584) ([b8f2d2b](https://github.com/noonghunna/club-3090/commit/b8f2d2b927c5441d086e8f3787b453b86f94ecbd))
- dual-max: induct 2x3090 baseline row + correct the stale ~56 TPS probe ([fd56fe7](https://github.com/noonghunna/club-3090/commit/fd56fe7ad50c4f01e9e0f79d4a336d589a1362b3))
- ① Bring dogfood r2: clean labels · titled fields · selected-slug detail card ([235ab0b](https://github.com/noonghunna/club-3090/commit/235ab0bd68d1a56cc333242498ba471e678e0075))
- ① Bring: ONE starred recommendation — smallest fitting topology wins ([4eb238d](https://github.com/noonghunna/club-3090/commit/4eb238d778fc7789b702dc89580fbccc94ca54b9))
- deriver inventory: distinct gguf artifacts sharing a quant token stay separate ([81beaec](https://github.com/noonghunna/club-3090/commit/81beaec132b02e2532714944fb6e3a415e392f3d))
- ① Bring: staged artifact-first funnel (design §2b, F1-3) ([2da7d92](https://github.com/noonghunna/club-3090/commit/2da7d928e11d9306dc4a11274e82c5122c38a084))
- deriver: artifact inventory — bring-funnel stage-1 INSPECT (F1-1) ([a2f6165](https://github.com/noonghunna/club-3090/commit/a2f616521d015b29d71272eef66abf4844f01561))
- baselines: quality_env harness provenance on quality rows (friction #8) ([48238e4](https://github.com/noonghunna/club-3090/commit/48238e4cbbe85b2ef2e2ff8cc335a8de9136c23b))
- ④ Measure: sibling-class bar fallback for NEW models (T2 friction #9) ([213d803](https://github.com/noonghunna/club-3090/commit/213d803178c441189828c0637de5d3c4edb85740))
- catalog-baseline --from-bundle: ingest volunteer bundles (slice 3b) ([3970549](https://github.com/noonghunna/club-3090/commit/3970549ff7c7086f5cc32d49aa6e29bf1a47cb4b))
- Baselines slice 3a: cross-rig submissions schema (slug × rig-class) + tier ([3841582](https://github.com/noonghunna/club-3090/commit/3841582728bfb62946195694d2e7beeef45d6ef6))
- fp8w on Blackwell: auto-disable DeepGEMM + --force the arch-ab arm ([deb58a5](https://github.com/noonghunna/club-3090/commit/deb58a5f55acf538b60216bf42ccb9ae9756cf93))
- Phase 2: inject GPU_MEMORY_UTILIZATION floor for unified-memory cards ([47b43f9](https://github.com/noonghunna/club-3090/commit/47b43f9a3a3d98c2f8caeef8044f458603b252d2))
- Phase 2: validation-grade concurrency-probe (per-stream TPS, VALIDATE, SWEEP) ([4667330](https://github.com/noonghunna/club-3090/commit/4667330425042b30c02be4996418dd8bd1abeeca))
- Phase 2: PRO 6000 + DGX Spark envelopes, fix Blackwell detector ([e4b15fa](https://github.com/noonghunna/club-3090/commit/e4b15fa67b70bae73c3d6cc00d2e71b2574c4240))
- Phase 2: heterogeneous rigs clamp the envelope to the smallest-VRAM card ([19df532](https://github.com/noonghunna/club-3090/commit/19df532441d8092a126644db13f821d283a9b3f4))
- Phase 2: seed computed 5090 concurrency envelopes from kv-calc ([babf1aa](https://github.com/noonghunna/club-3090/commit/babf1aa69c1a60d2ad8ea186626c12dd50800e60))
- concurrency-probe: success = tokens generated, not non-empty content ([dcf10b6](https://github.com/noonghunna/club-3090/commit/dcf10b6cdcc89c2c054c63e1e870fcca19e061a5))
- Phase 2 (concurrency-only): memory-envelope MAX_NUM_SEQS injection + probe ([65c150d](https://github.com/noonghunna/club-3090/commit/65c150d562b446116a7c1072772b68e9898553f5))
- Gate nvfp4 KV to datacenter Blackwell only (sm_100/103) — found on #571 ([6f674fa](https://github.com/noonghunna/club-3090/commit/6f674fa2ce6a9b8e2a6eb342cd823cdbb60dac7d))
- p2p verdict: point WARN/INFO at docs/PCIE_P2P.md; doc catches up with the automated verdict ([b0c8933](https://github.com/noonghunna/club-3090/commit/b0c8933800ab4e951793d10164bee8db3ed3ae1b))
- Interconnect verdict: warn when P2P hardware sits idle (#488 matrix) ([218a0a9](https://github.com/noonghunna/club-3090/commit/218a0a9a92a809c0fde20cc4f8e0d1bfb3896266))
- Docs: PHB-arm anomaly corroborated board-specific (#488, chriskerley datapoint) ([e8a8e78](https://github.com/noonghunna/club-3090/commit/e8a8e7886e404fe56e30f2d4c868c397d70a8ddf))
- Docs: syangsao water-cooled byteshape cross-rig row (#445) ([afe56e3](https://github.com/noonghunna/club-3090/commit/afe56e35a5dc52c72e876e514b39899f321a8a50))
- Un-track A1's compiled torch cache — it crashed Blackwell boots ([717cb43](https://github.com/noonghunna/club-3090/commit/717cb431a91fe68084cbd0498d3fc3d60220c1c7))
- Docs: first Blackwell A1 row (#567) + sumo quality (#552) + sm_120 FP8 tracking ([6b7001a](https://github.com/noonghunna/club-3090/commit/6b7001aae61a2a1a7418fb1f9ffa13c76f213dcb))
- STRESS_FAST mode + honest dual-rig VRAM margins (dogfood findings) ([2790a7a](https://github.com/noonghunna/club-3090/commit/2790a7adcb73725ddc93a4e3fcf823431ac31b75))
- arch-ab: refuse the e4m3 arm below sm_8.9 (found dogfooding on sm_86) ([2477f53](https://github.com/noonghunna/club-3090/commit/2477f53e2f36838a8fe2e55c5509372d1217df3e))
- arch-ab: rig report gains the kv-calc calibration matrix ([47a9dac](https://github.com/noonghunna/club-3090/commit/47a9dacc1c7ec44d7b563069a4a26050b35aa8b0))
- arch-ab: include the redacted rig triage report in the bundle ([a98a246](https://github.com/noonghunna/club-3090/commit/a98a2468bfc1ebe67d141b09b847941cd7d02a59))
- Add arch-ab.sh: cross-rig KV-dtype A/B runner for #246 (lean tier) ([b569b62](https://github.com/noonghunna/club-3090/commit/b569b62d894d4909f4fc5319da20d038cdfd7846))
- Launcher arch-aware KV dtype injection for pilot slugs (#246 Phase 1) ([e8bcfd8](https://github.com/noonghunna/club-3090/commit/e8bcfd8da13bfa260577f243b1d165a81f1c9422))
- Re-gate beellama/gemma-dflash on the official pin; fix rebench-full n=3 ([5ea64bc](https://github.com/noonghunna/club-3090/commit/5ea64bc5393b724c0a33a7cb92b4bed9d3b605d5))
- Seed baselines wave-2: 5 rows + A1 decode-pair fix + gap dispositions ([a627efa](https://github.com/noonghunna/club-3090/commit/a627efa470ba1f23709c1b20a32c9479a6ae72ac))
- quality/baselines: rescore-materialization practice — artifacts carry the accepted truth ([d19d00b](https://github.com/noonghunna/club-3090/commit/d19d00b9d379f9d47e6f7c43e83c6e466f39fbce))
- catalog-baselines slice 2c: canonical two-depth prefill/TTFT probe + anchor calibration ([34b31c0](https://github.com/noonghunna/club-3090/commit/34b31c0aa4394c223139eeaa08a49410acc0c524))
- catalog-baselines slice 2b: c3 'yours vs the bar' overlay + bar provenance/staleness detail ([c6f56e0](https://github.com/noonghunna/club-3090/commit/c6f56e0c884629c1156f899a2482d830bb940a4d))
- catalog-baselines slice 2a: induction tool + rebench auto-record + completion prompt ([1d97445](https://github.com/noonghunna/club-3090/commit/1d974459c934b867c5c9dbc79dda3cdeb50962bc))
- catalog-baselines slice 1: baselines.yml + registry-emit join + guards; catalog drops the BENCHMARKS scrape ([75b2955](https://github.com/noonghunna/club-3090/commit/75b29556c18ef62cf624244e57c1eee19130c3e6))
- beellama docs: sm_120 root cause + Anbeeld#85 ask + verified self-build recipe ([c2c06e4](https://github.com/noonghunna/club-3090/commit/c2c06e47a7610b6cbcf295298ef54273d929a852))
- BENCHMARKS: Agents-A1 cross-rig row — @sumo-dandan #552 (x4 OCuLink eGPU, 250W) ([1c0ea8f](https://github.com/noonghunna/club-3090/commit/1c0ea8fcb6635e455c268ebfac920bd3bab56cb9))
- agents-a1: hardware-metadata header + Blackwell caveat (#548 follow-up) ([ff96f89](https://github.com/noonghunna/club-3090/commit/ff96f895066862fa0e1a547148cb21ac8d094f9e))
- c3/gpu-mode: preview-clip fix + scene-boundary hardening (F2+F5, T1-lite tail) ([b00b5a0](https://github.com/noonghunna/club-3090/commit/b00b5a0955edfd0372bfb1b878fa8e03423d540f))
- c3/tui-core: [Y]-copy the visible live-log tail + pane-specific placeholders (F4+F8) ([da11b4c](https://github.com/noonghunna/club-3090/commit/da11b4cf5671cd51001c447e1ef4920fbfc8d765))
- estate_cli: probe per-instance liveness so a leftover plan can't fake conflicts (F7) ([a939fb1](https://github.com/noonghunna/club-3090/commit/a939fb1831d34372a535b59fb277cd93ea33af28))
- c3: keep the catalog's money columns on-screen at 120-140 cols (F6) ([f163dca](https://github.com/noonghunna/club-3090/commit/f163dca673a9603bf9fd5d2c9191f1def8543709))
- c3: Evidence pane doubles as the live gate-run observer (F10 MVP) ([a6ff86f](https://github.com/noonghunna/club-3090/commit/a6ff86febac4484f8e7e268ed8741a6f9aea8df9))
- c3/detect: grade slug matches so shape guesses never masquerade as identity (F9) ([4390340](https://github.com/noonghunna/club-3090/commit/43903400408247551d0baa9e55abef95ab455434))
- c3+switch: show/copy the serving API URL; fast-flip booting→ready (F3/F3b) ([d3836ec](https://github.com/noonghunna/club-3090/commit/d3836ecd8728225684dc8f6226a772ff040c5ebc))
- Promote Agents-A1 to the catalog: vllm/agents-a1-dual (production w/ caveats) ([6926dfd](https://github.com/noonghunna/club-3090/commit/6926dfde48cf0ade07d041af0473cda99b0c22e1))
- deriver: resolve bit-width from compressed-tensors config_groups ([15a4e75](https://github.com/noonghunna/club-3090/commit/15a4e75180c56f174ac1399d35382a89b4016a20))



[Pin: `git checkout v0.10.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.10.1...v0.10.2)
## v0.10.1 — 2026-07-02


### ✨ Features

- feat(gemma): v0.24.0 overlay-free 31b dual (cyankiwi, MTP-off) ([2535bb9](https://github.com/noonghunna/club-3090/commit/2535bb9a3d0194f48e1369f0970ed22c1d29daf5))


### 🐛 Bug fixes

- fix(studio): derive + pin COMFYUI_OUTPUT_DIR from COMFYUI_ROOT (#510 render-mount) (#534) ([#534](https://github.com/noonghunna/club-3090/pull/534) by @noonghunna)
- fix(studio): pin COMFYUI_ROOT to .env so ComfyUI mounts the models tree (#510, #530) (#531) ([#531](https://github.com/noonghunna/club-3090/pull/531) by @noonghunna)
- fix(studio): pull HiDream + Chroma weights in the ai-studio roster (#510) (#529) ([#529](https://github.com/noonghunna/club-3090/pull/529) by @noonghunna)
- fix(quality-test): preflight sandbox images + document the build step (#492) (#494) ([#494](https://github.com/noonghunna/club-3090/pull/494) by @noonghunna)
- fix(ai-studio): derive ComfyUI paths from MODEL_DIR + make gpu-mode portable (#493) ([#493](https://github.com/noonghunna/club-3090/pull/493) by @noonghunna)


### 📝 Documentation

- docs(quant): add QUANTIZATION §4b tier trade-space ([8d4a6ec](https://github.com/noonghunna/club-3090/commit/8d4a6ecc11953d693c82375f6b46c44a2ec7c676))
- docs(gemma-31b): reflect the v0.24.0 bf16 consolidation ([f7214fb](https://github.com/noonghunna/club-3090/commit/f7214fb4d354445942d8ca79a9cd697f01543865))
- docs(ai-studio): add design rationale + 3 complements from the production-agent design ([81181fc](https://github.com/noonghunna/club-3090/commit/81181fc4fa513706fedab0b3974bf1288dae7780))
- docs(ai-studio): explain storyboard continuity + add a troubleshooting section ([f28dde4](https://github.com/noonghunna/club-3090/commit/f28dde4167f821a2cfca0125387c9a90a709b4e4))
- docs(ai-studio): rewrite director flow as behavioral + add Character Bible / continuity / research ([01cb15b](https://github.com/noonghunna/club-3090/commit/01cb15b17e9766659f0c56d72ccc3be12f1dd7bd))
- docs(ai-studio): flag Production Director as WIP / not production-ready ([b494b50](https://github.com/noonghunna/club-3090/commit/b494b509c3ee4fac7b2517db1fb6cae3f50dc7f1))
- docs(ai-studio): add "Current challenges / known limitations" to agents doc ([a517324](https://github.com/noonghunna/club-3090/commit/a517324a261f01bbbac0817bba5757cf94c34f58))
- docs(ai-studio): add agents-architecture.md (director decision flow) ([38487e5](https://github.com/noonghunna/club-3090/commit/38487e5c410990b777af96a8d258604e613fb421))
- docs: correct --no-thinking help — four packs default thinking-on ([fa66758](https://github.com/noonghunna/club-3090/commit/fa66758b94120d4592072ef9ef38ce53b7015375))
- Document LMCache RAM gate formula (L1 + 28) in compose caveat ([c4bd455](https://github.com/noonghunna/club-3090/commit/c4bd45581c95c40b916f5299c551975ed423b098))


### 🔧 Pin bumps + upstream

- Bump vllm-stable v0.22.0 → v0.24.0 (overlay-free; marlin-pad native) (#533) ([#533](https://github.com/noonghunna/club-3090/pull/533) by @noonghunna)


### 🛠️ Scripts + tooling

- setup-ai-studio.sh: make the "sign up then install the pipe" step unmissable (#510) (#527) ([#527](https://github.com/noonghunna/club-3090/pull/527) by @noonghunna)
- report.sh: add --studio flag (AI Studio / ComfyUI container log tails) (#526) ([#526](https://github.com/noonghunna/club-3090/pull/526) by @noonghunna)


### 🧹 Other

- serve: neutral primary model name (qwen3.6-27b / gemma-4-31b), keep -autoround alias ([7e9f5cb](https://github.com/noonghunna/club-3090/commit/7e9f5cb9302b117f8abbf7c135b9654aa992ba86))
- patches: de-register vllm-marlin-pad (merged upstream, native in v0.24.0) ([ae4d1fc](https://github.com/noonghunna/club-3090/commit/ae4d1fcad6621a8b61a30e8e2e4bb970e6ba35f6))
- c3: hide deprecated slugs in catalog by default ([h] toggles) ([8b43b48](https://github.com/noonghunna/club-3090/commit/8b43b485f9b3b53da81871b15efb15e265dfe7c4))
- hygiene(qwen composes): align stale Engine-profile headers vllm-nightly-clean -> vllm-stable ([126e5c5](https://github.com/noonghunna/club-3090/commit/126e5c5afbbe47c8d6f141745cb1d20f68f47a6a))
- bump(diffusiongemma): :gemma branch digest -> stock vLLM v0.24.0 ([68c6ea8](https://github.com/noonghunna/club-3090/commit/68c6ea80fb102730c28c7bcfdafe27e2e269e63b))
- consolidate(gemma-31b): single bf16 dual slug on v0.24.0, retire v0.22.0 composes ([6cfcbc6](https://github.com/noonghunna/club-3090/commit/6cfcbc6bc07dfbca06b1b77ca97e7bb5058316cf))
- fold(gemma-12b): dual-bf16 onto vllm-stable v0.24.0, MTP-off ([dea4579](https://github.com/noonghunna/club-3090/commit/dea457968ee1662ed0519837d6d3969ca6093cc6))
- fold(gemma-26b): MTP-off on v0.24.0 dual (Gemma-4 MTP×tools broken) ([93b1642](https://github.com/noonghunna/club-3090/commit/93b1642ada4a17c1e9c3eb5106ec52aeaf31803c))
- BENCHMARKS: W8A8 row is an experimental data point, not a shipped slug ([852b561](https://github.com/noonghunna/club-3090/commit/852b5610119fbe9dc5a6d8ad85f345a93c47b1d1))
- BENCHMARKS: add v0.24.0 dual-max FP8 + W8A8 rows (8-bit decode vs prefill corners) ([1f4028e](https://github.com/noonghunna/club-3090/commit/1f4028eaffd73914f273eafc898291ea1b1b35b7))
- studio(tts): chmod 0644 the TTS + narrate outputs so the host can read them (#501) ([#501](https://github.com/noonghunna/club-3090/pull/501) by @noonghunna)
- Fix #512: portable LAN-IP detection + persist to .env (CachyOS / GNU inetutils) (#525) ([#525](https://github.com/noonghunna/club-3090/pull/525) by @noonghunna)
- Director: make the LLM the intent driver, demote keyword detection to a bare fallback (#524) ([#524](https://github.com/noonghunna/club-3090/pull/524) by @noonghunna)
- Director: web research for documentaries (SearXNG-grounded facts) + honesty fix (#523) ([#523](https://github.com/noonghunna/club-3090/pull/523) by @noonghunna)
- Director Batch 3: semantic plan critic before render (Codex F5/F6/F7) (#522) ([#522](https://github.com/noonghunna/club-3090/pull/522) by @noonghunna)
- Director Batch 2: structured LLM intent controller (natural multi-turn conversation) (#521) ([#521](https://github.com/noonghunna/club-3090/pull/521) by @noonghunna)
- Director Batch 1: creation-question gate, pinned-lane capabilities, sizing + valve fixes (#520) ([#520](https://github.com/noonghunna/club-3090/pull/520) by @noonghunna)
- Planner: detect documentary vs narrative format, suppress invented protagonist (#519) ([#519](https://github.com/noonghunna/club-3090/pull/519) by @noonghunna)
- Production assemble: fix sub-frame cut xfade collapsing multi-shot films (#514) ([#514](https://github.com/noonghunna/club-3090/pull/514) by @noonghunna)
- Production planner: scale director token budget by shot count (#513) ([#513](https://github.com/noonghunna/club-3090/pull/513) by @noonghunna)
- Production: wire LTX-2.3 / Sulphur / 10Eros video lanes into the executor (#511) ([#511](https://github.com/noonghunna/club-3090/pull/511) by @noonghunna)
- Production lane: conversational director + persona in AGENTS.md (#509) ([#509](https://github.com/noonghunna/club-3090/pull/509) by @noonghunna)
- Production lane: qualify (size + propose) → confirm → build (#508) ([#508](https://github.com/noonghunna/club-3090/pull/508) by @noonghunna)
- Fix: Production lane chit-chat gate — don't render a film from 'hello' (#507) ([#507](https://github.com/noonghunna/club-3090/pull/507) by @noonghunna)
- Studio setup: zero-config defaults — portable MODEL_DIR + fail-fast + shared LAN-IP (#506) ([#506](https://github.com/noonghunna/club-3090/pull/506) by @noonghunna)
- Studio setup: de-rig standalone scripts — fix #503 model path + #504 LAN IP (#505) ([#505](https://github.com/noonghunna/club-3090/pull/505) by @noonghunna)
- Studio Production: stack + OWUI lane + keyframe tiers + Character Bible (Tier A) (#502) ([#502](https://github.com/noonghunna/club-3090/pull/502) by @noonghunna)
- Studio Production Agent v0b-core + v0b-images (#497, #499) ([6ee5e32](https://github.com/noonghunna/club-3090/commit/6ee5e32baeb8e5ea4ff328b929150794e3293c8e))
- Studio Production Agent v0a — executor spike (offline + live PASS) (#496) ([#496](https://github.com/noonghunna/club-3090/pull/496) by @noonghunna)
- BENCHMARKS: fold @guybrush01 dual-5090 8-pack quality onto cross-rig row ([2886de4](https://github.com/noonghunna/club-3090/commit/2886de4687285b7634c23b8bb9619993e82cdf77))
- Add model-scope dropdown + group-by-model to c3 Catalog (#495) ([#495](https://github.com/noonghunna/club-3090/pull/495) by @noonghunna)



[Pin: `git checkout v0.10.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.10.0...v0.10.1)
## v0.10.0 — 2026-06-26


### ⚠️ Cliffs, gotchas, regressions

- c3 Phase R / R3b-1 fixups: temp unlink-on-decline + lane-native [v] regression test ([4ec2b2b](https://github.com/noonghunna/club-3090/commit/4ec2b2b6341fe85ae1eff652692a9ac49f4039b6))


### ✨ Features

- feat(lmcache): add NVLink auto-detection to dual-lmcache compose ([ea833ad](https://github.com/noonghunna/club-3090/commit/ea833ad134c98ef38152fd30ff93e0cc024bcd71))
- feat(vibethinker-3b): add llamacpp/vibethinker-3b-single (Q8, incubating) ([d3cacfa](https://github.com/noonghunna/club-3090/commit/d3cacfad0c1155066c09893b6ab2939ecb4ba6e2))
- feat(catalog): add 🐣 Incubating status tier + VibeThinker-3B (incubating) ([35a6965](https://github.com/noonghunna/club-3090/commit/35a69650fed92376d8f3d2bca920fdd034f2448d))
- feat(qwen3.6-27b): add beellama/carnice-v2-dual-q8-mtp dual compose (#403) ([186ab9b](https://github.com/noonghunna/club-3090/commit/186ab9b2b6155936ef3d7ee365f00cae253710d6))


### 🎯 New models + serving paths

- Add gemma12b single-card gpu-mode scene + litellm route (#469) ([#469](https://github.com/noonghunna/club-3090/pull/469) by @noonghunna)
- Add guard test: conditional compose entrypoints must $$-escape runtime bash ([1b87ebe](https://github.com/noonghunna/club-3090/commit/1b87ebe05e760fdb6c027341ec7210ef827c209b))
- Add llamacpp/qwen27b-pi-reasoning-single (Qwen3.6-27B Pi-style coding agent, mainline llama.cpp + MTP) (#425) ([#425](https://github.com/noonghunna/club-3090/pull/425) by @noonghunna)
- Add opt-in LMCache KV-offload compose (vllm/qwen-27b-dual-lmcache, incubating) (#421) ([#421](https://github.com/noonghunna/club-3090/pull/421) by @noonghunna)


### 🐛 Bug fixes

- fix(lmcache): forward env tuning knobs ([c90e4f2](https://github.com/noonghunna/club-3090/commit/c90e4f2e18ddd455576080ff6ebba8a195a4b6ad))
- fix(nvlink): strip only expandable_segments on custom-AR path ([f5d5dca](https://github.com/noonghunna/club-3090/commit/f5d5dca09a4b907b9c5aafb611c1bb090af11bc3))


### 📝 Documentation

- docs: add PCIE_P2P.md — PCIe topology & enabling P2P (no NVLink) ([df419c9](https://github.com/noonghunna/club-3090/commit/df419c9bd7f4d518ed8ef4fc9199863c50201dfd))
- README: add a getting-started subsection for the c3 TUI ([069ac27](https://github.com/noonghunna/club-3090/commit/069ac27256b0e1f5027a071d139add8536139d1e))
- docs(lmcache): fold cross-rig findings — warm-L2 compute-bound + aborted-prefill caveat ([7b0c4d4](https://github.com/noonghunna/club-3090/commit/7b0c4d4abc12eda7e7db28fa63fc520856b4bdf2))
- docs(c3): first-run Settings step (Model Dir + HF token) + S keybinding ([50bed70](https://github.com/noonghunna/club-3090/commit/50bed7047633df08ea29b5ddc5ca4e061e95bfad))
- docs(ai-studio): Krea 2 is a real image lane (was "dropped") ([7daef3e](https://github.com/noonghunna/club-3090/commit/7daef3ec1ec5d07777416f379da9e762d0aa0175))
- docs: note the image-lane quality ceiling + optional HQ upgrade path ([852820d](https://github.com/noonghunna/club-3090/commit/852820d2c3631e5053c4b45a22a12da81eec723e))
- docs: AI Studio requirements + Wan tuning + director placement ([11984d1](https://github.com/noonghunna/club-3090/commit/11984d19dac66d0222d0aa66f4bdbf462808fff7))
- docs: Z-Image + Wan2.2 lanes (11 lanes); Krea2 dropped (cloud-only) ([5c2ed40](https://github.com/noonghunna/club-3090/commit/5c2ed400d25b40f7ee653e06594c7b606dddf1ef))
- docs: ai-studio consolidation pass (one scene, lanes inside it) ([813ddf9](https://github.com/noonghunna/club-3090/commit/813ddf94d8a22648fee9ccc8cd7cf56a4de25ac4))
- docs(upstream): add ParserEngine tracker rows (#45413, #45588) ([0596283](https://github.com/noonghunna/club-3090/commit/05962838cfeb37436875c43eebb84bb65abd82c4))
- docs(upstream): clarify #40812 is merged-but-insufficient; point at #43923 ([611587d](https://github.com/noonghunna/club-3090/commit/611587dff3912095097af01d5d5a91ca5bcf3b8f))
- docs: mark transformers>=5.8.0 / gemma4_assistant upstream row resolved (#453) ([#453](https://github.com/noonghunna/club-3090/pull/453) by @steamEngineer)
- docs: fix vLLM upstream table render (drop stray blank line) (#452) ([#452](https://github.com/noonghunna/club-3090/pull/452) by @steamEngineer)
- docs(vibethinker-3b): add measured one-shot-coding scores (HE+ 97%, LCB 83%) ([8b3aa13](https://github.com/noonghunna/club-3090/commit/8b3aa13f54b1780b60f1d053512b65735b9efaa8))
- docs: add ANNOUNCEMENT_TEMPLATE.md (Announcements-post skeleton) ([a728832](https://github.com/noonghunna/club-3090/commit/a728832f606631ef0c8e9c17a13cbf77d12c411b))


### 🛠️ Scripts + tooling

- report.sh: surface P2P engagement as a labeled field (#491) ([#491](https://github.com/noonghunna/club-3090/pull/491) by @noonghunna)
- setup.sh: let WEIGHT_KEY bypass the friendly model-name dispatch ([f9d8f8d](https://github.com/noonghunna/club-3090/commit/f9d8f8d485d1e94686b4a4f7dd6a9b2ffc97d1ca))
- weights.py: add `list --json` (download-state source for c3) ([1730e04](https://github.com/noonghunna/club-3090/commit/1730e0405b96da3aa09ac317b5c4db56f5ea997c))


### 🧹 Other

- BENCHMARKS: add @oven1231231234 dual-3090 NVLink-vs-PHB A/B (PCIe 3.0 x16) ([4032645](https://github.com/noonghunna/club-3090/commit/4032645ee45c31e9a37b3164e7ae208294903bf8))
- Standardize 27b served-model-name → qwen3.6-27b-autoround (#490) ([#490](https://github.com/noonghunna/club-3090/pull/490) by @noonghunna)
- gpu-mode: align power-cap default 230W -> 250W (completes #483) (#489) ([#489](https://github.com/noonghunna/club-3090/pull/489) by @noonghunna)
- Add nvidia-power-cap.service for boot-time GPU power cap (#483) (#485) ([#485](https://github.com/noonghunna/club-3090/pull/485) by @alexpolo1)
- BENCHMARKS: add Ornith-1.0 section (9B + 35B rows) ([c9f651e](https://github.com/noonghunna/club-3090/commit/c9f651ecffe0af72e91fb1e11722df2bd1d052fe))
- Add Ornith-1.0-35B experimental slug (ik-llama/ornith35b-dual) (#479) ([#479](https://github.com/noonghunna/club-3090/pull/479) by @noonghunna)
- BENCHMARKS: add @Whamp 4× 3090 TP=4 multi4 rows (#446) ([291fa74](https://github.com/noonghunna/club-3090/commit/291fa740ffce58a450795ca57ffadcadaa76363c))
- BENCHMARKS: add @guybrush01 dual-5090 cross-rig row (Qwen3.6-27B, first Blackwell) ([2c686e9](https://github.com/noonghunna/club-3090/commit/2c686e96b6484f05f913eca6b2cb5ca61fb92395))
- Add Ornith-1.0-9B experimental slug (ik-llama/ornith9b-single) (#477) ([#477](https://github.com/noonghunna/club-3090/pull/477) by @noonghunna)
- c3: adaptive estate poll — fast GPU, regime-gated docker (burst/steady/idle) (#476) ([#476](https://github.com/noonghunna/club-3090/pull/476) by @noonghunna)
- Director placement lever: CPU / GPU0 / GPU1 (c3 Settings) (#473) ([#473](https://github.com/noonghunna/club-3090/pull/473) by @noonghunna)
- Wire SearXNG web search + Qdrant vector DB into Open WebUI (#472) ([#472](https://github.com/noonghunna/club-3090/pull/472) by @noonghunna)
- Lazy-load step-voice + scene-wire it into ai-studio (#471) ([#471](https://github.com/noonghunna/club-3090/pull/471) by @noonghunna)
- Make the OWUI model picker scene-accurate (studio lanes + LLMs) (#470) ([#470](https://github.com/noonghunna/club-3090/pull/470) by @noonghunna)
- gpu-mode: rename model scenes to qwen27b / qwen35b-a3b / gemma-31b ([33a1f71](https://github.com/noonghunna/club-3090/commit/33a1f71c8198b54cfe22af8504893085cc005526))
- gpu-mode: add the 35b-a3b scene (parity with 27b/gemma/deckard) ([9f1f3a9](https://github.com/noonghunna/club-3090/commit/9f1f3a9e37a2b1a907f73b596573b8668293593a))
- gpu-mode: fix `gpu-mode gemma` (undefined fn aborted before start) + litellm port ([2b17aa5](https://github.com/noonghunna/club-3090/commit/2b17aa5070d4040a4a2aa8d86fb543d9d3fed33a))
- c3: distinguish "booting" from "API not reachable" in Doctor (all engines) ([1ce5a5f](https://github.com/noonghunna/club-3090/commit/1ce5a5f717f303ec9b73f0d5ad958085fbe8e64c))
- owui: wire LiteLLM gateway (:4000) as a chat connection ([f5ec5c3](https://github.com/noonghunna/club-3090/commit/f5ec5c3201ebad2e6e6575df3ce91dec903a6144))
- c3: scene-preview box auto-grows to fit all services (not a cap) ([9459536](https://github.com/noonghunna/club-3090/commit/94595368d215983df4a3bfe88a785292a85c7458))
- c3: cap scene-preview services with "+N more" (ai-studio truncation) ([9299e6f](https://github.com/noonghunna/club-3090/commit/9299e6fc1447a8ea36fee357e697049642c0739c))
- serve-cockpit: declare PyYAML dependency (fixes c3 diagnose-estate crash) ([0cc9d9c](https://github.com/noonghunna/club-3090/commit/0cc9d9c5c4cbf64c5ca098c695178d2bd715149e))
- ai-studio: wire the Krea 2 Turbo image lane (validated on v0.26.0) ([978052a](https://github.com/noonghunna/club-3090/commit/978052abfc6768647d52a5588f23eba7054d8113))
- comfyui entrypoint: fix dubious-ownership blocking the pin checkout ([e738c7c](https://github.com/noonghunna/club-3090/commit/e738c7c59b24e0031132e712fd9c6c322436447a))
- Bump ComfyUI pin to v0.26.0 + queue Krea 2 download ([2693d93](https://github.com/noonghunna/club-3090/commit/2693d937f8bbf1d26ccca654d6ff93d188383ff5))
- detect_nvlink: auto-enable PCIe P2P when nvidia-smi reports it OK ([446c7d9](https://github.com/noonghunna/club-3090/commit/446c7d97428f80587a1e70cf887d7cc5f785c676))
- studio: one-command setup-ai-studio.sh + auto-install the OWUI pipe ([aad1e69](https://github.com/noonghunna/club-3090/commit/aad1e69d0989dccf1381394b57588acac9675880))
- c3: make fresh-clone install work + rewrite stale README + repo pointer ([37c680d](https://github.com/noonghunna/club-3090/commit/37c680d5d28f68eed6d4f7bcee7ac0a5fd9b7c80))
- studio: Wan2.2 full parity — recipe fix, 720p valve, i2v, long-clip chaining ([0ff83b8](https://github.com/noonghunna/club-3090/commit/0ff83b8fae0cda90ccebf745d8531ac462f86644))
- studio: download scripts + manifest rows for Z-Image + Wan2.2 ([5fb8fa1](https://github.com/noonghunna/club-3090/commit/5fb8fa1c7f0930c97da411af21b6fea2ea24d439))
- studio: add Z-Image + Wan2.2 uncensored lanes; unify OWUI lane naming ([9b16ef9](https://github.com/noonghunna/club-3090/commit/9b16ef919c6efac4eeaa01060897307c6df36bf3))
- cockpit: ai-studio missing-models modal + video⊕voice GPU guard ([75dbc0a](https://github.com/noonghunna/club-3090/commit/75dbc0a8f52ae6861f863eee93bae0d1287ee2c2))
- studio: add the 10Eros uncensored video lane (A/B vs Sulphur) ([a4230b3](https://github.com/noonghunna/club-3090/commit/a4230b3861746d9a40e72331121b16b610e7049d))
- studio: consolidate image/video into one `ai-studio` gpu-mode scene ([3fc2685](https://github.com/noonghunna/club-3090/commit/3fc26857f200d692effd189fd2c490a48ef275e2))
- cockpit: give report/full-report/cap-sweep their own Doctor cards ([ef8cba8](https://github.com/noonghunna/club-3090/commit/ef8cba83b12ba0322eceb9f4ca5f76793878b26a))
- studio: preflight the models before starting (gpu-mode + cockpit) ([757c1da](https://github.com/noonghunna/club-3090/commit/757c1daba3b4c8223cc9b4687b4637ed5cab1804))
- studio: fetch the director / Kokoro / Step-Audio models for a fresh install ([cece4ec](https://github.com/noonghunna/club-3090/commit/cece4ec4fbb22d3c4e960677ff515f2c50ed3114))
- cockpit/gpu-mode: comfyui engine label, drop power-cap strip + solo scene, list studio sidecars ([cae021d](https://github.com/noonghunna/club-3090/commit/cae021d6ead9e38c59376b95d3ec8cf4a6cee6c5))
- cockpit: show engine + port for comfyui/qdrant (port-range + non-engine ports) ([ee954e1](https://github.com/noonghunna/club-3090/commit/ee954e140495688737517b7cd50558267a6476c4))
- cockpit: guide studio setup when comfyui-local image is missing ([016bf36](https://github.com/noonghunna/club-3090/commit/016bf36fd50982bfc6bd63cc06f950e011dd7016))
- comfyui: parameterize host paths for portability (${COMFYUI_ROOT} / ${MODEL_DIR}) ([ac31c7e](https://github.com/noonghunna/club-3090/commit/ac31c7e91f08489c56ed112052459a9a91c125f7))
- cockpit: fix per-service stop/start to target the real container + project ([c52ab09](https://github.com/noonghunna/club-3090/commit/c52ab09b4885d51f48519ce6d9e696e7da26ccae))
- stack: remove retired ollama service entirely ([9b73a4c](https://github.com/noonghunna/club-3090/commit/9b73a4ccfd652c2bab2330ca83b62b9c39f717aa))
- cockpit: Containers shows service status/engine/port + start; de-dup Orchestration ([727d90b](https://github.com/noonghunna/club-3090/commit/727d90b06fc0896cdcebca55aa02b4a0541d4cb2))
- cockpit: live status bullets on Orchestration services (read-only) ([1b4e2af](https://github.com/noonghunna/club-3090/commit/1b4e2af4bcf1de7467742e96a6886d26ed2a2148))
- cockpit: cluster Orchestration scenes by group (models → studio → ops) ([0b58a48](https://github.com/noonghunna/club-3090/commit/0b58a48e93abecb7fe53b5e2aa19d0ce9bdbfbb3))
- gpu-mode: collapse the gemma scenes to just 'gemma' ([7bca67c](https://github.com/noonghunna/club-3090/commit/7bca67cbde6fb5c8b2b4d6f43837e852bce43d31))
- gpu-mode scenes: regroup (serving→models), drop bigmodel + diffusiongemma ([5fb2252](https://github.com/noonghunna/club-3090/commit/5fb22527c2e8cd38ee6f3df2b8c9f466a2734c9a))
- c3 Orchestration scenes: footer-only confirm, clearer override, real 'off' ([0896bd9](https://github.com/noonghunna/club-3090/commit/0896bd9721373ea5db9e67e81de155b682bad082))
- c3 Orchestration: power-cap menu, remove prune, move cap-sweep to Doctor ([38227ce](https://github.com/noonghunna/club-3090/commit/38227cea93d158acbbb0ddc2ea0af5416440ff0f))
- c3: unify MODEL_DIR convention between the cockpit and setup.sh ([f03b514](https://github.com/noonghunna/club-3090/commit/f03b5146646d5c8018905fde5087dfdbdcd5a451))
- c3 Download: ignore backup cruft (*.bak/*.old/~) in the progress byte-count ([acacfda](https://github.com/noonghunna/club-3090/commit/acacfdaaf1fbfb7e53d3a1cab6105461c92efe12))
- c3 Download: live progress moves + state survives a catalog refresh ([32fadef](https://github.com/noonghunna/club-3090/commit/32fadef1925e078be3c34a28234ae36a1176875a))
- c3 Download: registry-driven companion artifacts (DFlash draft / mmproj) ([639525b](https://github.com/noonghunna/club-3090/commit/639525bd85ade48efbf1e7390e84de6c046db3d4))
- c3 Settings: show [S] in the footer + honor MODEL_DIR / HF_TOKEN env vars ([2aae1d0](https://github.com/noonghunna/club-3090/commit/2aae1d0fcce9068dcfdf84906a6bcba8422c72b0))
- c3 Download UX: [S] Settings (model dir + HF token) + not-set banner ([340896c](https://github.com/noonghunna/club-3090/commit/340896c574a4e89d3a03d4d024c1262a7a895357))
- c3 Download UX: Download-vs-Start pop-up, listing glyph, download worker ([8947d59](https://github.com/noonghunna/club-3090/commit/8947d597df5f638b1309de3a88e6cea13e3d3982))
- profiles: wire hf_repo for 5 verified weight variants ([eb81c5f](https://github.com/noonghunna/club-3090/commit/eb81c5f0af750f176b4da313442081e1301991a7))
- c3 Download UX (service): download plan + progress + disk-fit ([a28d3d1](https://github.com/noonghunna/club-3090/commit/a28d3d13b09890f5f393768da4d42aafddb95f49))
- c3 Download UX (data layer): per-slug weights-on-disk state ([e8d99a5](https://github.com/noonghunna/club-3090/commit/e8d99a553c99e9e774db688ef85b4c88e4084c63))
- c3: fix slug-match prefix shadow, idle-service reconcile, hint overflow, copy, experimental Force-Start ([53a570f](https://github.com/noonghunna/club-3090/commit/53a570f3059bedc48932e0b886620d117440462d))
- c3: [Y] copy-to-clipboard + shift+arrow horizontal scroll ([d256a05](https://github.com/noonghunna/club-3090/commit/d256a058e92da1dbb6a021f98a4e229e5c2bfd07))
- c3 Doctor: "is it serving correctly?" — verify / verify-full reads ([d05f132](https://github.com/noonghunna/club-3090/commit/d05f132b0a879b1139203870b4ddc733f494b667))
- c3 serve pop-up: state-aware Stop/Start/warned-Start; drop Fit column ([8ad9a00](https://github.com/noonghunna/club-3090/commit/8ad9a00d21a86022a65905f914a466c85b71a03b))
- c3 Catalog: topology column, multi-word filter; Modes/tab-bar arrow refinements ([ba22ccd](https://github.com/noonghunna/club-3090/commit/ba22ccd4b0f70dd4ec524027a155e7853769ff07))
- c3 cockpit: stopped-drill clear, arrow-navigable Modes, lane no-yank ([303d9b6](https://github.com/noonghunna/club-3090/commit/303d9b6bdef78c6222ca44c98dd9e5d31ad3186c))
- c3 cockpit: arrow-key focus descent (↓ into content, ↑ back to tab bar) ([0232797](https://github.com/noonghunna/club-3090/commit/02327971adfd2818fcbc2ce0633c1c935f43fdf2))
- c3 cockpit: fix keyboard focus/navigation (footer + tab bar) ([6bca4e6](https://github.com/noonghunna/club-3090/commit/6bca4e6f6120af498384dcb37ce8a91845346c54))
- c3 cockpit UX Tier-1: footer/binding hygiene (Codex review) ([982e034](https://github.com/noonghunna/club-3090/commit/982e034ca7d46b9e62ce22be2d8e7647df6a4db8))
- c3 cockpit: merge Run+Operate; Bring & Validate visible by default ([b3b842a](https://github.com/noonghunna/club-3090/commit/b3b842a6127d05977775f497eec41e06db548de7))
- c3 cockpit live-use fixes: table cursor preserve, curated profile dropdown, disk/RAM in the left rail ([ba984ca](https://github.com/noonghunna/club-3090/commit/ba984cadbccf6f2039586203c54aee29db48271d))
- c3 cockpit UX batch 5: estate telemetry — disk/RAM bars, studio-* services, GPU-VRAM attribution ([24b672f](https://github.com/noonghunna/club-3090/commit/24b672f1468b6a7c297df78c200c5f8d07f584c9))
- c3 cockpit UX batch 4b: inline previews + registry-derived profile dropdown ([171058c](https://github.com/noonghunna/club-3090/commit/171058c4471c5069aee579e745d61156f05e405b))
- c3 cockpit UX batch 4a: navigation & discoverability + an unsafe-gate Enter safety fix ([78facde](https://github.com/noonghunna/club-3090/commit/78facdee867f32c5340e3354c1448bd3dc4fdc49))
- c3 cockpit UX batch 3: honesty + serving actions (fit-vs-live-VRAM, real running config, targeted stop) ([bb2c30e](https://github.com/noonghunna/club-3090/commit/bb2c30ebca5528277853051e84472a5558efe363))
- c3 cockpit UX batch 2: perception loop — live surfaces reflect writes + fail honestly ([049ede8](https://github.com/noonghunna/club-3090/commit/049ede882048f45b1196c3bf306e817063676df7))
- c3 cockpit UX batch 1: serving panel, full service list, calm Containers, power/cap on cards ([dfe9004](https://github.com/noonghunna/club-3090/commit/dfe90043b0659d06e61f90dd179e7d5a92659b02))
- c3 Phase R / R4: in-app Contribute door (runtime surface toggle + persistence) ([ca67481](https://github.com/noonghunna/club-3090/commit/ca67481b02bcb4ce8832bf6908e443159d477dd0))
- c3 Phase R / R3b-2: ④ measure-vs-curated-bar + producer full-validation report ([a6df0c2](https://github.com/noonghunna/club-3090/commit/a6df0c2c0fab759cc3d0e17fe7f3c8c6f5c82124))
- c3 Phase R / R3b-1: producer "Bring & Validate" lane — ①–⑤ stages + ② Serve ([2c3c93d](https://github.com/noonghunna/club-3090/commit/2c3c93d9409a3741e617580459daff1e223dbf47))
- c3 Phase R / R3a: surface-gate the producer lane (consumer = Run + Operate) ([ddd70b6](https://github.com/noonghunna/club-3090/commit/ddd70b6c5431f597bc420496b05f2314035efaea))
- c3 Phase R / R2b: consumer share-back — rig report [R] / submit bench [B] / problem [!] ([2a5397a](https://github.com/noonghunna/club-3090/commit/2a5397ace4379ca3078383bd84f8042500567c6f))
- c3 Phase R / R2a: rename Estate → Operate + move Doctor into Operate ([250cd50](https://github.com/noonghunna/club-3090/commit/250cd50a93b8bc090cf62bf62274bd7046ee9c32))
- c3 Phase R / R1: fold Discover + Serve + Benchmarks into one Run mode ([8762442](https://github.com/noonghunna/club-3090/commit/8762442fc56274ecaf5a9ce218bd8a621be001cd))
- c3 Phase R / R0 fixups: surface gate before _ALWAYS_ON + de-flake gate tests ([e706f64](https://github.com/noonghunna/club-3090/commit/e706f6458733dc9a8ffee4df76c639a91147815a))
- c3 Phase R / R0: surface scaffolding (consumer | producer) ([b04093e](https://github.com/noonghunna/club-3090/commit/b04093e3306d61c9df7f519c56d64189e91c5880))
- Fix NVLink boot crash when compose pre-sets expandable_segments ([a4b8bd1](https://github.com/noonghunna/club-3090/commit/a4b8bd1d12b66fc6025b0455fa4fd93a3e96ef70))
- Fix estate GPU visibility overrides (#447) ([#447](https://github.com/noonghunna/club-3090/pull/447) by @Whamp)
- c3: auto-load container drill detail on select + consistent Esc ([1252921](https://github.com/noonghunna/club-3090/commit/12529211cb5e028d228568665539a6d9bd81fe6a))
- c3 catalog: instant first-paint + batched fit via kv-calc --fit-all ([24c1f19](https://github.com/noonghunna/club-3090/commit/24c1f194d4767b8af88c2d1c5b1b114dc23a10c4))
- Add kv-calc --fit-all: batch fit for all registry slugs in one process ([6653660](https://github.com/noonghunna/club-3090/commit/665366054f82d1077385d4a9b913b1e6e8081d34))
- Speed up c3 catalog load ~10x (parallelize per-slug enrichment) ([65a7f36](https://github.com/noonghunna/club-3090/commit/65a7f3616f5a3e46c99ff588ffaf85269fe5df12))
- Fix LMCache compose entrypoint for Compose v5 interpolation ([#429](https://github.com/noonghunna/club-3090/pull/429) by @steamEngineer)
- Fix c3 cockpit keyboard hotkeys: context-gated footer + focus ([e881738](https://github.com/noonghunna/club-3090/commit/e881738d3e82ee02305c2c113e4a901ad851225b))
- Phase 5 (v2): wire the c3t-Evaluate / promote-to-catalog / optimizer hooks ([b7b4b7d](https://github.com/noonghunna/club-3090/commit/b7b4b7d5fa2235cabf983d88a96a30f1f09ad795))
- Phase 4 (v1.5): wire the Validate mode + Estate write-extras ([581da4f](https://github.com/noonghunna/club-3090/commit/581da4f71d0fcafd0aeab2142660b00a0e272d43))
- Phase 3: wire cockpit panes to real data + reconcile-gated actions ([e5823bc](https://github.com/noonghunna/club-3090/commit/e5823bca0232f960cfa9901f501320fefde78d94))
- Phase 2b: add --json/CLI contracts to 7 stack scripts (additive) ([d09a063](https://github.com/noonghunna/club-3090/commit/d09a063317b1af94eb49084bc2545ee973463aae))
- Phase 2a: extract club3090_tui_core, repoint c3t + cockpit ([8bcbcd1](https://github.com/noonghunna/club-3090/commit/8bcbcd1846bca142a385ae84d67f757912ec1ada))
- Apply Codex Phase-1 review: harden registry shell call + mark bench mock ([450ece0](https://github.com/noonghunna/club-3090/commit/450ece0fa7048da516db208a02f02089660b0c6b))
- Mirror c3t shell: wider rail + persistent Estate status card ([21c66a6](https://github.com/noonghunna/club-3090/commit/21c66a6b13fd4613f5927a908fabeb7c8db34227))
- Enrich Phase-1 cockpit with representative visual mockups ([128c0ed](https://github.com/noonghunna/club-3090/commit/128c0ed8c5cd77e0a457bef3d68a535328e59321))
- Clarify c3 ⏎ action (per-mode) + fix mode-rail truncation ([b966f00](https://github.com/noonghunna/club-3090/commit/b966f005aee214980b4fd10049ee80497df8d5e0))
- Add serve cockpit (c3) — Phase 1 walking skeleton ([b520dfb](https://github.com/noonghunna/club-3090/commit/b520dfb9801bbb4160bc37aa32de3b50251cf0d8))
- Add NVLink auto-config to qwen3.6-35b-a3b dual (Production — rebench-gated) ([491226f](https://github.com/noonghunna/club-3090/commit/491226feadb12f54955539c75ec79c7466f8743c))
- Add NVLink auto-config to gemma-4-26b-a4b + diffusiongemma duals ([7481aa7](https://github.com/noonghunna/club-3090/commit/7481aa7351700067a90ca094eda2c899ee4c7eb2))
- Fix NVLink auto-detect dead on Docker Compose v5.1+ ([9a188b8](https://github.com/noonghunna/club-3090/commit/9a188b816b3d1b977f7f789e7e7dcad0aab16f63))
- Add c3t — the club-3090 test-console TUI (built by Qwen Max from the spec) (#428) ([#428](https://github.com/noonghunna/club-3090/pull/428) by @noonghunna)
- Record measured pi-reasoning rebench-full results + BENCHMARKS row ([79173b1](https://github.com/noonghunna/club-3090/commit/79173b12d5e5221be258efbd67051dde9b0ab1ca))
- quality-test / rebench-full: forward --max-tokens to benchlocal-cli (#426) ([#426](https://github.com/noonghunna/club-3090/pull/426) by @noonghunna)
- Correct pi-reasoning bench framing: 230W power-cap artifact, MTP head ≡ base ([78c4038](https://github.com/noonghunna/club-3090/commit/78c40388502735dbeb795e05a15969dc145aeab6))
- Pull gate: actionable messages for uncurated derives of curated models (#424) ([#424](https://github.com/noonghunna/club-3090/pull/424) by @noonghunna)
- LMCache: in-repo L2 default + LMCACHE_L2=1 toggle, preflight disk-check, corrected sizing (#422) ([#422](https://github.com/noonghunna/club-3090/pull/422) by @noonghunna)
- Correct LMCache L2 docs with measured numbers (fs adapter, ~125 KB/token, 4.8s rehydrate) ([9901129](https://github.com/noonghunna/club-3090/commit/9901129781ed6019aec15209a39c65d10cca46ad))



[Pin: `git checkout v0.10.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.9.0...v0.10.0)
## v0.9.0 — 2026-06-15


### ✨ Features

- feat(weights): optional revision: pin in weights-fetch schema (#319) (#408) ([#408](https://github.com/noonghunna/club-3090/pull/408) by @deucebucket)
- feat(bench-agentic): decouple context ramp from tool-call success (#255) (#396) ([#396](https://github.com/noonghunna/club-3090/pull/396) by @noonghunna)
- feat(rebench): make the 8-pack opt-in via --with-8pack-thinking (default-skip) (#338) (#395) ([#395](https://github.com/noonghunna/club-3090/pull/395) by @noonghunna)
- feat: add Qwen3.6-40B-Deckard to catalog (llamacpp/deckard40B-dual-mtp) ([5dafaa6](https://github.com/noonghunna/club-3090/commit/5dafaa61fea207302aac4b273df667d92162ad65))
- feat(vllm): opt-in offline/air-gap support across vLLM composes (#318) ([edd77cf](https://github.com/noonghunna/club-3090/commit/edd77cfd465e7da038349894fbeb330ed7eeea61))


### 🎯 New models + serving paths

- Add llamacpp/hauhaucs-35ba3b-dual uncensored MTP compose (🧪) (#410) ([#410](https://github.com/noonghunna/club-3090/pull/410) by @noonghunna)
- Add Carnice-V2-27B beellama single-card compose (beellama/carnice-v2-single-q5km-mtp) (#406) ([#406](https://github.com/noonghunna/club-3090/pull/406) by @noonghunna)
- Add experimental DiffusionGemma dual fp8 vLLM compose + patches ([83e8353](https://github.com/noonghunna/club-3090/commit/83e8353ed48963ff8c89fda8b12d54be6b807dd4))
- Add Qwen3.6-27B fast/max tiers across dual + multi4 (4 slugs) (#340) ([#340](https://github.com/noonghunna/club-3090/pull/340) by @noonghunna)
- Add Qwen3-Omni-30B-A3B vLLM-Omni compose (non-registry, 2x3090) (#317) ([#317](https://github.com/noonghunna/club-3090/pull/317) by @noonghunna)


### 🐛 Bug fixes

- fix(gpu-mode): stop gemma-4-12b chat in video-studio + comfyui modes ([#376](https://github.com/noonghunna/club-3090/pull/376) by @noonghunna)
- fix(35b-a3b): bump preview-single gpu-mem 0.92->0.95 for v0.22.0 boot ([195bd47](https://github.com/noonghunna/club-3090/commit/195bd470abb2ab8452061d88fc79d5f02504d155))
- fix(35b-a3b): correct AutoRound INT4 hf_repo (#316) ([121330c](https://github.com/noonghunna/club-3090/commit/121330c95e83600b7b83fc5da974b58808b18cfd))


### 📝 Documentation

- docs(UPSTREAM): #39598 MTP-streaming tool-call drop is un-mitigated on v0.22.0 (P64 retired); #145 closed ([8e38f7a](https://github.com/noonghunna/club-3090/commit/8e38f7a5ecd5b7d25e0c67a533ae021bee2d4d41))
- docs(BENCHMARKS): add author-rig Cerebellum-v3 data point (35B-A3B, #390/#393) ([85087ad](https://github.com/noonghunna/club-3090/commit/85087ad5b55dd8526c6e268f79489847eb655695))
- docs(UPSTREAM): mark #40361 closed-superseded by #45295; track v0.23.0 pin ([18656e7](https://github.com/noonghunna/club-3090/commit/18656e7b8d215e28fc02f6e7ea4ce2b7f198dbaf))
- docs(ARCHITECTURE): drop pinned version on 'surfaces (current)' marker ([fb114bf](https://github.com/noonghunna/club-3090/commit/fb114bfde9e451cb339415b1fd20dce650d34c8b))
- docs(README): refresh 35B-A3B row + drop stale NEW v0.7.3 tags ([a36d2c0](https://github.com/noonghunna/club-3090/commit/a36d2c0911d9d10be2231925b2d2e035987fef33))
- docs(README): un-stale 35B-A3B vLLM-dual row (preview→Production, 262K) ([0689fc4](https://github.com/noonghunna/club-3090/commit/0689fc4875969447b571d760b06c3f4063e29cc2))
- docs(README): correct 35B-A3B llama.cpp ❌→✅ (mainline serves the MoE; #390) ([559a3fe](https://github.com/noonghunna/club-3090/commit/559a3febf72ef11779b470a5fe0223b927a17aca))
- docs(ai-studio): add architecture diagrams to README/image/audio ([81b7157](https://github.com/noonghunna/club-3090/commit/81b71579ca8cd0f908ee07ccc92344ddf0930d9a))
- docs(ai-studio): scope the umbrella to image/video/audio — text is the core stack ([fd81dc2](https://github.com/noonghunna/club-3090/commit/fd81dc26de23e4b6a24cf8f4c6979a4d43e66bda))
- docs: relocate Studio docs into docs/ai-studio/ + add overview & audio (#386) ([#386](https://github.com/noonghunna/club-3090/pull/386) by @noonghunna)
- docs(video-studio): boxed architecture diagram + Quickstart/First-run (match IMAGE_STUDIO) ([96794a0](https://github.com/noonghunna/club-3090/commit/96794a064c8a3264579ab1331ab195eac660e5b7))
- docs(video-studio): add a user-facing 'How to prompt' section ([4abdadd](https://github.com/noonghunna/club-3090/commit/4abdaddf0e6f1f1416f75499c7a4b70993ec98f7))
- docs: reconcile DUAL/MULTI_CARD for the qwen fast/max tiers (#340) ([c51dc23](https://github.com/noonghunna/club-3090/commit/c51dc23dde57fe60a129219cdbb1bd40ff5d252b))
- docs(ADDING_MODELS): quant & arch gotchas checklist (Step 1) ([21d01bd](https://github.com/noonghunna/club-3090/commit/21d01bdaad06b0723518200268ed333d7182d82e))
- docs: quant-fidelity (KLD/QAT) + the Ampere KV-dtype traps (int8-PTH native, fp8-guard) ([3382a47](https://github.com/noonghunna/club-3090/commit/3382a47f40d21fd68635e044fa4db7f1a4c90c49))
- docs(upstream): repoint Gemma engine-pin row to vllm-gemma-stable + add vllm-stable row (#324 fidelity) ([09a4482](https://github.com/noonghunna/club-3090/commit/09a448238d53d1c30573ab612288421a864a742c))
- docs(adding-models): extend coherence rules — patch roles, engine identity/channels, test matrix ([b314ea9](https://github.com/noonghunna/club-3090/commit/b314ea97a7a5dfc96f9897117188647869518954))
- docs(internals): drop stale /opt/ai vLLM-clone path (marlin-pad overlay is vendored) ([4730406](https://github.com/noonghunna/club-3090/commit/47304065f45c10f7bb7ca344ee8e9d3a530f391a))
- docs: drop stale /opt/ai vLLM-clone instructions (marlin-pad is vendored + auto-mounted) ([47f6291](https://github.com/noonghunna/club-3090/commit/47f6291ad2947de6e0dd40814ccdf7d30ff16a93))
- docs(faq,dual-card): image/video gen guidance + 2x3090 multimodal lessons ([924883c](https://github.com/noonghunna/club-3090/commit/924883c560a629762fa5e85edea14002a9ebb1bc))
- docs(qwen3-omni): add image/video gen options, UI recommendations, 2x3090 lessons ([8c1370b](https://github.com/noonghunna/club-3090/commit/8c1370b6879eea22e7a250e33350c8227fb91cc4))
- docs(qwen3-omni): correct text decode to ~164 tok/s (12 was the audio path) ([4eed607](https://github.com/noonghunna/club-3090/commit/4eed6070042a8c469c596967c347c51360a98cdb))
- docs: document the compose filename convention (serving-feature delta) ([edc44c4](https://github.com/noonghunna/club-3090/commit/edc44c4367fe9b423776a803a83fcdf31f69c4c4))
- docs(ADDING_MODELS): document the registry slug-naming convention ([28794da](https://github.com/noonghunna/club-3090/commit/28794dabffddff566fed7ab24fd6e4ba32875b8b))
- docs(UPSTREAM): record gemma4 p-RoPE fix shared on vllm#39914 ([d391f32](https://github.com/noonghunna/club-3090/commit/d391f3272f211811aae9f885edabaee06b8cfeba))
- docs(ADDING_MODELS): accommodate Codex registry-onboarding review ([d080757](https://github.com/noonghunna/club-3090/commit/d080757c2dc29c75b3bc08cd27dcfb5402443edd))
- docs(WSL_SETUP): add 'Expose the API to your local network (LAN)' section ([d11f29d](https://github.com/noonghunna/club-3090/commit/d11f29dcf6765336078740263cc9472388025b10))
- docs(UPSTREAM): track Gemma-4-12B unified 256K large-prefill OOB (vllm#39914) ([960cbf4](https://github.com/noonghunna/club-3090/commit/960cbf4763c936330f6291c74d49062ee73d2800))


### 🛠️ Scripts + tooling

- verify-full: add streaming tool-call check + a reusable streaming probe (#404) ([#404](https://github.com/noonghunna/club-3090/pull/404) by @noonghunna)
- setup.sh: make Genesis opt-in, stop the default stale-pin clone (#182) (#399) ([#399](https://github.com/noonghunna/club-3090/pull/399) by @noonghunna)
- scripts: auto-detect served model from /v1/models in verify/bench (#372) (#388) ([#388](https://github.com/noonghunna/club-3090/pull/388) by @noonghunna)
- setup.sh: add diffusiongemma-26b-a4b dispatch (fetch fp8 weights) ([8ffa46d](https://github.com/noonghunna/club-3090/commit/8ffa46d51dd50099c385b413968eed6af42d8e77))
- bench.sh: FORCE_TOKENS — bench at a fixed/larger output size ([0948e6b](https://github.com/noonghunna/club-3090/commit/0948e6bbea6f692b29a503d651d89ac08eff404f))
- switch.sh --owui: auto-register a launched model in Open WebUI ([111c72b](https://github.com/noonghunna/club-3090/commit/111c72b0eabd741d689dd474c3a4c8ecad83a93b))
- preflight: resolve ${VAR:-default} model paths in compose-deps check ([345f24e](https://github.com/noonghunna/club-3090/commit/345f24ee1d7f83a915b1aac40013cca59684f70b))
- preflight: detect endpoint by engine port, not a model-name allowlist (#310) ([f48a7ff](https://github.com/noonghunna/club-3090/commit/f48a7ff51411cf547a1fed5a1e48851f20e522c3))


### 🧹 Maintenance

- test(weights): opt-in HF-repo resolve guard (#320) (#409) ([#409](https://github.com/noonghunna/club-3090/pull/409) by @deucebucket)
- chore: make setup script work with WEIGHTS=FP8 and qwen3.6-27b (#369) ([#369](https://github.com/noonghunna/club-3090/pull/369) by @hlo-world)
- chore(327): archive the Qwen3.6-27B DFlash path + deprecate vllm-nightly-dflash ([cc3e906](https://github.com/noonghunna/club-3090/commit/cc3e906f8ca8338f8acbb38b43e98b9b0035daad))
- chore(254): deprecate the now-unused Genesis nightly engines + patches [Phase 3+4] ([baac1ac](https://github.com/noonghunna/club-3090/commit/baac1acafdcd07ec36e5fc51c8c3514e3e424b09))
- chore(254): archive 15 Genesis/nightly composes + migrate the cascade [WIP: 5 test fixtures] ([b5ef9e6](https://github.com/noonghunna/club-3090/commit/b5ef9e697fe42982a05ba94f4a8e90b76c0b3ef2))
- chore(254): migrate qwen-a3b-preview-single off purged nightly-clean -> vllm-stable ([36ee7bb](https://github.com/noonghunna/club-3090/commit/36ee7bbd9470f651fca9ecd9b8abee2bb707bc98))
- refactor(vllm): reconcile vLLM engines to v0.22.0 — two-engine split (#254) ([a9ffb53](https://github.com/noonghunna/club-3090/commit/a9ffb532efcea285982d036bfde07b301ca44ffc))


### 🧹 Other

- BENCHMARKS: add DiffusionGemma 26B-A4B section + cross-rig row (#405) ([0542de8](https://github.com/noonghunna/club-3090/commit/0542de8c573d672d6e687d289c715e61c93850fd))
- Fix soak-test container auto-detect: match by engine port, not model allowlist (#405) (#414) ([#414](https://github.com/noonghunna/club-3090/pull/414) by @noonghunna)
- Pin hauhaucs-35ba3b-dual weights to morikomorizz commit 49a080d (#319) (#413) ([#413](https://github.com/noonghunna/club-3090/pull/413) by @noonghunna)
- qwopus-coder compose: sanitize /opt/ai/hf-download.sh leak in Quick-start -> generic hf download ([69f8632](https://github.com/noonghunna/club-3090/commit/69f8632083d58e651097c77002800638fa4b8eaa))
- deckard-40b: anti-loop sampling defaults (rep-penalty 1.1 + repeat-last-n 256) + DRY opt-in (#402) ([#402](https://github.com/noonghunna/club-3090/pull/402) by @noonghunna)
- ik-llama: migrate spec-dec flags to --spec-type + digest-pin the image (#401) ([#401](https://github.com/noonghunna/club-3090/pull/401) by @noonghunna)
- Add curated quality-baseline corpus + auto-diff (#252 Phase 1) (#397) ([#397](https://github.com/noonghunna/club-3090/pull/397) by @noonghunna)
- catalog: add beellama/qwopus-coder (Qwopus3.6-27B-Coder, KVarN-4) — first KVarN compose (#391) ([#391](https://github.com/noonghunna/club-3090/pull/391) by @noonghunna)
- beellama: bump pin v0.3.0 → v0.3.2-preview (commit-pinned) + validate (#389) ([#389](https://github.com/noonghunna/club-3090/pull/389) by @noonghunna)
- setup: fix fp8 weights nits after #369 (typo, help string, manual_note) ([eae0e36](https://github.com/noonghunna/club-3090/commit/eae0e36f81877170f06549fb4017dfa635af1e9a))
- openwebui: pin OWUI task models to the qwen director (not the generation pipe) ([d7c6e6d](https://github.com/noonghunna/club-3090/commit/d7c6e6d7b1aefe8e1f42a642c88b9934285228f3))
- studio(pipe): ignore OWUI internal task prompts — stop rendering them as images ([0dddfa7](https://github.com/noonghunna/club-3090/commit/0dddfa790eb9824fc4202eb245cc1d43f872e2f7))
- studio(pipe): drop the visible <!--SPEC--> refine marker — read 'Prompt used:' instead ([892324f](https://github.com/noonghunna/club-3090/commit/892324f436f35dc850f40aa7c47bc24c7b558242))
- studio: add push-pipe-to-owui.sh — update the installed OWUI function in one command ([d67a067](https://github.com/noonghunna/club-3090/commit/d67a06773c0596b31761aa732ec795e3cd51f7f1))
- studio(pipe): intent-gate the director — don't render on greetings/small-talk (#387) ([#387](https://github.com/noonghunna/club-3090/pull/387) by @noonghunna)
- studio: add 🎙️ Voice lane — Step-Audio-EditX premium clone (isolated service) (#385) ([#385](https://github.com/noonghunna/club-3090/pull/385) by @noonghunna)
- studio: add ✨ HiDream-O1 image lane (top-quality / photoreal) (#384) ([#384](https://github.com/noonghunna/club-3090/pull/384) by @noonghunna)
- studio: add 🔊 SFX lane (Stable Audio Open) — sound effects + ambient (#383) ([#383](https://github.com/noonghunna/club-3090/pull/383) by @noonghunna)
- studio: add 🎵 Music lane (ACE-Step) — songs + instrumentals ([#382](https://github.com/noonghunna/club-3090/pull/382) by @noonghunna)
- studio: integrated voices for video — Kokoro TTS + layer-aware audio mixdown ([#381](https://github.com/noonghunna/club-3090/pull/381) by @noonghunna)
- studio: add Chroma uncensored image lane (the "Sulphur for stills") ([#380](https://github.com/noonghunna/club-3090/pull/380) by @noonghunna)
- studio: fix OWUI native 🖼️ image button via ComfyUI reverse-proxy shim ([#379](https://github.com/noonghunna/club-3090/pull/379) by @noonghunna)
- studio: fix image-lane _min_caption fallback (empty arrays hard-block) ([#378](https://github.com/noonghunna/club-3090/pull/378) by @noonghunna)
- studio: add 🖼️ Image lane (Ideogram-4) with JSON-caption director ([#377](https://github.com/noonghunna/club-3090/pull/377) by @noonghunna)
- studio: in-chat 60s+ via orchestrator (auto-chain segments -> one video) ([#375](https://github.com/noonghunna/club-3090/pull/375) by @noonghunna)
- studio: extend-chain tool for 60s+ video (proven, seamless joins) ([#374](https://github.com/noonghunna/club-3090/pull/374) by @noonghunna)
- studio: video lane (LTX-2.3 / Sulphur) — Director pipe, gallery, gpu-mode, docs ([86f7e5e](https://github.com/noonghunna/club-3090/commit/86f7e5e835441e1d9aad4f445f82d14dc84b5c69))
- comfyui: claim pip cache for container uid so it persists across recreates ([#370](https://github.com/noonghunna/club-3090/pull/370) by @noonghunna)
- soak-helper: count silent-empty by completion_tokens, not decode_tps ([#368](https://github.com/noonghunna/club-3090/pull/368) by @noonghunna)
- quality-test: add --no-thinking (symmetric force-off for reasoning A/B) ([#367](https://github.com/noonghunna/club-3090/pull/367) by @noonghunna)
- soak-test: add beellama- to container auto-detect glob (#362) ([#366](https://github.com/noonghunna/club-3090/pull/366) by @noonghunna)
- UPSTREAM: dgemma #45163 — add promote-to-caveats trigger (hold at experimental for now) ([ffd525a](https://github.com/noonghunna/club-3090/commit/ffd525a7f673fd0ece4d662fd861a3f4d28a0417))
- dgemma: adopt official vllm/vllm-openai:gemma image (drop 120-file sideload) ([0cfd099](https://github.com/noonghunna/club-3090/commit/0cfd099b37f254ef817c7a9462373b0b8f3bbe2b))
- gpu-mode: add `dgemma` mode (DiffusionGemma 26B-A4B dLLM, dual-card) ([f8ad9a0](https://github.com/noonghunna/club-3090/commit/f8ad9a01c1d25e3daa96ff556f225f5b306b7e9f))
- Wire DiffusionGemma into the catalog via stock-nightly sideload ([af1e909](https://github.com/noonghunna/club-3090/commit/af1e909b04ee9c4504d143ab2483c9344615c219))
- gpu-mode: add `deckard` mode (uncensored 40B, dual-card) ([1cee8eb](https://github.com/noonghunna/club-3090/commit/1cee8eb43d600c6929be06dad301f00d5cbc0354))
- test-measurement-record: make BENCH_MOCK capture hermetic (#478) ([71a05fd](https://github.com/noonghunna/club-3090/commit/71a05fd444e9e723eaf3d1ee87eaf93c4e09a737))
- Promote Deckard-40B to ✅ Production; fix arch + slug naming ([93acbf9](https://github.com/noonghunna/club-3090/commit/93acbf979f897383630b68be2e6bf199d16949fa))
- Deckard-40B: fix provenance — GGUF is PiehSoft's, wire hf_repo fetch ([d6725fa](https://github.com/noonghunna/club-3090/commit/d6725faf0259a344277175070557f9609a0ec002))
- Deckard-40B: record soak PASS + final 105/150 (gates all green) ([20e1d6f](https://github.com/noonghunna/club-3090/commit/20e1d6f36272e1cfc844c7b205b2720030f22a59))
- Fix deckard40B compose: pin b9570, disk-count 45, status word ([881a449](https://github.com/noonghunna/club-3090/commit/881a449d4172d32c58d1d1a9e51e1396c5776b83))
- image-studio setup: real preflight (docker/GPU/disk/hf/chat-model) before heavy work ([caca7b8](https://github.com/noonghunna/club-3090/commit/caca7b8cba3a8903f2a6e3d9cb679d6c2a5eaa0b))
- image-studio P1 follow-up: setup UX, LiteLLM route, architecture docs ([18902fa](https://github.com/noonghunna/club-3090/commit/18902fa49571e124d86f50d60a1d2416bff1a996))
- image-studio P1 docs: add IMAGE_STUDIO.md + index/README/FAQ pointers ([c28470c](https://github.com/noonghunna/club-3090/commit/c28470c5f869b7e698ec908c61c2550c806f4ddc))
- image-studio P1: pin ComfyUI commit + drop hardcoded OWUI secret ([092b7c7](https://github.com/noonghunna/club-3090/commit/092b7c7a46f822f3f159dbcdfefa5c5e4118226a))
- Add image-studio bundle P1: Ideogram-4 + gemma-12b chat + gpu-mode mode ([9981b28](https://github.com/noonghunna/club-3090/commit/9981b286980ab0a2733ec4ab77c768aba71877a8))
- Add vllm/qwen-27b-dual-balanced + record 3-way 8-pack A/B (tie) (#343) ([#343](https://github.com/noonghunna/club-3090/pull/343) by @noonghunna)
- Set 31B w4a16 default MTP n=4->3 (n-swept optimum) + update A/B record ([31dc2c4](https://github.com/noonghunna/club-3090/commit/31dc2c47569dd8e152b69f95f7957907731cb21c))
- Record 31B w4a16 8-pack A/B: 109/150 vs autoround 105 (comparable quality, weaker MTP) ([97b678e](https://github.com/noonghunna/club-3090/commit/97b678e4056f334c34222959dfd5e5255bc98aca))
- Experimental Gemma-4 QAT W4A16 vLLM composes + kv-calc int4 fix (#339) ([#339](https://github.com/noonghunna/club-3090/pull/339) by @noonghunna)
- gemma-26ba4b-single: promote INT8-PTH single → ⚠️ Production-w/-caveats (gate PASS) ([3a5ece7](https://github.com/noonghunna/club-3090/commit/3a5ece7bb55e35f950cfd15e66d4ef65767bd84b))
- gemma-26ba4b: add --reasoning-parser gemma4 (single int8 + dual) ([0375d89](https://github.com/noonghunna/club-3090/commit/0375d8977201504a3c16d684261a2177ea66af16))
- Repoint vllm/gemma-26ba4b-single to INT8-PTH long-ctx (#465) ([e2efb75](https://github.com/noonghunna/club-3090/commit/e2efb757a9eef7cae0486747e12487a0d6c4b83c))
- gpu-mode: add power-cap on/off/status controls ([87190f9](https://github.com/noonghunna/club-3090/commit/87190f90fac27fdc28498bb4d103eee23bb9c0b4))
- kv-calc: per-sequence KV-pool floor (capped at 1 GB), fix KV-light false-FAIL ([95e47fe](https://github.com/noonghunna/club-3090/commit/95e47fedc950ab5f7618756f069f95638191d565))
- Enable MTP on gemma-4-26b-a4b single + ladder both to max ctx (#326) ([95e1448](https://github.com/noonghunna/club-3090/commit/95e1448217cb7bc2f5db8c6adb318d4a76b6455c))
- Wire gemma-4-26b-a4b AWQ on stock vLLM v0.22.0; retire AutoRound (#326) ([48eaf82](https://github.com/noonghunna/club-3090/commit/48eaf8283c1e5ed3cd383fe0657383208f83bb04))
- Fix Genesis cleanup test fixtures ([6b26bd7](https://github.com/noonghunna/club-3090/commit/6b26bd7ffdd3f044115510a318f442cfdd31bd34))
- gemma-4-12b: record soak PASS in the 2 GGUF single-card headers ([5387614](https://github.com/noonghunna/club-3090/commit/5387614ad7f1f6bb27cc48652a652b94089dcfb9))
- gemma-4-12b: promote the two vLLM MTP composes to ⚠️ Production w/ caveats ([90c67dc](https://github.com/noonghunna/club-3090/commit/90c67dcc9f2a288359f16636bab23ee79eb201ec))
- gemma-4-12b: normalize gemma-12b slug naming + prune the no-MTP bases ([87b43f1](https://github.com/noonghunna/club-3090/commit/87b43f14d6573f607052d114b59583eed4ca52e3))
- gemma-4-12b int8: add 8-pack quality (105/150) to BENCHMARKS + compose headers ([4c390e7](https://github.com/noonghunna/club-3090/commit/4c390e7e22f6cd048805fbdc70fda3845664874a))
- gemma-4-12b: add single-card int8 MTP variant (n-swept) + register it ([077584a](https://github.com/noonghunna/club-3090/commit/077584ac0ab4580e6cf62b0ae45c82d947df9347))
- gemma-4-12b: add single-card vLLM INT8 compose (full 256K on one 3090) ([b444189](https://github.com/noonghunna/club-3090/commit/b4441892d397eab391a9930d8ec35a00c16de01e))
- gemma-4-12b: drop vendored p-RoPE overlay — upstream config fix supersedes it ([942c5c8](https://github.com/noonghunna/club-3090/commit/942c5c891fe3f310fb9af9c222922358ba923d4f))
- gemma-4-12b: fold rebench-full verdict into vLLM compose headers + BENCHMARKS ([8c4bcab](https://github.com/noonghunna/club-3090/commit/8c4bcab6f3b51c4cf2bb5c69afb547bd0ba9d69d))
- BENCHMARKS: Gemma-4-12B section (256K all-engine; vLLM 256K+MTP via p-RoPE overlay) ([96e9852](https://github.com/noonghunna/club-3090/commit/96e9852f80adcd410fb7f1a121420f91b546468d))
- gemma-4-12b: register single-card slugs beellama/gemma-12b + llamacpp/gemma-12b ([8b459af](https://github.com/noonghunna/club-3090/commit/8b459afa5862bfd4f416f1d96e0d0ee69ab546ec))
- gemma-4-12b vLLM: 256K via vendored gemma4 p-RoPE long-ctx overlay (#39914) ([872bb89](https://github.com/noonghunna/club-3090/commit/872bb898081d4053d7ac6e45974526aa88d327d1))
- gemma-4-12b mainline llama.cpp: single-card 256K (override-kv, q8_0 KV) ([8c1f811](https://github.com/noonghunna/club-3090/commit/8c1f811dd2244900dcce17a7e6ccad8e874c2dd5))
- gemma-4-12b composes: scrub internal /opt/ai/hf-download.sh from quick-start docs ([ab825e5](https://github.com/noonghunna/club-3090/commit/ab825e5ea46a1f8ee2c5dd3e8af32b00185d2985))
- gemma-4-12b beellama single-card: 256K via --override-kv (native p-RoPE) ([a63ccb0](https://github.com/noonghunna/club-3090/commit/a63ccb0195b7dc35864531cbfa53ae24fe7090c3))
- kv-calc: address Codex review notes (gemma4_unified calibration) ([7f5ef72](https://github.com/noonghunna/club-3090/commit/7f5ef72a40e092c982a6f298304128db461e9021))
- kv-calc: calibrate gemma4_unified global-KV per-token to measured anchor ([0f6f861](https://github.com/noonghunna/club-3090/commit/0f6f86195eb47069c3acfe78a00bf9a705fc5a42))
- Wire gemma-4-12b into curated catalog (vLLM gemma4-unified, bf16 + MTP) ([aff9890](https://github.com/noonghunna/club-3090/commit/aff989072089e8afe9b0c8f3466a93fecc3a19c8))



[Pin: `git checkout v0.9.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.7...v0.9.0)
## v0.8.7 — 2026-06-03


### ⚠️ Cliffs, gotchas, regressions

- Retract beellama v0.3.0 prose-DFlash "regression" — net-positive on tok/s ([f2b9dc2](https://github.com/noonghunna/club-3090/commit/f2b9dc2de45203747e7918dcda15d29f19c95da1))


### ✨ Features

- feat(35b-a3b): byteshape IQ4_XS ik-llama single-card preset — validated (#299) ([#299](https://github.com/noonghunna/club-3090/pull/299) by @noonghunna)
- feat(beellama): release v0.3.0 Q8_K_XL dual composes (experimental) + centralize image pin (#296) ([#296](https://github.com/noonghunna/club-3090/pull/296) by @noonghunna)
- feat(gemma): gemma duals → vLLM v0.22.0 (rebase #40391 lean + re-instate #42006) (#287) ([#287](https://github.com/noonghunna/club-3090/pull/287) by @noonghunna)
- feat(beellama): add beellama.cpp DFlash as first-class compose engine (#268) ([#268](https://github.com/noonghunna/club-3090/pull/268) by @noonghunna)
- feat(switch): hardware-filter --list by GPU count; add --all (#267) ([#267](https://github.com/noonghunna/club-3090/pull/267) by @noonghunna)
- feat: model-default resolver + user-pinnable defaults (PR-B) (#266) ([#266](https://github.com/noonghunna/club-3090/pull/266) by @noonghunna)
- feat(registry): slug health/availability flag (#265) ([#265](https://github.com/noonghunna/club-3090/pull/265) by @noonghunna)
- feat(switch): group --list by model · topology (#264) ([#264](https://github.com/noonghunna/club-3090/pull/264) by @noonghunna)
- feat(qwen3.6-35b-a3b): promote dual → 262K + vision Production (vllm/qwen-35b-a3b-dual) (#259) ([#259](https://github.com/noonghunna/club-3090/pull/259) by @noonghunna)


### 🐛 Bug fixes

- fix(nvlink): add NVLINK_MODE=pcie_p2p for PCIe P2P without NVLink (#290) (#291) ([#291](https://github.com/noonghunna/club-3090/pull/291) by @noonghunna)
- fix(report): detect beellama- containers in report.sh auto-detection ([8cb5027](https://github.com/noonghunna/club-3090/commit/8cb50273d9a04636c64c491801549f05227dcbef))
- fix(gemma): wire --reasoning-parser gemma4 on both duals (#289) ([#289](https://github.com/noonghunna/club-3090/pull/289) by @noonghunna)
- fix(kv-calc): shard qwen3-next-moe weights by TP (#260) (#261) ([#261](https://github.com/noonghunna/club-3090/pull/261) by @noonghunna)


### 📝 Documentation

- docs: surface the mandatory compose Profile header to contributors ([8f3ae5c](https://github.com/noonghunna/club-3090/commit/8f3ae5c62faf83a84997eae55cabcaa6e7da97ad))
- docs(BRING_YOUR_OWN): BYO models aren't registered — boot composes directly ([3b8e469](https://github.com/noonghunna/club-3090/commit/3b8e469f9f7dfd3b715656e3cda7bb211b36b9fe))
- docs(BRING_YOUR_OWN): note INT8 KV is a vendored patch, not a stock dtype ([6ddfaca](https://github.com/noonghunna/club-3090/commit/6ddfaca166b256c4ac0f78a6b9e083fc3a1cfa6d))
- docs(BRING_YOUR_OWN): split KV-quant guidance by engine ([a2d0af6](https://github.com/noonghunna/club-3090/commit/a2d0af6053a63e2c6fbc1a1c8a953d5f20734167))
- docs: add BRING_YOUR_OWN — serve/tune/validate your own model ([93e6cd8](https://github.com/noonghunna/club-3090/commit/93e6cd807db9214862a8c36f451acec834976dec))
- docs(CONTRIBUTING): broaden one-per-PR rule to feature/concern scope ([557e615](https://github.com/noonghunna/club-3090/commit/557e6157c440a3f1d7840ac128b9ed0923265266))
- docs(CONTRIBUTING): require one model per compose PR ([497c341](https://github.com/noonghunna/club-3090/commit/497c341a958deec6f05813a3c6303a4880254817))
- docs(FAQ): fix Copilot LLM Gateway entry — vllm/tools-text retired ([aa458bb](https://github.com/noonghunna/club-3090/commit/aa458bb34a66806f50365508726054c7f40249ea))
- docs(FAQ): agent stops mid-task → set client temperature to 0.6 (#232) ([6bc91b5](https://github.com/noonghunna/club-3090/commit/6bc91b5cc50ee3a0c2c8a2e8b09029bb4d1b0c02))
- docs: deprecate vLLM dual-dflash composes, redirect DFlash to beellama (#297) ([b7955ac](https://github.com/noonghunna/club-3090/commit/b7955acab3e3b7914b603b2f1ad0e5b70d3235c3))
- docs(beellama): point gemma-dflash-dual v0.3.0 override at Anbeeld's official image ([533d2c3](https://github.com/noonghunna/club-3090/commit/533d2c320543782dedf36fd70c35b5dd55b0971c))
- docs(bench): @hlo-world PCIe-P2P A/B validates NVLINK_MODE=pcie_p2p (#291/#290) ([55eb500](https://github.com/noonghunna/club-3090/commit/55eb500f63ea8633d197c2c49645556b9c2abb79))
- docs(beellama): correct prose-regression attribution — v0.3.0-wide, not SWA ([44358d1](https://github.com/noonghunna/club-3090/commit/44358d135a0ec3255a06b45d5761f8ceca2c7a97))
- docs(beellama): record v0.3.0 dual-3090 validation — multi-GPU DFlash fixed ([8da27fd](https://github.com/noonghunna/club-3090/commit/8da27fdbdf5c7ec2394e5d5ddf566ce7fa6b12f3))
- docs(gemma): record bf16-mtp 8-pack (reasoning-on 111/150) + cross-config quality summary ([b2d7d8f](https://github.com/noonghunna/club-3090/commit/b2d7d8fb7f1d04584ef5ff5376723478d6851f9a))
- docs(gemma): record int8-mtp v0.22.0 closeout — bench, soak PASS, 8-pack quality + reasoning A/B ([0abba3a](https://github.com/noonghunna/club-3090/commit/0abba3a8757e08b9d9246c73943647a8ba19c499))
- docs(FAQ): clarify model-switch scope — supported models only ([8356a11](https://github.com/noonghunna/club-3090/commit/8356a11e82036938acc42484fe69e0024e8db3f0))
- docs(FAQ): add 'how to switch to / try a different model' entry ([2aeec74](https://github.com/noonghunna/club-3090/commit/2aeec74301fcbf1735e344656f507e66a1d747d7))
- docs(quality-test): document failure-reason reading; fix drifted Failure-breakdown sample ([77c1cd6](https://github.com/noonghunna/club-3090/commit/77c1cd6c012485c642238648527dc70113dab2e1))
- docs(ik-apex-fit-mtp): warn RAM-constrained systems on --cache-ram + MTP OOM (#243) ([c61cfc4](https://github.com/noonghunna/club-3090/commit/c61cfc49b7f064cdcf27a7a7095f8f1cbe5cbfe7))
- docs: document quality-test timeout sizing (QUALITY_TEST.md + agent guide) ([9c333f4](https://github.com/noonghunna/club-3090/commit/9c333f42bb9e60315e645256c63bee2455c7aaf5))
- docs(UPSTREAM): add vLLM #39056 row + cross-reference to #39598 streaming fix (#354) ([0ed228c](https://github.com/noonghunna/club-3090/commit/0ed228c605beb2788112f9373b1f5cd93d87ba40))
- docs(hardware): correct turbo3 "quality-neutral" claim — it's avg-distortion, not tail ([572f1c9](https://github.com/noonghunna/club-3090/commit/572f1c96ca507c386ad1b8c1529d0d6e21205ffe))
- docs(faq): add "which KV-cache quant should I use?" entry ([6b85575](https://github.com/noonghunna/club-3090/commit/6b85575d711ee4e55bcde1af634d91356d99295e))
- docs(cliffs): NIAH certifies retrieval, not KV-quant tail quality ([a307846](https://github.com/noonghunna/club-3090/commit/a307846eb74b6614a09e225216a470956727a164))
- docs(bench): single-card 1x 3090 llama.cpp Gemma-4 rows (mainline FA_ALL_QUANTS + beellama DFlash) ([6b011f6](https://github.com/noonghunna/club-3090/commit/6b011f60909cab2d2e17fb51a4f08859a59d44cc))
- docs: flip CLAUDE.md/AGENTS.md symlink + document localhost requirement for sandboxed agentic packs ([#240](https://github.com/noonghunna/club-3090/pull/240) by @noonghunna)
- docs: make AGENTS.md a symlink to CLAUDE.md (one source, matches the /opt/ai convention) ([ef1d9b8](https://github.com/noonghunna/club-3090/commit/ef1d9b8a1c8c830b20cd6c17750fa593d87386ab))
- docs: link the docs index + ARCHITECTURE from the repo agent entry points ([dc7c613](https://github.com/noonghunna/club-3090/commit/dc7c613262023596991160dab721baaf0852cb4b))
- docs: formalize the add-a-model workflow for the post-refactor architecture + agent discoverability ([37871c6](https://github.com/noonghunna/club-3090/commit/37871c631729018165ce19dd1cdbf1c14e027ccb))


### 🔧 Pin bumps + upstream

- Bump vllm/minimal + vllm/dual to stable v0.22.0 (off nightly) (#277) ([#277](https://github.com/noonghunna/club-3090/pull/277) by @noonghunna)


### 🛠️ Scripts + tooling

- preflight: detect beellama + check spec-draft-model drafter GGUF ([180adb0](https://github.com/noonghunna/club-3090/commit/180adb083eae957e9c4434f2bf70cb54e3874472))
- switch.sh --list: show max context per slug (+ registry<->compose drift) (#283) ([#283](https://github.com/noonghunna/club-3090/pull/283) by @noonghunna)
- gpu-mode.sh: align with dual prune — drop dead 27b modes, gemma -> int8 default (#280) ([#280](https://github.com/noonghunna/club-3090/pull/280) by @noonghunna)
- setup.sh: reject extra positional args instead of silently ignoring them (#273) ([#273](https://github.com/noonghunna/club-3090/pull/273) by @noonghunna)
- quality-test.sh: forward --progress to benchlocal-cli, default ON (#248) ([#248](https://github.com/noonghunna/club-3090/pull/248) by @noonghunna)
- soak-test.sh: add qwen3.6-35b-a3b to container auto-detect glob (#244) ([#244](https://github.com/noonghunna/club-3090/pull/244) by @noonghunna)
- quality-test.sh: stop hardcoding --timeout-per-case 60 (benchlocal-cli #41) (#245) ([#245](https://github.com/noonghunna/club-3090/pull/245) by @noonghunna)


### 🧹 Maintenance

- refactor(gemma): rename dual slugs + ladder gemma-bf16-mtp to 131K (#286) ([#286](https://github.com/noonghunna/club-3090/pull/286) by @noonghunna)
- chore(beellama): default to published ghcr image (sm86-b9459-07ac3ce) (#270) ([#270](https://github.com/noonghunna/club-3090/pull/270) by @noonghunna)
- chore: retire vllm-club3090 image references (stack on stock vLLM) (#269) ([#269](https://github.com/noonghunna/club-3090/pull/269) by @noonghunna)
- chore(vllm): remove redundant nvlink-* dual composes (NVLink auto-detected) (#257) ([#257](https://github.com/noonghunna/club-3090/pull/257) by @noonghunna)
- chore(litellm): prune dead routes, add 35B-A3B dual, drop wildcard (#263) ([#263](https://github.com/noonghunna/club-3090/pull/263) by @noonghunna)
- chore(35b-a3b): drop the built-in-MTP A/B compose (vllm/qwen-a3b-preview-mtp) (#262) ([#262](https://github.com/noonghunna/club-3090/pull/262) by @noonghunna)


### 🧹 Other

- rebench: add fail-fast verify-full preflight + fix runtime skip set (#306) ([#306](https://github.com/noonghunna/club-3090/pull/306) by @noonghunna)
- rebench-full: swap aider step for think-ON 8-pack + live tee (#303) ([#303](https://github.com/noonghunna/club-3090/pull/303) by @noonghunna)
- Repoint stale single-card launcher hints off deprecated vLLM composes ([bb9f9f2](https://github.com/noonghunna/club-3090/commit/bb9f9f23a002ea5e1ae439189872060bf62fb586))
- beellama: refresh stale b9459 image refs to v0.3.0 ([#300](https://github.com/noonghunna/club-3090/pull/300) by @noonghunna)
- Add Results Card doc — standard format for sharing config results ([cabdf12](https://github.com/noonghunna/club-3090/commit/cabdf1286bb744c256ef2c5f19be0738d464de8b))
- Operational robustness (#281): orphan-safe switch.sh · reboot-surviving vLLM · multi-GPU power sweep (#285) ([#285](https://github.com/noonghunna/club-3090/pull/285) by @noonghunna)
- beellama Gemma-4 ctx: single 128K (caveats) + dual 262K parked/upstream-gated (#284) ([#284](https://github.com/noonghunna/club-3090/pull/284) by @noonghunna)
- Prune dual vLLM composes: qwen-27b -> one config; gemma-31b default -> gemma-int8 (#279) ([#279](https://github.com/noonghunna/club-3090/pull/279) by @noonghunna)
- Gemma vLLM -> v0.22.0: bump dual gemma-mtp, deprecate gemma-mtp-tp1 (#278) ([#278](https://github.com/noonghunna/club-3090/pull/278) by @noonghunna)
- Deprecate Genesis vLLM composes; vLLM single default → vllm/minimal (#276) ([#276](https://github.com/noonghunna/club-3090/pull/276) by @noonghunna)
- Align gemma sampling default to model card (top_k -1 -> 64) (#275) ([#275](https://github.com/noonghunna/club-3090/pull/275) by @noonghunna)
- Promote beellama/gemma-dflash to single-card Gemma-4-31B default (#272) ([#272](https://github.com/noonghunna/club-3090/pull/272) by @noonghunna)
- Promote beellama/dflash to single-card Qwen3.6-27B default (#271) ([#271](https://github.com/noonghunna/club-3090/pull/271) by @noonghunna)
- bench-agentic: anchor TTFT-growth to first warm turn (exclude cold-start) ([#114](https://github.com/noonghunna/club-3090/pull/114) by @noonghunna)
- Revive agentic context-depth benchmark ([a9cf70e](https://github.com/noonghunna/club-3090/commit/a9cf70effd756a6eb16d2e07c3d4c42bcb823053))
- Prune Gemma vLLM variants (9->3) and pin survivors to v0.21.0 ([#253](https://github.com/noonghunna/club-3090/pull/253) by @noonghunna)
- Fail loud on hollow measured records in measurement_record (#251) ([#251](https://github.com/noonghunna/club-3090/pull/251) by @noonghunna)
- Add measurement-record producer for bench runs (#249) ([#249](https://github.com/noonghunna/club-3090/pull/249) by @noonghunna)
- BENCHMARKS: flag Gemma mainline-llama.cpp 36.8 TPS row as does-not-reproduce (13.6/15.4 re-bench) ([95da8e1](https://github.com/noonghunna/club-3090/commit/95da8e1f85a1e3db827b107032dbe453922abaee))
- BENCHMARKS: post-PR #38 chain rebench for ik-llama/iq4ks-mtp (8-pack 101→107, aider 19→18 noise) ([8351956](https://github.com/noonghunna/club-3090/commit/8351956d9b9bcfdedde9fccfe995cc9098589769))
- scripts/preflight.sh: surface 4090 / 5090 hint with FAQ deep-link (#247) ([#247](https://github.com/noonghunna/club-3090/pull/247) by @noonghunna)
- docs/README: refresh supported-models table — single-card Gemma 4 31B + 35B-A3B now in production ([285c632](https://github.com/noonghunna/club-3090/commit/285c632442b72227c40231ea84c6731f001e2dc3))
- docs/README: add above-the-fold cross-rig callout for 4090 / 5090 owners ([eea717f](https://github.com/noonghunna/club-3090/commit/eea717fd5b68308fe29f23ab3fe70c192a7d899a))
- docs/FAQ: refresh 4090 / 5090 entries with cross-rig measurements ([2f0a54c](https://github.com/noonghunna/club-3090/commit/2f0a54c99503f1d02b49d06b4563d8807aa85a88))
- Add ik-llama apex-fit-q8q5 variant for Qwen3.6-35B-A3B (#242) (#243) ([#243](https://github.com/noonghunna/club-3090/pull/243) by @noonghunna)



[Pin: `git checkout v0.8.7`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.6...v0.8.7)
## v0.8.6 — 2026-05-26


### ✨ Features

- feat(ik-llama): PRISM-PRO-DQ + APEX-MTP presets, conformed to the <quant>/ layout ([458c473](https://github.com/noonghunna/club-3090/commit/458c473908242aab349a19529d2606feb28b2e3e))


### 🐛 Bug fixes

- fix(profiles): cover the new ik-llama PRISM/APEX presets in the compat catalog ([aa2a965](https://github.com/noonghunna/club-3090/commit/aa2a965bb93ea7c9cf50f6ef16a9bb1a14ce13f0))
- fix: post-PR-A compose-path fixes for gpu-mode.sh + 2 patch READMEs ([b23846e](https://github.com/noonghunna/club-3090/commit/b23846ea36c71ea2d86d3343eb2d367fa5d58b22))
- fix(registry+bench): sync vision defaults to the 2026-05-25 re-tune (#438) ([b116750](https://github.com/noonghunna/club-3090/commit/b116750ef16850ee2472f857cde4dbea6bd09c0a))
- fix(vision): re-tune single-card vision defaults to measured-safe (1M-px + 160K/150K) ([c9b7dd3](https://github.com/noonghunna/club-3090/commit/c9b7dd3999de78cf2847677e60503d1dafec5af9))
- fix(vllm/dual): pin to stable v0.21.0, drop all source overlays (#407 pin-drift) ([cf1f14f](https://github.com/noonghunna/club-3090/commit/cf1f14fbc781ec7fbfca060c791144dd79ab6308))


### 📝 Documentation

- docs+scripts: finish <quant>/ path migration across full repo sweep ([eaa7a8c](https://github.com/noonghunna/club-3090/commit/eaa7a8c1ad4dc36d39d6935944136cc0734e4ef2))
- docs(switch): correct ik-llama/iq4ks-mtp usage comment 262K -> 200K ([2135230](https://github.com/noonghunna/club-3090/commit/2135230f8f02fde978c897526c9b55618c22c7fd))


### 🧹 Maintenance

- refactor(launch): derive launcher tables from the registry + <engine>/default resolver ([a0520e2](https://github.com/noonghunna/club-3090/commit/a0520e2060966a3b63efadf95401f684417b4c62))
- refactor(compose): insert <quant> layer + make the registry the single source of truth ([9821c94](https://github.com/noonghunna/club-3090/commit/9821c94efb4ac837dcaaa6f5805a14b0c8b0a05d))



[Pin: `git checkout v0.8.6`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.5...v0.8.6)
## v0.8.5 — 2026-05-24


### ✨ Features

- feat(llama.cpp): Structured-CoT bounded-thinking compose + grammar-dialect fix (#214) ([#214](https://github.com/noonghunna/club-3090/pull/214) by @noonghunna)
- feat(kv-calc): opt-in --kv-breakdown architecture cache planning layer (#213) ([#213](https://github.com/noonghunna/club-3090/pull/213) by @noonghunna)
- feat(ik-llama/two-stage): ctx default 131072→200000 + promote 🧪→⭐ code option (#212) ([#212](https://github.com/noonghunna/club-3090/pull/212) by @noonghunna)


### 🐛 Bug fixes

- fix(rebench-report): surface ceiling VRAM margin in verify-stress section (#184) ([1055c91](https://github.com/noonghunna/club-3090/commit/1055c9162fe49f96025c21f4508dca8c009e4775))
- fix(switch): shell env wins over .env (MODEL_DIR etc.) + CRLF-tolerant (#425) ([9a27de8](https://github.com/noonghunna/club-3090/commit/9a27de83d7e6aff293d9f423bc926ff9366ed993))
- fix(ik-llama/two-stage): default ngram n_max 64→4 (tuned code-decode optimum) (#210) ([#210](https://github.com/noonghunna/club-3090/pull/210) by @noonghunna)
- fix(#168): scope report.sh kv-calc calibration to the running model ([477873a](https://github.com/noonghunna/club-3090/commit/477873af93e35c6978b42abf11b890935909ae5b))
- fix(#169): distinct default container_name per llama.cpp/ik single variant ([9e5f200](https://github.com/noonghunna/club-3090/commit/9e5f200449ceb87a64838e60e8f074d468326ed3))


### 📝 Documentation

- docs(BENCHMARKS): 4090 ik-two-stage cross-rig row + 4090 ctx-derate note (#184) ([703fa3c](https://github.com/noonghunna/club-3090/commit/703fa3cc119b590198551da7c844f906c00505cb))
- docs(README): direct docker-compose fallback when launch/switch error + default capture to --full ([27e818f](https://github.com/noonghunna/club-3090/commit/27e818f559f125d3ab438a62f4db84bf353dd45c))
- docs(BENCHMARKS): add thinking-on vs no-think code-gen baseline (Qwen3.6-27B) ([d8adf55](https://github.com/noonghunna/club-3090/commit/d8adf55b4b582ff70dffbaf536f7cad8bf0e3d8a))
- docs(README): Windows/WSL2 signpost at top of Quick start ([f954692](https://github.com/noonghunna/club-3090/commit/f954692676107aef38e7794ea3150079db9c8817))
- docs(WSL): add Diagnostics section — suggest pciutils, set lspci/WSL2 expectation ([d36eb63](https://github.com/noonghunna/club-3090/commit/d36eb633c6d7e5ace99faa40dc9725ae0ccf6ad6))
- docs(WSL,FAQ): clarify club-3090 needs WSL2 — native Windows = upstream engine only ([6fa639b](https://github.com/noonghunna/club-3090/commit/6fa639bb5ad85231de55446775139a9851e5c845))
- docs(README,WSL): fold reasoning suite into Benchmarks; add native llama.cpp + overhead-reduction to WSL guide ([80527f9](https://github.com/noonghunna/club-3090/commit/80527f99708a1c0af972b8e8b3507c341faa98c8))
- Document reasoning quality suite ([605f1df](https://github.com/noonghunna/club-3090/commit/605f1df52e4f7bb2a85cd676ebe56827c163ef9d))
- docs: add WSL2/Windows from-scratch setup guide (#187) ([3c1a6e9](https://github.com/noonghunna/club-3090/commit/3c1a6e962a1206f920e28009c4055fa11f9dcc08))
- docs(README): add Benchmarks + Diagnostics sections ([37574fe](https://github.com/noonghunna/club-3090/commit/37574fe4c00a39059631069876e4131842588601))
- docs(diagnostics): redact internal paths in structured-cot-bench.md ([3b270b9](https://github.com/noonghunna/club-3090/commit/3b270b99a35636070cba0f15b25ae1cdec4715c1))
- docs: promote iq4ks-two-stage 🧪→⭐ (code, 200K) + BENCHMARKS row ([7e6eaf8](https://github.com/noonghunna/club-3090/commit/7e6eaf8f005a84ef968ead7a0138267298834706))
- docs(SINGLE_CARD): add measured two-stage TPS (~59/~98, code +35% vs MTP-only) ([b10096c](https://github.com/noonghunna/club-3090/commit/b10096cca016fe6e4782a7d7f83055801dcedf10))
- docs(SINGLE_CARD): mark the #167-blocked vLLM configs in "Pick a config" ([cb19d68](https://github.com/noonghunna/club-3090/commit/cb19d6829c49af606970676b2840fadefdcc36ed))
- docs(README): drop SGLang from the headline engine claims (blocked, not a route) ([678fd00](https://github.com/noonghunna/club-3090/commit/678fd006c5036ab930f3aaf3a32d0c996eb28170))
- docs(README): single-card "recommended" → llamacpp/default (was #167-blocked vllm/default) ([44c08b6](https://github.com/noonghunna/club-3090/commit/44c08b614668771a3cc637c7222197b90ab4b821))
- docs(DUAL_CARD): distinguish decode-concurrent vs long-prefill-overlap (#208) ([36767f1](https://github.com/noonghunna/club-3090/commit/36767f1dff66d1e7dac5e180a8b229144a935f32))
- docs(README): fix stale 'llama.cpp single = full 262K' → 200K in supported-models cell ([2a8357f](https://github.com/noonghunna/club-3090/commit/2a8357f2815423f3ae6ab0919c9c59211f870413))
- docs+registry: surface ik-llama on the single-card front door + fix stale max_ctx ([7f73361](https://github.com/noonghunna/club-3090/commit/7f733618e60899cb6878f16a5ba32b96daabd91c))
- docs(BENCHMARKS): refresh llamacpp/mtp row to the 200K thinking-off rebench ([2eca18d](https://github.com/noonghunna/club-3090/commit/2eca18d23399759cf38d08a28c49cbb4ecffa0cd))
- docs(#169 branch): fix stale 262K→200K cross-refs in single compose headers ([62a0f4b](https://github.com/noonghunna/club-3090/commit/62a0f4be63144dfe5d652861a650b7917cdc2f6f))
- docs: correct single-card llama.cpp/ik_llama ctx 262K -> 200K (shipped default) ([c7fc9ca](https://github.com/noonghunna/club-3090/commit/c7fc9ca638ab6b80a110fffff5637bfc0842aa4c))


### 🧹 Maintenance

- chore: retire the club-3090 pre-built vLLM image (workflow + docs) ([7003e61](https://github.com/noonghunna/club-3090/commit/7003e6141b8399fb2fe14019241f6f5d171e84a9))


### 🧹 Other

- Add profile-backed model weight fetch registry ([5f37ae6](https://github.com/noonghunna/club-3090/commit/5f37ae6d4d299e0ece942c6475d1b8ae7b275a4d))
- Generalize compose model preflight ([99d264b](https://github.com/noonghunna/club-3090/commit/99d264b2c460247091b8f10c4853e988f2a9ff90))
- Expose benchlocal reasoning suite ([caf6fc2](https://github.com/noonghunna/club-3090/commit/caf6fc2b723c46c70a6dcd38d2778f1d5e1e469c))



[Pin: `git checkout v0.8.5`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.4...v0.8.5)
## v0.8.4 — 2026-05-23


### ✨ Features

- feat(verify-stress): capture prefill throughput during NIAH rungs (#199) ([07d478c](https://github.com/noonghunna/club-3090/commit/07d478c1abfb9873cb106708ee05aa94473866f0))
- feat(eval): expose request-level thinking toggles (#196) ([#196](https://github.com/noonghunna/club-3090/pull/196) by @noonghunna)
- feat(scripts): pass --sampling-from-server through quality-test.sh + rebench-full.sh ([dd1f070](https://github.com/noonghunna/club-3090/commit/dd1f07062642e7a583b19c4e977885ea8404f404))
- feat(compose): expose sampling defaults via env (#194) ([#194](https://github.com/noonghunna/club-3090/pull/194) by @noonghunna)
- feat(setup): WEIGHTS=gguf to fetch the llama.cpp GGUF (not just the vLLM model) (#191) ([#191](https://github.com/noonghunna/club-3090/pull/191) by @noonghunna)
- feat(ik-llama): wire iq4ks-mtp + iq4ks-mtp-vision into launch.sh + switch.sh (#189) ([#189](https://github.com/noonghunna/club-3090/pull/189) by @noonghunna)
- feat(models): add ik_llama Qwen3.6-27B IQ4_KS composes — text 262K + vision 160K (#180) ([#180](https://github.com/noonghunna/club-3090/pull/180) by @noonghunna)


### 🐛 Bug fixes

- fix(rebench): basename model id for the aider/litellm step (ik_llama full-path id → 0/30) ([3b20ce3](https://github.com/noonghunna/club-3090/commit/3b20ce3c7cb53f49512f2af098fe175db5683d8b))
- fix(soak,preflight): recognize llama-cpp / ik-llama containers in autodetect (#403) ([d9fdab2](https://github.com/noonghunna/club-3090/commit/d9fdab296103e240527210fb5af131361fe07223))
- fix(compose): ik iq4ks-mtp header — record measured ceiling-ladder result (200K confirmed) ([1d93343](https://github.com/noonghunna/club-3090/commit/1d9334335f278dcef89f0b817815f243e9d42b57))
- fix(compose): lower single-card MTP CTX_SIZE default 262144 → 200000 (llama.cpp + ik_llama) ([2e45928](https://github.com/noonghunna/club-3090/commit/2e45928e4c455115f509555e54c6c0e6223499e4))
- fix(verify-stress): three live-caught bugs in ceiling ladder (#199) ([b84249c](https://github.com/noonghunna/club-3090/commit/b84249c805d7ce9f311e215f227e32049917ce87))
- fix(verify-stress): add CTX_SIZE-scaled ceiling ladder (#199) ([5a825a4](https://github.com/noonghunna/club-3090/commit/5a825a428a43bcd54fa1b6a3e9a91a2767c5be63))
- fix(report): PyYAML/idle-VRAM/P2P/redaction/kv-calc polish + review fixes (#178/#137) ([#192](https://github.com/noonghunna/club-3090/pull/192) by @noonghunna)
- fix(launch): point users at MODEL_DIR/.env when weights aren't found (#190) ([#190](https://github.com/noonghunna/club-3090/pull/190) by @noonghunna)
- fix(llamacpp): pin image to server-cuda-b9246 (rolling tag broke at b9282) (#188) ([#188](https://github.com/noonghunna/club-3090/pull/188) by @noonghunna)
- fix(launch): single-card default suggestion → llamacpp/default (#185) ([#185](https://github.com/noonghunna/club-3090/pull/185) by @noonghunna)
- fix(rebench): always capture sandboxed-pack logs to the per-tag results dir (#179) ([#179](https://github.com/noonghunna/club-3090/pull/179) by @noonghunna)


### 📝 Documentation

- docs: correct ik_llama verdict — ~18-20% FASTER than mainline, not a "tie" (#184) ([b7353da](https://github.com/noonghunna/club-3090/commit/b7353daa52f851e71ea2974b673ed1329372c234))
- docs: add @mgabor3141 X399/TR-1950X dual.yml row + pre-Zen2 CPU-IPC note (#178) ([6e49960](https://github.com/noonghunna/club-3090/commit/6e499609b4566830b603ec024cd311db0bbadcae))
- docs(CLIFFS): document llama.cpp "boots ≠ fills" false ceiling; 200K = max-safe single-card CTX_SIZE ([9be237d](https://github.com/noonghunna/club-3090/commit/9be237da7407478a61a5f6a7212ad686375f86d1))
- docs: QUALITY_TEST.md — fix stale pack-status (sandboxed packs now implemented) ([f6bdc06](https://github.com/noonghunna/club-3090/commit/f6bdc067dc8dc4992f2c67e23d28a8a9ab50a4eb))
- docs: document sampling/temperature eval options (#193/#194 + benchlocal #19/#21) ([9fd634a](https://github.com/noonghunna/club-3090/commit/9fd634a5b5ef13a902b201db60fd5a8bb666cef9))
- docs(single-card): strike Genesis-pinned vLLM rows (blocked by purged pin #167) ([a30bdfd](https://github.com/noonghunna/club-3090/commit/a30bdfd812a8fcd912b3764d49ba1e204351ace7))
- docs(upstream): correct the #40875 row (open tool-call-corruption bug, not "closed coexistence") ([25f130a](https://github.com/noonghunna/club-3090/commit/25f130a2868a1a79329baca8bbe3fca51035e313))
- docs: correct ik_llama claims to the matched-power tie (#184) ([c470d9a](https://github.com/noonghunna/club-3090/commit/c470d9a32dbcbb66b54a214a44abddaf11f8a80f))
- docs: surface WEIGHTS=gguf + switch.sh ik-llama paths (match #189/#191) ([412315d](https://github.com/noonghunna/club-3090/commit/412315d9ccf9fd251dfff3e3d3a88a0347d67315))
- docs(HARDWARE/FAQ): AMD-Vi IOMMU Xid 154 under TP=2 → iommu=pt fix (#178) ([fe86b72](https://github.com/noonghunna/club-3090/commit/fe86b72a73ec94e6a610711f33778465f8c004d1))
- docs: add ik_llama engine page + QUANTIZATION primer; surface IQK quants ([554b85b](https://github.com/noonghunna/club-3090/commit/554b85b8ea3cc7bdb3cb69a0a37f551870e74037))
- docs(BENCHMARKS): @duart dual NVLink Proxmox VFIO-passthrough, stock-upstream no-Genesis (disc #162) ([bc6e20b](https://github.com/noonghunna/club-3090/commit/bc6e20bb8e110372381f5dd930b1e111141e15f2))
- docs(BENCHMARKS): @mgabor3141 dual.yml — Z77/i7-3770K, PCIe 2.0 x4 slowest cross-card link (#178) ([626fa68](https://github.com/noonghunna/club-3090/commit/626fa68a7fa4be0a70f0e53cfe514e86c8e2d7ed))
- docs(mtp-vision): surface the -ub 512 → 192K context recipe in the compose header ([70bf7e7](https://github.com/noonghunna/club-3090/commit/70bf7e74be185a0f20a5d4cacd4c356aa7c4cf08))
- docs: cross-link the -ub vs ctx trade-off into SINGLE_CARD + CLIFFS + FAQ ([035261b](https://github.com/noonghunna/club-3090/commit/035261bc5831090dd2da4190e6262d4679336afd))
- charts: compose names on x-axis + description legend block below ([07c7cd0](https://github.com/noonghunna/club-3090/commit/07c7cd0222dc5ce646703137515a4aad2d0c8908))
- charts: tighten single-card label format (line 1 = variant + ctx, line 2 = modifier) ([9aa8fa7](https://github.com/noonghunna/club-3090/commit/9aa8fa71ab99306ba730d29686e5963a1ef1bebc))


### 🛠️ Scripts + tooling

- scripts: endpoint-first --url/--model/--engine for non-Docker engines (#174) ([#174](https://github.com/noonghunna/club-3090/pull/174) by @noonghunna)
- report.sh: capture image digest + OCI labels (build tag, upstream commit) ([78556f8](https://github.com/noonghunna/club-3090/commit/78556f88158be9e5baeda6fee03e15d5787077b0))


### 🧹 Maintenance

- chore(compose): drop accidentally-committed qwopus3.6-27b-v2 llama.cpp compose ([b8aeb93](https://github.com/noonghunna/club-3090/commit/b8aeb93333e904f2cef01069a0402b34aa8c731e))
- refactor(llamacpp): collapse single-card composes 3→2 (default = mtp alias) (#181) ([#181](https://github.com/noonghunna/club-3090/pull/181) by @noonghunna)


### 🧹 Other

- Fix verify-full to accept reasoning_content ([3a04ae5](https://github.com/noonghunna/club-3090/commit/3a04ae50843c9aa04c7e1f13e37c67de85586554))
- quality-test: respect explicit MODEL/--model, don't clobber from /v1/models (#177) ([#177](https://github.com/noonghunna/club-3090/pull/177) by @noonghunna)
- sglang: park EAGLE-3 path for Qwen3-Next (MTP wins everywhere) (#176) ([#176](https://github.com/noonghunna/club-3090/pull/176) by @noonghunna)
- quality-test: expose --timeout-per-case + bump aider-polyglot-30 to 3600s (#175) ([#175](https://github.com/noonghunna/club-3090/pull/175) by @noonghunna)
- sglang: experimental EAGLE-3 + Qwen3-Next dual-3090 path (Codex-led patch) ([941fa06](https://github.com/noonghunna/club-3090/commit/941fa0644ec3e98ee0fa0a190f87fdec3d923784))
- SINGLE_CARD: refresh Luce DFlash + PFlash watch-list (2026-05-20) ([f9f9640](https://github.com/noonghunna/club-3090/commit/f9f9640a5148df8c451cb99ac3f409a898830bda))
- AGENTS: pin engine images only when we vendor patches ([6810768](https://github.com/noonghunna/club-3090/commit/68107680e092cf04ee4bc3ab086687eed8b433fb))
- llama-cpp: document speed-vs-context trade-off + fix stale ub default ([1b2a76c](https://github.com/noonghunna/club-3090/commit/1b2a76ca897ae8df351989a585d54e9c3940e55e))
- llama-cpp: switch to rolling :server-cuda tag (no patches → no pin needed) ([4a53eda](https://github.com/noonghunna/club-3090/commit/4a53edab43cd649eaa1ac4c80a13bbb5a7b17437))
- llama-cpp: replace orphan llama-cpp:local with upstream pinned image (#170) ([c3e7c7e](https://github.com/noonghunna/club-3090/commit/c3e7c7ed8036810e0c172f8b1cd7332ac33ac924))
- gpu-mode status: probe :8020 + detect engine on :8030 ([db9c5e1](https://github.com/noonghunna/club-3090/commit/db9c5e1bb9bfd01bd37e4c23038c62805db40b26))



[Pin: `git checkout v0.8.4`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.3...v0.8.4)
## v0.8.3 — 2026-05-20


### 📝 Documentation

- docs: add LOCAL_AI_PRIMER.md — plain-English on-ramp for newcomers ([b07b2f9](https://github.com/noonghunna/club-3090/commit/b07b2f99e78809641427900044fa73cd41574c0f))


### 🧹 Other

- BENCHMARKS: add llamacpp/mtp + llamacpp/mtp-vision rows ([37c739b](https://github.com/noonghunna/club-3090/commit/37c739b4f9e37e3c3a5eb0fe51b5dd8e6b011abc))
- llama.cpp single: thinking-off policy alignment + MTP profile family ([ed15071](https://github.com/noonghunna/club-3090/commit/ed1507122cfd20627315de99d8258aa494f8cb4a))



[Pin: `git checkout v0.8.3`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.2...v0.8.3)
## v0.8.2 — 2026-05-19


### ✨ Features

- feat(pull): v0.8.2 STEP V5 — recommend UX + report-a-failed-pull doc + §9-reconciliation ([c5b5e9b](https://github.com/noonghunna/club-3090/commit/c5b5e9b27e24c04a880a0504b7497e266c2c8044))
- feat(nvlink): auto-detect NVLink on N-GPU topologies; add detection to multi4 + gemma-4-26b dual ([8f8ec1c](https://github.com/noonghunna/club-3090/commit/8f8ec1cebe375cf687550ce1724d1545386f36e4))
- feat(pull): v0.8.2 STEP V4 — optional whichllm hw-detect subprocess (CONTRACT-3, hw-detect-only) ([3917728](https://github.com/noonghunna/club-3090/commit/39177282b793549e6e4f2ac960358f0204c9cc5e))
- feat(switch): v0.8.2 STEP V3 — switch.sh ↔ compose_registry parity (CONTRACT-2b-ii) ([e6503bc](https://github.com/noonghunna/club-3090/commit/e6503bc046e569a7d6adac46dc768418bd14f0a8))
- feat(pull): v0.8.2 STEP V3 — arch-registry expansion + chat-template attribution/drift_guard ([999c93f](https://github.com/noonghunna/club-3090/commit/999c93fe8c3629b484d5901de7e58dda84ad39b4))
- feat(pull): v0.8.2 STEP V2 — surface pointer + --submit-last/--submit (gh + gh-less, consented, F5 reuse) ([e1cdcb5](https://github.com/noonghunna/club-3090/commit/e1cdcb53c7c9ff32e5eb101df15944d0f99747d2))
- feat(pull): v0.8.2 STEP V1 — capture-on-hard-block pt1-gate emitter + BaseCaptureBundle protocol lift ([20f1557](https://github.com/noonghunna/club-3090/commit/20f1557d2992fa2d0362e0e95ee9b9264199cc38))
- feat(report): lspci PCIe/P2P diagnostics subsection (LnkSta/ACS/topology) (#148) ([af2e45a](https://github.com/noonghunna/club-3090/commit/af2e45ae96376a781b15f9cf8c6896e1b3ecf5ae))


### 🐛 Bug fixes

- fix(pull): v0.8.2 STEP V5 — recommend must not label a fits-clean model "DOES NOT FIT" ([26949d7](https://github.com/noonghunna/club-3090/commit/26949d7fa845979f2234a961abb53b3fedef3062))
- fix(pull): v0.8.2 STEP V3 — deliver CONTRACT-2's engine-supported broadening (TRC two-class) ([d78b9a9](https://github.com/noonghunna/club-3090/commit/d78b9a94963c581061c01b413827630cd65aafdd))
- fix(pull): v0.8.2 STEP V2 — gh-less issue body must not carry the absolute capture path ([52451ca](https://github.com/noonghunna/club-3090/commit/52451ca0b0b190eb6c194917f9aa7a0dba8155e0))
- fix(launch): force LC_NUMERIC=C so the VRAM-budget printf survives comma-decimal locales (#159) ([186dc93](https://github.com/noonghunna/club-3090/commit/186dc93fae60d7047a790033176f1c3c2e0bd54a))
- fix(deriver): correct stale "GGUF not supported until v0.8.1" message — now misleading post-v0.8.1-ship ([344ab87](https://github.com/noonghunna/club-3090/commit/344ab87dd3723cf0fc30834141c2ccb17f25f507))


### 📝 Documentation

- docs(architecture): bring current-state docs up to v0.8.2 (recommend / submit on-ramp / arch-registry / hwdetect) ([c5c8f46](https://github.com/noonghunna/club-3090/commit/c5c8f469b09ef17252cf2a4fd0a587ae9e9a2adf))
- docs(generator): state plainly that generated-compose capacity is the reference profile's, NOT fit-adapted ([247b1dc](https://github.com/noonghunna/club-3090/commit/247b1dcfe859f0da439d1bc41d21cd3e9efb8970))
- docs(pull): v0.8.2 STEP V6 — correct §9/headline to the true bundled release scope ([b791271](https://github.com/noonghunna/club-3090/commit/b79127176f34f67258e0dc50b1992032fa1c653e))
- docs: fix duplicate MULTI_CARD.md entry in docs index ([966a8d1](https://github.com/noonghunna/club-3090/commit/966a8d142f0c66f9a5ccde3d9adca39b575e5482))
- docs: reorder docsindex (GSD first), add FAQ TOC + promote troubleshooting ladder, add tool-calling example ([a891b39](https://github.com/noonghunna/club-3090/commit/a891b3921f8fd598237d4649b68dd552419583e8))
- docs: add GETTING_STARTED.md, Gemma 4 model READMEs, restructure main README with quick start first ([6368bae](https://github.com/noonghunna/club-3090/commit/6368bae648684c6e2c9645dc96bcf5aa7f5d1b05))
- docs: fix stale NVLINK_MODE comment, INTERNALS.md cliff status, and dead companion repo link ([28bd0e8](https://github.com/noonghunna/club-3090/commit/28bd0e89703b1c5052990dd071d4debb758867ce))
- docs(container-runtimes): Proxmox passthrough — NVLink is the fragile path, not Proxmox (#161) ([3f066a0](https://github.com/noonghunna/club-3090/commit/3f066a044dceb918709fa32a931511980b2cb0fc))
- docs(benchmarks): add @hlo-world dual-3090 PCIe x4 dual-dflash-noviz row (#158) ([135f2c4](https://github.com/noonghunna/club-3090/commit/135f2c48fd25b782a7f5c74b4ca828cb4682f812))
- docs(upstream): froggeric v19 re-eval PASSED — ADOPTED (#150) ([ec1fd65](https://github.com/noonghunna/club-3090/commit/ec1fd652e8b02aa1f752d581f6e8c1fd5fdef0f3))


### 🧹 Maintenance

- chore(chat-template): re-vendor latest froggeric Qwen3.6 template for re-eval (#150) ([8a9ea6c](https://github.com/noonghunna/club-3090/commit/8a9ea6ca45489ad8520d65a097203d4da1d78989))



[Pin: `git checkout v0.8.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.1...v0.8.2)
## v0.8.1 — 2026-05-17


### 🐛 Bug fixes

- fix(patch-attribution): register vendored gemma-4-31b pr41800 overlay (follow-up to #153/#154) ([b4b20ff](https://github.com/noonghunna/club-3090/commit/b4b20ff7b64394a4dbf9a4303c8bec9da95fc54f))
- fix(gemma-4-31b): vendor missing vllm-pr41800 overlay into the model tree (closes #153) ([9c79192](https://github.com/noonghunna/club-3090/commit/9c7919253d01615b9e1d54b31eacc08540bbb6fd))
- fix(pull): argparse usage errors exit 64, not 2 — distinguishable from honest hard-stop (#370) ([820eb38](https://github.com/noonghunna/club-3090/commit/820eb3845c2ed442e88be7312efc524e277094e5))


### 📝 Documentation

- docs(examples): correct "thinking on by default" — shipped composes set enable_thinking=false (#372) ([46bb271](https://github.com/noonghunna/club-3090/commit/46bb271737db263ad225b1fb10c3dd36b5aa389f))
- docs(hardware): newer-driver 3090 caps long-text.yml at MAX_MODEL_LEN=105000 (#149) ([b0774f9](https://github.com/noonghunna/club-3090/commit/b0774f953b24da40c9a4f8b8a79aa1c0f0fc735f))
- docs: fix v0.8.0 docs-fidelity gaps (trc-ack first-run heads-up, exit-code honesty, GGUF message claim) ([78a7dee](https://github.com/noonghunna/club-3090/commit/78a7dee2478e1d86805bf90371f6e586eb482e7e))
- docs: cross-link the v0.8.0 universal pull flow from the existing user guides ([afe56f7](https://github.com/noonghunna/club-3090/commit/afe56f763fccec340b693ed765879eaffcbcfd6f))



[Pin: `git checkout v0.8.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.8.0...v0.8.1)
## v0.8.0 — 2026-05-17


### ⚠️ Cliffs, gotchas, regressions

- v0.8.0 Pull-Gate P4-fix: price Tier-1 curated via curated-exact kv-calc spec, not generic-dense (+ non-mocked regression test) ([087a8ea](https://github.com/noonghunna/club-3090/commit/087a8ea6929144ca64b58d499161087111a290ab))


### 🐛 Bug fixes

- fix(verify-full): warm engine before scored checks (closes #352) ([c595496](https://github.com/noonghunna/club-3090/commit/c5954964c5ffa68a8997866296ec83aa349d9219))


### 📝 Documentation

- docs(tq3-mtp): add missing 04-gemma-vs-qwen.png chart ([da9ef5e](https://github.com/noonghunna/club-3090/commit/da9ef5eb108ed01aa436444e4708ba329e8e7662))
- docs: UPSTREAM Gemma4 TurboQuant row — exact config.py:101 mechanism + fix-PR set ([fd8695f](https://github.com/noonghunna/club-3090/commit/fd8695f1ab64082be8818bd72a72ea2d3f710cca))
- docs+hygiene: track Gemma4 native-TurboQuant upstream blocker; gitignore new MoE cache dirs ([f812715](https://github.com/noonghunna/club-3090/commit/f812715d3e8afce1f79969fb76e5ed600a337122))
- docs(KERNEL_MATRIX): add Kernel Selection Philosophy section ([287c766](https://github.com/noonghunna/club-3090/commit/287c76617d5a3432f04425e876889ed6e43b7891))


### 🧹 Other

- Merge PR #147: v0.8.0 — Universal pull (evaluate & serve any safetensors HF model) ([#147](https://github.com/noonghunna/club-3090/pull/147) by @noonghunna)
- v0.8.0 [docs] PULL.md Quickstart (command-first, top-of-doc) + ARCHITECTURE one-liner: stage names are internal, users run one command ([bef766d](https://github.com/noonghunna/club-3090/commit/bef766d4ae2c5a03958c5da3d79bfa6a92ab01dd))
- v0.8.0 [review] pre-tag fixes: scrub internal-path leaks from shipped source + make .pull-captures-corpus tests CI-safe (skip-when-absent) ([49d9bb4](https://github.com/noonghunna/club-3090/commit/49d9bb4313a97d3cacd6cafdaebc5c2903fc4bfb))
- v0.8.0 [docs] ARCHITECTURE.md: add the universal pull→gate→emit→loop pipeline to the mental model + scripts tree (current-state, was stale for v0.8.0) ([1cdda19](https://github.com/noonghunna/club-3090/commit/1cdda195a77558a5cdef166fb7d184538b773140))
- v0.8.0 [UX] §7 two doc tracks: docs/PULL.md (user front-door) + docs/README.md (track spine) + README migration nudge ([a0b3b5c](https://github.com/noonghunna/club-3090/commit/a0b3b5c8b448a028f6037efeb610d4a53da18881))
- v0.8.0 [F] F8-fix: widen §6.1 Tier-1 OOM signature + pt3.actual regexes to real vLLM v0.21.0+ KV-cache-too-large phrasing — on-rig F8 caught classic-torch-only regexes miss the common KV-prediction failure ([f92624d](https://github.com/noonghunna/club-3090/commit/f92624d9a78c18f5b92257a553abdf07e8071dcf))
- v0.8.0 [F] F7: docs/LOOP.md contributor doc (Loop phase, grounded in shipped F1–F6) + CONTRACT-5(i) risk note ([a8b30d6](https://github.com/noonghunna/club-3090/commit/a8b30d67072fe13bad7810c7ef751fc45c369c2f))
- v0.8.0 [F] F6: CONTRACT-5 mandatory content-hash kv_calc_version (G2) + G1 topo-verify + L2 fixture sync ([1ac0481](https://github.com/noonghunna/club-3090/commit/1ac048189d02ccf709942b1c066737f5d9c29e8e))
- v0.8.0 [F] F5: §6.3 canonical-tuple-hash dedup + bounded label scheme + collision-safe submit path (CONTRACT-4) ([5de7224](https://github.com/noonghunna/club-3090/commit/5de7224a731bfefb70cda038cdd8bf3d0d48915d))
- v0.8.0 [F] F4: §6.2 inbound-trust pipeline raw→candidate→validated→Tier-1 + CONTRACT-3a derived-deferral (CONTRACT-3) ([d758f08](https://github.com/noonghunna/club-3090/commit/d758f08fce86d81d80370ad037ce12e2edc54339))
- v0.8.0 [F] F3: G6-A 3-part additive [E] touch (pt1.predicted_b_breakdown, pt3.failure_log_excerpt+actual, container-log capture) + §6.1 Tier-1 (CONTRACT-2) ([b100979](https://github.com/noonghunna/club-3090/commit/b1009793f26f38370ba2a013ed93d2b6044e0b59))
- v0.8.0 [F] F2: §6.1 Tier-2 semantic-fingerprint classifier + Appendix A seed DB (CONTRACT-2 Tier-2) ([9f80d29](https://github.com/noonghunna/club-3090/commit/9f80d29fbe63cd9302221a7d182693b5f803ca82))
- v0.8.0 [F] F1: FInput capture-bundle reader + schema-1 validation + key-normalization (CONTRACT-1) ([1491cbc](https://github.com/noonghunna/club-3090/commit/1491cbc7afaa48df924e2ea27446b7dc3b782c42))
- v0.8.0 [E] E-outcome-fix: honest 3-state manifest outcome (partial-success != failed) — §6.2 partial is a capability-scoped success ([71148d6](https://github.com/noonghunna/club-3090/commit/71148d6054b4616ada57654b7c405cb0c0d50cc6))
- v0.8.0 [E] E3/E4-fix: boot lifecycle as context manager (server stays up for smoke+capture, teardown on ctx-exit) — on-rig E5 caught teardown-in-finally-before-smoke ([f7c405a](https://github.com/noonghunna/club-3090/commit/f7c405a06d4c8c2ef349533d5d9e6ee59455a073))
- v0.8.0 [E] E3-fix: smoke probes the real served-model-name (not literal "derived") + capture failure detail — on-rig E5 caught red-smoke-on-healthy-boot ([16a1e4d](https://github.com/noonghunna/club-3090/commit/16a1e4d944992682ac5c8db9b8f7482730e3b9e6))
- v0.8.0 [E] E2-fix-2: verify *.safetensors against HF API lfs.sha256 (not Xet-redirect-fragile HEAD x-linked-etag) — on-rig E5 caught false no-etag ([3ae74bf](https://github.com/noonghunna/club-3090/commit/3ae74bfdcfc9ddc4378003c04180d934282b8482))
- v0.8.0 [E] E2-fix: download via hf CLI subprocess (not huggingface_hub lib-import) — on-rig E5 caught ModuleNotFoundError ([806a298](https://github.com/noonghunna/club-3090/commit/806a2985226cd1c6ab9f726882e5a610ba2da69f))
- v0.8.0 [E] E5(docs): docs/PULL_EMIT_DERIVED.md (+ private ledger/recon-checklist updates) ([d134d5a](https://github.com/noonghunna/club-3090/commit/d134d5a5fcc2b509e7e259430954c192d18bea44))
- v0.8.0 [E] E4: post-[C1] derived-[E] orchestration + trigger semantics + override force-capture (pt5) ([2ed18aa](https://github.com/noonghunna/club-3090/commit/2ed18aad3fd1f648d4a143d91e9e86d97b785f08))
- v0.8.0 [E] E3: derived boot (HF_HOME mount) + 4 §6 capture emitters + manifest + derived smoke floor ([f327887](https://github.com/noonghunna/club-3090/commit/f327887c3926b8c119afd1d4883f64f40e1b83a6))
- v0.8.0 [E] E2: HF download stage (download_set allowlist + x-linked-etag SHA, no-etag fail-closed, atomic staging) ([7a2ec86](https://github.com/noonghunna/club-3090/commit/7a2ec8664052044677c1724cc46ea78a7cd2988e))
- v0.8.0 [E] E1: generate_from_profile + derived-vllm template + EInput + CONTRACT-5 gate ([411c84f](https://github.com/noonghunna/club-3090/commit/411c84fd8ae692acd99824754b292f387ecf9486))
- v0.8.0 Pull-Gate P5: docs/PULL_GATE.md (two-path model, 6-stratum taxonomy, §4.1 [C1], hardware-SM) ([2582438](https://github.com/noonghunna/club-3090/commit/2582438d0202b0082464cca0bbb1dbee46d2725c))
- v0.8.0 Pull-Gate P4: stratum-5 + [C1] §4.1 total fn + stratum-6 [D] dry-run + pull orchestrator + exhaustive test-pull.sh ([adf7a3b](https://github.com/noonghunna/club-3090/commit/adf7a3bf13e424e96ffb510d318faaf016ebf975))
- v0.8.0 Pull-Gate P3: stratum-2 precondition + [C0] engine-support/runtime/hardware gate + [C2a] disk ([4a1d385](https://github.com/noonghunna/club-3090/commit/4a1d3857f25de46c60ff8c0b7f566733f32a2a6f))
- v0.8.0 Pull-Gate P2: transformers deriver + ModelProfile/confidence + variant-scoped hf_repos schema ([818b79c](https://github.com/noonghunna/club-3090/commit/818b79ccb523aca5034fefe4abddebf5c697dab2))
- v0.8.0 Pull-Gate P1: kv-calc generic-dense family + eligibility predicate + raw_verdict adapter ([1bafcfe](https://github.com/noonghunna/club-3090/commit/1bafcfe4a008c8d4e89763d872a99618e3853112))
- v0.8.0: doc generated composes are not relocatable (run with --project-directory) ([a2fc05e](https://github.com/noonghunna/club-3090/commit/a2fc05e1c873ff4a6a3bc97de7df1685b41e5006))
- v0.8.0 STEP 5: COMPOSE_GENERATOR.md + PATCH_POLICY.md (#141 contributor contract) ([9546f99](https://github.com/noonghunna/club-3090/commit/9546f99303bfcd907618d7778cf36237c33b858e))
- v0.8.0 STEP 3+4: compose generator + 5-triple golden-parity test (#141) ([6d7a043](https://github.com/noonghunna/club-3090/commit/6d7a043d907aedab88cc10c8b97bea75a2c4a81d))
- v0.8.0 STEP 2: extract patch_attribution.py (sound body-only reaches(), test imports it) ([60f3983](https://github.com/noonghunna/club-3090/commit/60f39832834051a294deb445bfc62d5ca90d0486))
- v0.8.0 Phase A-prime: enrich patch/profile data for #141 generator (compose_service_template, genesis_equipped, delivery metadata, drift_guards, drafter/model_slug/trc fold-ins) ([9f23736](https://github.com/noonghunna/club-3090/commit/9f23736f014dbbea74b56a4287836019d0315fb9))
- Add v0.8 Phase A patch attribution data ([91a9622](https://github.com/noonghunna/club-3090/commit/91a9622619ba2b1360676a95e412f30d3e975d7c))



[Pin: `git checkout v0.8.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.7.4...v0.8.0)
## v0.7.4 — 2026-05-15


### 🐛 Bug fixes

- fix(vllm-pr35936): make overlay tolerate bf610c2f upstream drift (closes #144) ([421114b](https://github.com/noonghunna/club-3090/commit/421114b9ddb47288365d3c9e27931671a9755a47))


### 📝 Documentation

- docs(BENCHMARKS): @OVDEN13 dual.yml — PCIe Gen 4 x4+x8 asymmetric (#142) ([77802a3](https://github.com/noonghunna/club-3090/commit/77802a3d8ee18bfa72a0a929ba1e22de661d22eb))


### 🧹 Maintenance

- test(launch): re-align engine pin expectations after revert ([e7bca8e](https://github.com/noonghunna/club-3090/commit/e7bca8e035d03240d791626631bdaf7c2c2182fe))


### 🧹 Other

- Reapply "fix(qwen3.6-27b): route non-TQ3 composes to vllm-nightly-clean" ([d780410](https://github.com/noonghunna/club-3090/commit/d7804107c96f04fc0008dbab84332c2438349aa4))
- Revert "test(launch): re-align engine pin expectations after revert" ([0c4260f](https://github.com/noonghunna/club-3090/commit/0c4260f53d5c84da51d758de9c5c2d1d2d99800c))
- Revert "fix(qwen3.6-27b): route non-TQ3 composes to vllm-nightly-clean" ([d32e168](https://github.com/noonghunna/club-3090/commit/d32e168a89f21af0c4c9d447ea196efd0b2e42b6))



[Pin: `git checkout v0.7.4`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.7.3...v0.7.4)
## v0.7.3 — 2026-05-15


### ✨ Features

- feat(report): surface kv-calc calibration verdict ([#143](https://github.com/noonghunna/club-3090/pull/143) by @noonghunna)
- feat(kv-calc): model v0.7.3 MoE architectures ([39e1873](https://github.com/noonghunna/club-3090/commit/39e18733aa8f14c83a1f76d5bed23156fda61568))
- feat(gemma-4-26b-a4b): AWQ + MTP n=4 — +12% narr / +49% code over no-MTP baseline ([6dc9a0d](https://github.com/noonghunna/club-3090/commit/6dc9a0dce1b4ecef787e50808a8a15439cabe209))
- feat(qwen-35b-a3b): preview-MTP compose + bench row — MTP measured SLOWER on MoE ([e1d44bd](https://github.com/noonghunna/club-3090/commit/e1d44bd732cef0757b8d3f0f872b5b0a1a4fe5cc))
- feat(vllm-pr41800): vendor truncate_prompt_tokens overlay across all pre-fix engines (closes #139) ([1d7aad1](https://github.com/noonghunna/club-3090/commit/1d7aad112c097709d954750ab0e725a785ad062a))
- feat(gemma-4-26b-a4b): AWQ path via vLLM PR #40886 overlay ([0053444](https://github.com/noonghunna/club-3090/commit/0053444e84f80ce9f3fb910435c8d627591f59ed))
- feat(estate): add parallel boot mode ([99328b4](https://github.com/noonghunna/club-3090/commit/99328b4cda7ec9efc723a001295525a6d1f86e2a))
- feat(moe): add dual-card composes for Gemma 26B-A4B + Qwen 35B-A3B preview ([2d1b1dc](https://github.com/noonghunna/club-3090/commit/2d1b1dc347c3897f8b902f7ab60c8bd9c97abbeb))
- feat(moe): wire Gemma 4 26B-A4B + Qwen 3.6 35B-A3B composes through fits() ([f7f6f44](https://github.com/noonghunna/club-3090/commit/f7f6f444b9e937396c3de70df7dd6a5b957be80b))
- feat(profiles): split engine-pin policy by Genesis dependency ([15eda8a](https://github.com/noonghunna/club-3090/commit/15eda8a823dd273ee9b238369cba365021b61a29))
- feat(profiles): add Gemma 4 26B-A4B ModelProfile + num_global_kv_heads field ([abf0e32](https://github.com/noonghunna/club-3090/commit/abf0e327f9b877f989fe16c88bda1a457c144e0a))
- feat(profiles): add Qwen 3.6 35B-A3B ModelProfile (MoE schema extensions) ([9378714](https://github.com/noonghunna/club-3090/commit/937871492ae08b58b041a1fded41ab793f0c8549))


### 🐛 Bug fixes

- fix(gpu-mode): mode_off tears down estate-managed instances ([9cd854d](https://github.com/noonghunna/club-3090/commit/9cd854dbcb9b8b215876e0f88443c269072b93b9))
- fix(qwen3.6-27b): route non-TQ3 composes to vllm-nightly-clean ([3b2d940](https://github.com/noonghunna/club-3090/commit/3b2d940d26ec2ffe6daf631e77986898c1d2849d))
- fix(gemma-4-31b): route default/bf16 composes to vllm-nightly-clean ([cf0451a](https://github.com/noonghunna/club-3090/commit/cf0451a7ad5c56bd7b63327aac7178df70cba1fb))
- fix(engines): vllm-nightly-mtp anchors to 01d4d1ad (Sander v7.72.2 PROD pin) ([87f0a0c](https://github.com/noonghunna/club-3090/commit/87f0a0c528473a225f06997bdcb9b79fefa13b04))


### 📝 Documentation

- docs(soak-test): clarify PASS verdict semantics — closes #140 ([9a039d8](https://github.com/noonghunna/club-3090/commit/9a039d8c922d3141102e8244d5468e8de46c6674))
- docs(UPSTREAM): add PR #41800 truncate_prompt_tokens row ([273c017](https://github.com/noonghunna/club-3090/commit/273c017646087fe508626be7ecea5e2106be54be))
- docs(README): add v0.7.3 MoE models to Supported Models table ([e49c939](https://github.com/noonghunna/club-3090/commit/e49c9397481b5fba226323b59c4fa37bdc2aeeab))
- docs(BENCHMARKS): Gemma 4 26B-A4B AWQ first row + AutoRound row demoted ([92b69bd](https://github.com/noonghunna/club-3090/commit/92b69bd220ce8360d2dfd5fdcf89d26ee2264791))
- docs(BENCHMARKS): add v0.7.3 MoE preview section ([bdfb939](https://github.com/noonghunna/club-3090/commit/bdfb939edd98c3872439a7a05dcde13cce7ccaa2))
- docs(HARDWARE): add note on PCIe Gen 3 + older CPU TP=2 headwind ([8cf38b0](https://github.com/noonghunna/club-3090/commit/8cf38b05906e3954405af3db09a822ac87a25ae5))
- docs(KERNEL_MATRIX): add KV Cache Impact subsection ([1a233cd](https://github.com/noonghunna/club-3090/commit/1a233cd9fd05a6ec51adfadae79813bc80cea4b0))
- docs: add KERNEL_MATRIX.md (attention backend + engine support matrix) ([97195fe](https://github.com/noonghunna/club-3090/commit/97195fe443770bc8adc883755fd3baf9933df874))
- docs(kv-math): extend k_v_tensors=N notation to sliding-KV formulas ([b1c68b4](https://github.com/noonghunna/club-3090/commit/b1c68b4fe3211af3442cd3bb7e9fd011e30e5554))
- docs(kv-math): tighten k_v_tensors notation across all 4 formulas ([54d8bf0](https://github.com/noonghunna/club-3090/commit/54d8bf0b3e2b322dbd67e6939ff9f9995c642437))
- docs(kv-math): third-pass Grok polish ([67de3ec](https://github.com/noonghunna/club-3090/commit/67de3eca3eb4b75b43fd0f83d2ed304976b3f1b5))
- docs(kv-math): second-pass Grok polish ([78f94ca](https://github.com/noonghunna/club-3090/commit/78f94cacf006064f68d945122907d30be8723eec))
- docs(kv-math): address Grok review feedback ([3114399](https://github.com/noonghunna/club-3090/commit/31143999837639b5a7d492d2f2b64e164787bcfe))
- docs(kv-math): config-verify Qwen 35B-A3B + Gemma 26B-A4B MoE sections ([6ec6a67](https://github.com/noonghunna/club-3090/commit/6ec6a6761f36cca44ea819434be7205bcb6fdbc6))


### 🧹 Maintenance

- test(launch): align engine pin expectations ([127f4f6](https://github.com/noonghunna/club-3090/commit/127f4f6d8fe104a954b7865a4d7550017a1c629b))



[Pin: `git checkout v0.7.3`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.7.2...v0.7.3)
## v0.7.2 — 2026-05-15


### ✨ Features

- feat(launch): add hardware topology advisor ([d116ba9](https://github.com/noonghunna/club-3090/commit/d116ba9ba3442482e0005bab9067d304b40e5e24))



[Pin: `git checkout v0.7.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.7.1...v0.7.2)
## v0.7.1 — 2026-05-15


### ✨ Features

- feat(bench): surface prompt processing throughput ([2a148d7](https://github.com/noonghunna/club-3090/commit/2a148d702b9415129d4c4ec9d3e7d30765927aa4))
- feat(llamacpp): expose batch tuning knobs ([02249ab](https://github.com/noonghunna/club-3090/commit/02249ab1939f354ac062d343efefe32677203174))


### 🐛 Bug fixes

- fix(ci): simplify vllm image workflow, drop smoke-gate (#135) ([ce2617e](https://github.com/noonghunna/club-3090/commit/ce2617e0bc0f56d42caf64e96847d966380be80c))


### 📝 Documentation

- docs(upstream): PR #42102 closed-as-slop; local overlay permanent ([57eb269](https://github.com/noonghunna/club-3090/commit/57eb269cd70935fc3069b85e46ead8f0f0af13dc))



[Pin: `git checkout v0.7.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.7.0...v0.7.1)
## v0.7.0 — 2026-05-14


### ✨ Features

- feat(scripts): add diagnose-profile triage ([c2adb39](https://github.com/noonghunna/club-3090/commit/c2adb3970dbdcb3bf227cfc7a1ac58a2de3930a4))
- feat(compose): use profile-sourced vllm image pins ([e6e33ab](https://github.com/noonghunna/club-3090/commit/e6e33ab37235cdfa2d47987e16e00d617564e55d))
- feat(launch): export profile vllm pins ([c306383](https://github.com/noonghunna/club-3090/commit/c3063838bfde3f7811db3edbb9541814aea8f09d))
- feat(profiles): resolve vllm nightly pins ([40f1ef7](https://github.com/noonghunna/club-3090/commit/40f1ef78f8e3ab80a5424ce196c7715df85a0d1a))
- feat(launch): add estate planner orchestration ([c9b153f](https://github.com/noonghunna/club-3090/commit/c9b153f91f3dd4a076395008ad3bfecdd226a452))
- feat(launch): validate single-model profiles ([a142b1c](https://github.com/noonghunna/club-3090/commit/a142b1ce1085c78e8752fa52718af66f7a49f237))
- feat(compat): add profile validator and estate self-test ([6581ccc](https://github.com/noonghunna/club-3090/commit/6581ccca9e8613594dba876ba2472e78d48c9eed))
- feat(compose): accept ESTATE_GPUS and ESTATE_PORT overrides ([a57596e](https://github.com/noonghunna/club-3090/commit/a57596e0764babc6fe91e96af8b6dd746da45e09))
- feat(profiles): ship v0.7.0 data layer ([69825d7](https://github.com/noonghunna/club-3090/commit/69825d7dae0fe1387a04879b31e0d225143b3684))


### 🐛 Bug fixes

- fix(tools): resolve profile image pins in audit ([98535dc](https://github.com/noonghunna/club-3090/commit/98535dc81453e54be03a1f5915bb2367ebab5c27))
- fix(tools): bump engine nightly profiles ([d1acde0](https://github.com/noonghunna/club-3090/commit/d1acde0b28eccb123338d2a9d94e4ef6ff75cc4b))
- fix(ci): keep vllm base arg in image metadata ([1abe65f](https://github.com/noonghunna/club-3090/commit/1abe65fe2810be594d6890ce0f26a3f0a554075f))
- fix(launch): persist estate source of truth ([52e4347](https://github.com/noonghunna/club-3090/commit/52e43470c6ee111dfa97be81e13e229ede715073))


### 📝 Documentation

- docs: document profile-sourced vllm pins ([86445be](https://github.com/noonghunna/club-3090/commit/86445be3e8c24ad829d45c4f1702a0bccf27e4dc))
- docs: document club vllm image pin ([2ae8303](https://github.com/noonghunna/club-3090/commit/2ae8303833497f20d4079a12226ca23c83f71337))
- docs: expand KV_MATH + add ADDING_MODELS workflow ([1f8aaa2](https://github.com/noonghunna/club-3090/commit/1f8aaa2acc72a7cff763fa81ae938d552fffffb2))
- docs(hardware): clarify 3090 stock TDP varies by board SKU ([0d59f94](https://github.com/noonghunna/club-3090/commit/0d59f949e472095e3ecb83ce133eb103d10588d9))


### 🧹 Maintenance

- chore(vllm): use club3090 image in composes ([aebc4f3](https://github.com/noonghunna/club-3090/commit/aebc4f321c3536943bfbd554d2c21ed6824742f9))
- chore(ci): build club vllm image ([e88a2a8](https://github.com/noonghunna/club-3090/commit/e88a2a8d21efd3556739fcb0fb1a26327b7d38cd))
- refactor(kv-calc): consume profile data ([9ccde62](https://github.com/noonghunna/club-3090/commit/9ccde62abe360bfb9170fc88102623dc5e87597e))


### 🧹 Other

- Revert "chore(vllm): use club3090 image in composes" ([c7c40bd](https://github.com/noonghunna/club-3090/commit/c7c40bdf1232ec2a2f8e5b1d98249df33026f46b))



[Pin: `git checkout v0.7.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.6.3...v0.7.0)
## v0.6.3 — 2026-05-14


### ✨ Features

- feat: unify dual-card composes with NVLink auto-detection ([e00626a](https://github.com/noonghunna/club-3090/commit/e00626a50e92fe44855c410b86ae3f33ace82f29))


### 🐛 Bug fixes

- fix(scripts): report.sh shows human-readable version via git describe ([0f0a9c8](https://github.com/noonghunna/club-3090/commit/0f0a9c84c513392d889dbf51d05c5edb1f4ba649))


### 📝 Documentation

- docs: cross-rig data — eddie 3090/3090Ti power-cap + alanspires 6×3090 VFIO ([e41323f](https://github.com/noonghunna/club-3090/commit/e41323ffa9c471c6f4d9b771bbb94ff784235342))


### 🧹 Other

- Merge PR #128: unify dual-card composes with NVLink auto-detection ([#128](https://github.com/noonghunna/club-3090/pull/128) by @noonghunna)



[Pin: `git checkout v0.6.3`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.6.2...v0.6.3)
## v0.6.2 — 2026-05-14


### 🐛 Bug fixes

- fix(launch): project TP greater than four ([98f0406](https://github.com/noonghunna/club-3090/commit/98f0406d0f265767b4a6712a1eba293b1e2dc889))



[Pin: `git checkout v0.6.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.6.1...v0.6.2)
## v0.6.1 — 2026-05-14


### ✨ Features

- feat(launch): add hardware-aware launcher ([5882bbe](https://github.com/noonghunna/club-3090/commit/5882bbef6f5ed7e8ceea450fa3a6b167a1bf4926))
- feat(tools): extend kv-calc.py to multi-model (Qwen 3.6 + Gemma 4 31B) ([0d48dac](https://github.com/noonghunna/club-3090/commit/0d48dac818ba889f74b74df1c454bb961a123c37))


### 📝 Documentation

- docs: update launch.sh references for v0.6.1 wizard flow ([e299e70](https://github.com/noonghunna/club-3090/commit/e299e70451c8d146214a6560e582d0e174dd0ebc))


### 🧹 Other

- Merge codex/v0.6.1-launch into master ([056dcb6](https://github.com/noonghunna/club-3090/commit/056dcb643914fee6169b02b89cb420b038c29b0f))



[Pin: `git checkout v0.6.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.6.0...v0.6.1)
## v0.6.0 — 2026-05-13


### ✨ Features

- feat(scripts): add hardware-aware setup picker ([12a33fb](https://github.com/noonghunna/club-3090/commit/12a33fbdd1b6422429521f887d9f21c2e3da793d))


### 🐛 Bug fixes

- fix(launch): exit cleanly on stdin EOF in wizard prompts ([e05f196](https://github.com/noonghunna/club-3090/commit/e05f1969bcf57547a17cd963a1f21435de80815b))



[Pin: `git checkout v0.6.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.5.4...v0.6.0)
## v0.5.4 — 2026-05-13


### 🐛 Bug fixes

- fix(scripts): make submit-bench issue-first ([22bf2e9](https://github.com/noonghunna/club-3090/commit/22bf2e9398c7907aae6b62809bde30e111e4a700))



[Pin: `git checkout v0.5.4`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.5.3...v0.5.4)
## v0.5.3 — 2026-05-13


### ✨ Features

- feat(scripts): add submit-bench flow ([ef77032](https://github.com/noonghunna/club-3090/commit/ef770322f43724f612a80393f547e5da218b5bf7))



[Pin: `git checkout v0.5.3`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.5.2...v0.5.3)
## v0.5.2 — 2026-05-13


### 🎯 New models + serving paths

- Add hardware-aware compose preflight ([2698552](https://github.com/noonghunna/club-3090/commit/26985527f75d8da2a32a8a2f985989d5dcf9e89a))



[Pin: `git checkout v0.5.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.5.1...v0.5.2)
## v0.5.1 — 2026-05-13


### 🐛 Bug fixes

- fix(qwen): PR #35936 overlay — sidecar pattern to resolve Genesis RO-mount conflict ([6617e1e](https://github.com/noonghunna/club-3090/commit/6617e1e090a6f52708aaf83821a92b612c4ad869))


### 📝 Documentation

- docs: clarify MODEL_DIR — second drive / HF cache / Windows-WSL ([1678ca0](https://github.com/noonghunna/club-3090/commit/1678ca0c8ba43ea09fad9073639a48337f2ff163))
- docs(upstream): correct stale vllm#40807 row + add #40798/#42215 row ([14ffe45](https://github.com/noonghunna/club-3090/commit/14ffe45667fb0aa292839be05ae3ad0d139d3a04))



[Pin: `git checkout v0.5.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.5.0...v0.5.1)
## v0.5.0 — 2026-05-12


### ✨ Features

- feat(qwen): ship froggeric chat-template fixes as default-on ([84498d4](https://github.com/noonghunna/club-3090/commit/84498d47aaf7a2fdb7c0203d53bb64414a64b6c1))
- feat(vllm): add PR #35936 required-tool fallback overlay ([28b16b5](https://github.com/noonghunna/club-3090/commit/28b16b5dc9d602a8e1c4b8d5496aa82cbca7f95d))
- feat(qwen-tq3): add CLUB3090_TQ_K1_SKIP_MTP layer-filter for PR #40914 K+1 dispatch ([6b2a7d5](https://github.com/noonghunna/club-3090/commit/6b2a7d553b6164bb4854e80fc0acdf8dcec18a87))


### 🎯 New models + serving paths

- compose(tq3-mtp-genesis): pin to Genesis v7.72.2 known-good vLLM nightly ([570fa71](https://github.com/noonghunna/club-3090/commit/570fa71240a12ab642693c0570851611e933f8c4))


### 📊 Benchmarks + cross-rig data

- bench(matrix): @ygafarov first heterogeneous Ampere + Blackwell eGPU dual ([1770931](https://github.com/noonghunna/club-3090/commit/1770931729a354bad319c8b58bdee143fe6ebce2))


### 📝 Documentation

- docs(dtype-matrix): more polish — RDNA naming, FP8 maturity caveats, AMD detection ([62b3b45](https://github.com/noonghunna/club-3090/commit/62b3b455a9ea5146cbf5576febd0c8b25a8c0fa1))
- docs(dtype-matrix): polish nuances + add Intel and AMD vendor sections ([3d4548c](https://github.com/noonghunna/club-3090/commit/3d4548c50422da07c16fcba2a59d6f42f268355b))
- docs(dtype-matrix): per-arch hardware accelerator matrix for compose optimization ([9c6d3cf](https://github.com/noonghunna/club-3090/commit/9c6d3cfba1de9d9079d6eafc9ff68c352cac7197))
- docs(faq): add 'INT8 PTH doesn't scale at concurrency — is that a bug?' ([df53287](https://github.com/noonghunna/club-3090/commit/df53287b1c26ec83be8a30eec24baf2bddc993eb))
- docs(tq3-mtp): writeup + charts for the Genesis-backed TQ3+MTP path ([c2b1c93](https://github.com/noonghunna/club-3090/commit/c2b1c93872f84fa9afa3bbe41360dc42be28c066))
- docs(qwen-tq3): close round-4 — #40914 not shippable, route to nomtp + Genesis ([9fba037](https://github.com/noonghunna/club-3090/commit/9fba03788e30151f9bf8c85f279260696954d094))
- docs(qwen-tq3): re-tombstone tq3-mtp.yml after round-3 MTP-skip validation ([063d3e9](https://github.com/noonghunna/club-3090/commit/063d3e943ce8da9cc69bd30c68b87426aca6202e))


### 🧹 Maintenance

- refactor(qwen): rename int8-tq3 → tq3-* family + add no-MTP + Genesis variants ([6182922](https://github.com/noonghunna/club-3090/commit/6182922225dfeee1c28084d1ff917bfd25539520))



[Pin: `git checkout v0.5.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.4.0...v0.5.0)
## v0.4.0 — 2026-05-11


### ✨ Features

- feat(rebench-report): close 9 gaps — TL;DR + rig + timings + reproducer + delta + discuss variant ([be7f9aa](https://github.com/noonghunna/club-3090/commit/be7f9aa143e9942bbc331e219542b529e4156512))
- feat(rebench): add REPORT.md synthesizer + container/boot/GPU captures ([18355f4](https://github.com/noonghunna/club-3090/commit/18355f41f68699d76dd50452b32d505119f399d0))
- feat(rebench): halve default soak to 10 sessions × 5 turns (~15-20 min) ([3406894](https://github.com/noonghunna/club-3090/commit/340689427f971dc16856b9d069ff32d4c280da28))
- feat(rebench): one-shot canonical 5-step bench orchestrator ([94a2522](https://github.com/noonghunna/club-3090/commit/94a2522417d514674db78c590c4b899bb3eb9d36))


### 🐛 Bug fixes

- fix(switch): GPU memory pre-flight + widen RUNNING_PATTERN ([4866913](https://github.com/noonghunna/club-3090/commit/4866913a10002e8a3e6d2a2df7e6fda07fb1f953))
- fix(rebench-report): parse aider upstream_per_exercise as dict (not list) ([7c4b310](https://github.com/noonghunna/club-3090/commit/7c4b310cca0c62a55a9603cdd31540763e82191a))


### 📊 Benchmarks + cross-rig data

- bench(head-to-head): matched-config rebench + Qwen INT8 PTH KV compose ([755e519](https://github.com/noonghunna/club-3090/commit/755e5199ffd029336000fbfb80dc342e42c8c6d5))


### 📝 Documentation

- docs(gemma-4-31b): document TQ3 Ampere FA2 head_dim wall + vendor #40108 overlay ([f8c7066](https://github.com/noonghunna/club-3090/commit/f8c706699ca8ae9630c7fda58e23a21183241175))
- docs(benchmarks): Qwen 3.6 27B vs Gemma 4 31B head-to-head on dual 3090 ([edda3b3](https://github.com/noonghunna/club-3090/commit/edda3b3ecac7d460b34081e307ffd843a414b83e))


### 🧹 Maintenance

- chore(composes): bump Qwen pins → 1acd67a7, drop obsolete patch_tolist_cudagraph ([16a1374](https://github.com/noonghunna/club-3090/commit/16a1374053f979363fe4634a73ddd9c90db6061c))
- chore(cliff): skip auto-regen bot commits in changelog parser ([a258e49](https://github.com/noonghunna/club-3090/commit/a258e496bf926892c3a33e6f2f5ee2efb87a9d71))



[Pin: `git checkout v0.4.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.3.3...v0.4.0)
## v0.3.3 — 2026-05-10


### 🧹 Maintenance

- chore(changelog): subject-only rendering (drop commit body verbosity) ([eeb946b](https://github.com/noonghunna/club-3090/commit/eeb946b0a7b90462a968c800ecceb2e519b0e7fd))



[Pin: `git checkout v0.3.3`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.3.2...v0.3.3)
## v0.3.2 — 2026-05-10


### ✨ Features

- feat(quality-test): auto-set BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 for localhost URLs ([83bf73d](https://github.com/noonghunna/club-3090/commit/83bf73d3ec464f6a366c074a3d43f203ff1e3444))


### 🧹 Maintenance

- chore: trigger v0.3.2 release workflow (GitHub deduped previous tag push) ([255c743](https://github.com/noonghunna/club-3090/commit/255c743dff59149ef83a06a4e63b0e74153c61cb))
- chore(changelog): automate CHANGELOG + release notes from commits via cliff (Option A) ([64b0474](https://github.com/noonghunna/club-3090/commit/64b0474a628d5a91222446d90b4974b14ab3237f))



[Pin: `git checkout v0.3.2`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.3.1...v0.3.2)
## v0.3.1 — 2026-05-10


### 🐛 Bug fixes

- fix(soak-helper): capture `delta.reasoning` alongside `delta.reasoning_content` ([88eb67a](https://github.com/noonghunna/club-3090/commit/88eb67aa18263a5706268a06d66784987ec69069))


### 📝 Documentation

- docs(changelog): v0.3.1 entry for soak-helper delta.reasoning capture ([9db8b26](https://github.com/noonghunna/club-3090/commit/9db8b2603ca2e9638b533f76e9fbc1aa7bf936a3))



[Pin: `git checkout v0.3.1`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v0.3.0...v0.3.1)
## v0.3.0 — 2026-05-10


### ✨ Features

- feat(power-cap-sweep): --include-commit flag stamps club-3090 git SHA in report header (closes #112) ([7d91ac7](https://github.com/noonghunna/club-3090/commit/7d91ac75e05eb01c81a30b35d2aa1290d5dc4b7f))
- feat(qwen3.6-27b): thinking OFF by default across all 21 composes ([29d17ed](https://github.com/noonghunna/club-3090/commit/29d17ed82d5a62191e96284f557686c4baa1cea7))
- feat(setup): interactive MODEL_DIR prompt for fresh TTY users ([3909c2d](https://github.com/noonghunna/club-3090/commit/3909c2d6b826d40a382fe3554cfe068a81145657))


### 🐛 Bug fixes

- fix(qwen3.6-27b): use --default-chat-template-kwargs (not --chat-template-kwargs) ([534d29f](https://github.com/noonghunna/club-3090/commit/534d29f1b1da3ff5f34035e01b496db1c565a81b))
- fix: 4 stale refs missed in 2026-05-10 reorg push (caught by RobH589 #116) ([cf7f195](https://github.com/noonghunna/club-3090/commit/cf7f1959fdd002b4c354aa14ec5ae983aa971c9d))


### 📝 Documentation

- docs(benchmarks): aider-polyglot-30 — Qwen 27B 20/30 (66.7%) > Gemma 4 31B 17/30 (56.7%) ([e08988e](https://github.com/noonghunna/club-3090/commit/e08988e6140ea5afc7be46434f0bd1aa0c02096d))
- docs(recipes): use \$MODEL_DIR placeholder + sensible cross-rig default ([cc3a717](https://github.com/noonghunna/club-3090/commit/cc3a7175243abe43f21a1eb69ca0015b5a10f7f8))
- docs: use \$MODEL_DIR placeholder, not the dev rig's /mnt/models/huggingface/ ([fbf3431](https://github.com/noonghunna/club-3090/commit/fbf343129ccc48d242178a0d5b57d6def7d5651d))


### 🧹 Other

- release: SemVer adoption + v0.3.0 changelog entry ([7080f1f](https://github.com/noonghunna/club-3090/commit/7080f1f89b674a0cc5becd361623a0ab6abdd53d))



[Pin: `git checkout v0.3.0`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v2026.05.10...v0.3.0)
## v2026.05.10 — 2026-05-10


### ✨ Features

- feat(gemma-4-31b): INT8 PTH KV unblocks 262K + AWQ + DFlash compose family ([403b16f](https://github.com/noonghunna/club-3090/commit/403b16f303253430bf58b606da7490d8253b7ef7))


### 🎯 New models + serving paths

- compose: parametrize VLLM_ENFORCE_EAGER, KV_CACHE_DTYPE, P40/P82/PN54 across all variants (#110) ([#110](https://github.com/noonghunna/club-3090/pull/110) by @easel)
- composes: refresh Quality lines with --full sandboxed (8-pack) results ([9dea0eb](https://github.com/noonghunna/club-3090/commit/9dea0ebb7beb72845a6264664bf5da1bc5c65b9f))
- composes: add --full Quality lines on Qwen3.6-27B + Gemma 4 31B duals ([26ff0e5](https://github.com/noonghunna/club-3090/commit/26ff0e58643dae75904f4b1ea4705a5fa32007bc))


### 🐛 Bug fixes

- fix: BIND_HOST opt-in + localhost script fixes (#109) ([#109](https://github.com/noonghunna/club-3090/pull/109) by @easel)


### 📝 Documentation

- docs: WSL2 budget formula + Cliff 3 (DeltaNet SSM-state non-cacheable) ([6e12700](https://github.com/noonghunna/club-3090/commit/6e12700f9a91c92c3c28c35d25be798745016ee0))


### 🛠️ Scripts + tooling

- quality-test.sh: --sandboxed-only passthrough ([7020d96](https://github.com/noonghunna/club-3090/commit/7020d965bdbcc1b4d3bfeadd0c85b030488c1dfd))
- quality-test.sh: --help, --pack passthrough, align with benchlocal-cli v0.5 ([1be02d2](https://github.com/noonghunna/club-3090/commit/1be02d22719e78913470e6ee98a17a2b2d46f152))
- ci: replace Release Drafter with git-cliff for commit-based release notes ([7002e6b](https://github.com/noonghunna/club-3090/commit/7002e6b550fe357859e34bb6ff15d1e9ae493de4))


### 🧹 Other

- reorg: services/ consolidation + gpu-mode under git + ComfyUI + pin tracker + path updates ([00366a5](https://github.com/noonghunna/club-3090/commit/00366a58d761ca797581c1411b06c4f6ab98654c))
- encourage-soak: template dropdown + script ergonomics + report reminder + Notes convention ([c298b60](https://github.com/noonghunna/club-3090/commit/c298b60f762309d3829a0ce3a45b17ac3ca9224a))
- BENCHMARKS: add @ygafarov Strix-Halo + oculink-eGPU x4-PCIe single-3090 row (#113) ([a589058](https://github.com/noonghunna/club-3090/commit/a5890587610404d69819512a32290d87deeb5460))



[Pin: `git checkout v2026.05.10`] · [Full diff](https://github.com/noonghunna/club-3090/compare/v2026.05.09...v2026.05.10)
## v2026.05.09 — 2026-05-09


### ⚠️ Cliffs, gotchas, regressions

- Merge v7.69-cliff2-test: ship Cliff 2 closure recipes (Balanced MTP + Max-context) ([15b84df](https://github.com/noonghunna/club-3090/commit/15b84df717d1a7b193946a1cb8de0945d7f2693d))
- v7.69 + #35975 + Codex P103 gate fix — Cliff 2 closure recipes ([f6613c8](https://github.com/noonghunna/club-3090/commit/f6613c869abd6260825cf3fde17956a867316d43))
- docs + charts: v7.66 + Cliff 1 mech B closed across all 4 TQ3 composes ([ae4846f](https://github.com/noonghunna/club-3090/commit/ae4846fd6345ee414b933a6aa272ee1fdf8c3adc))
- PN30 dst-shaped temp fix: close DS conv state regression class on long-text ([9af1a52](https://github.com/noonghunna/club-3090/commit/9af1a5245adf6ac740b9e2baa7ac515379e158f4))
- PN25 v3: close Cliff 1 mech B (club-3090#16) on long-text via setup-time Genesis backport ([a62ad78](https://github.com/noonghunna/club-3090/commit/a62ad78a4e8a7ce62aec4d11ae967382b188df46))
- walk back: Cliff 1 mech B reproduces on real IDE-agent prompts (club-3090#16) ([b62b6b1](https://github.com/noonghunna/club-3090/commit/b62b6b1de46cab098718d6f671b12480d687ab4c))
- Ship verified Cliff 1 closure on long-text 205K + long-vision 192K ([287de1c](https://github.com/noonghunna/club-3090/commit/287de1c6e8f1500dd9144dce9a9b9fbf601d7d67))
- Cliff 1 P104 + P101 anchor fix outcomes (built on cliff1-fa-clamp branch) ([e6570a7](https://github.com/noonghunna/club-3090/commit/e6570a7d1139c6bf61c91569f55a4844971a7ecb))
- Cliff 1 dual-mechanism: P101+P103 cross-rig test reveals FFN buffer cliff ([573a377](https://github.com/noonghunna/club-3090/commit/573a377690a760f7fed29b80b7633b5526af2095))
- Cliff 1 root cause revised: FA2 softmax_lse sized by max_seqlen ([2d6b69d](https://github.com/noonghunna/club-3090/commit/2d6b69dd50eaa4764f12d6c30cc7d91c4355881b))


### ✨ Features

- feat(preflight): compose-dependency + HF_TOKEN + KV-format checks (#37, #47, #219) ([b6c8708](https://github.com/noonghunna/club-3090/commit/b6c870820978fe641771e631700e11e17bf475d2))
- feat(tools): kv-calc.py — predict per-card VRAM budget for Qwen3.6-27B (#226) ([4e89c6a](https://github.com/noonghunna/club-3090/commit/4e89c6aa40856126ab5803159ad69211a03a1a9a))
- feat(bounded-thinking): Phase 3 grammar A/B complete; DeepSeek scratchpad is the new recommended grammar ([b956c85](https://github.com/noonghunna/club-3090/commit/b956c85477f0f4e9dd00e20c0dfc68bc30ad20b4))
- feat(report.sh): --stress + --soak flags, --full now the canonical "everything" pass ([8a29b95](https://github.com/noonghunna/club-3090/commit/8a29b95da10f7ab45151fba866aa526f2a1796c2))
- feat(qwen3.6-27b/vllm): add dual4 + dual4-dflash composes (TP=4, 4×3090, #44) ([#44](https://github.com/noonghunna/club-3090/pull/44) by @Whamp)
- feat(grammar-eval): land harness for Holiday tagline grammar A/B ([7be8ecc](https://github.com/noonghunna/club-3090/commit/7be8ecc9e0977ae2d27397811a1cbb24b51b4b68))
- feat(soak-test): continuous-mode v2 fixtures + reproduces Cliff 2 at 25K accumulated context ([8d5bfd8](https://github.com/noonghunna/club-3090/commit/8d5bfd85f99a6a7c2c91cf70241c1e46c56ae957))
- feat(scripts): add soak-test.sh — runtime VRAM accretion validation (closes gap from #41) ([563a39e](https://github.com/noonghunna/club-3090/commit/563a39e0d3e7acbc15bb3c743d81cdcbef442dd4))
- feat: detect repo drift in preflight + add scripts/update.sh ([43fe2a4](https://github.com/noonghunna/club-3090/commit/43fe2a4e20ac8eb5c3f406f25ca0588a0989fb21))
- feat(launch/switch): register vllm/dual-nvlink as a known variant ([75de7c9](https://github.com/noonghunna/club-3090/commit/75de7c95dbcbc0c2c87f8130960340d204956224))
- feat(preflight): warn when Genesis tree out of sync with setup.sh's declared pin ([d552ed9](https://github.com/noonghunna/club-3090/commit/d552ed92166a07ce5fc3c289d9b42745f8479da5))
- feat(scripts/report.sh): capture per-GPU PCIe lane width + Gen + bus ID ([535be29](https://github.com/noonghunna/club-3090/commit/535be29df4520095bdb07cfe093031ca076f65b2))
- feat(scripts/report.sh): capture container-internal Python/CUDA versions ([e491e07](https://github.com/noonghunna/club-3090/commit/e491e07972275e2155421182a7f2df830170cd21))
- feat(scripts): add report.sh — paste-ready triage report ([31982f0](https://github.com/noonghunna/club-3090/commit/31982f0e6b029498b7244273217d448250aeeb20))
- push long-text/bounded-thinking back to 185K + 0.975; long-vision stays 140K + 0.95 ([df91d64](https://github.com/noonghunna/club-3090/commit/df91d641c443e1dd308cde8cc06175655dcfcd8e))
- feat(vllm): structured-CoT bounded-thinking compose (cross-rig port) ([3d151b9](https://github.com/noonghunna/club-3090/commit/3d151b9edc2621cfa45a7f38f8f5c05962fe924e))
- Push verified ceilings: long-text 218K, long-vision 198K ([f3e5b52](https://github.com/noonghunna/club-3090/commit/f3e5b5217c93d1476062caf5c94c1bfe93029dba))
- Verify 256K single-prompt prefill on dual.yml (Sandermage cross-rig) ([5270d94](https://github.com/noonghunna/club-3090/commit/5270d9400adfa07687ebd1beaa24cb812b10f1ea))


### 🎯 New models + serving paths

- composes: formalize Status enum + Caveats field (100% coverage) ([e1137d6](https://github.com/noonghunna/club-3090/commit/e1137d6889bbb6c7d7ddb584c942488f654c3b86))
- composes: rename dual4 → multi4 to align topology prefix with MULTI_CARD.md framing ([d33e6f8](https://github.com/noonghunna/club-3090/commit/d33e6f82da84e3e402bd2f1e0904c56cbcdb656a))
- composes: complete profile-schema header rollout (8 more composes) ([fca643d](https://github.com/noonghunna/club-3090/commit/fca643d6437bfc79522da57278a7001d1b268887))
- compose: extend VLLM_ENFORCE_EAGER hook to dual / dual-nvlink / dual4 + HARDWARE.md docs ([5ec40c6](https://github.com/noonghunna/club-3090/commit/5ec40c65ffd47b805026a9e65023a3bfe0a1dbd4))
- compose: VLLM_ENFORCE_EAGER env hook + WSL2 .env docs ([#99](https://github.com/noonghunna/club-3090/pull/99) by @easel)
- Add dual-nvlink-dflash-noviz compose variant (NVLink + DFlash N=5, 200K ctx, no vision) ([63ab224](https://github.com/noonghunna/club-3090/commit/63ab224c570516f158eee13cde22afcd9a4ba944))
- Add docker-compose.dual-nvlink-dflash.yml (#92) ([#92](https://github.com/noonghunna/club-3090/pull/92) by @danbedford)
- composes: PYTORCH_CUDA_ALLOC_CONF env-override knob + WSL2 boot-crash docs (#84) ([#84](https://github.com/noonghunna/club-3090/pull/84) by @easel)
- Add Gemma 4 + DFlash compose (vLLM PR #41703 Codex-rebased overlay) (#81) ([#81](https://github.com/noonghunna/club-3090/pull/81) by @noonghunna)
- composes: env-override knobs MAX_MODEL_LEN + GPU_MEMORY_UTILIZATION (#79) ([#79](https://github.com/noonghunna/club-3090/pull/79) by @noonghunna)
- add Gemma 4 31B + Google MTP drafter (first Ampere data) (#68) ([#68](https://github.com/noonghunna/club-3090/pull/68) by @noonghunna)
- Add dual NVLINK Docker Compose setup for Qwen3.6-27B ([1350450](https://github.com/noonghunna/club-3090/commit/135045002464a440381c8f77d4385a0045e754de))
- Add llama.cpp compose + perf chart + Q3_K_XL bench data ([39692c9](https://github.com/noonghunna/club-3090/commit/39692c98e5f2ea963da8274815b24fb3da70ecfd))
- Add long-vision + long-text composes (formalize R3' / R3''' bench rows) ([b641719](https://github.com/noonghunna/club-3090/commit/b641719eb815de978f01ddb6c2caed978cb45408))


### 🐛 Bug fixes

- fix: verify-full.sh broken pipe + llama-cpp DISABLE_THINKING env hook ([8f103f3](https://github.com/noonghunna/club-3090/commit/8f103f33ec8ed42c293e12b6bb39e73f736b1946))
- fix(preflight): catch missing llama.cpp GGUF before container boot (#63) ([#63](https://github.com/noonghunna/club-3090/pull/63) by @noonghunna)
- fix: remove thinking prompt from Carnice chat template + JSON tool format ([3729144](https://github.com/noonghunna/club-3090/commit/3729144107c587be2576171bad039aa453afceb2))
- fix: missing pipe in DUAL_CARD table row ([a28ba38](https://github.com/noonghunna/club-3090/commit/a28ba387dcdf3b6bb735872109e86062a5a5eb71))
- fix(soak): flag silent-empty turns (HTTP 200 + 0 tokens) as warnings ([f32d8a6](https://github.com/noonghunna/club-3090/commit/f32d8a69721059537557dcaeaaf522732798339a))
- fix: 3 issues from community feedback ([2f8ed19](https://github.com/noonghunna/club-3090/commit/2f8ed197ce8fb1ec1ce91a1d7647847bbca996f8))
- fix(soak-test, switch): calibration + boot-progress UX from first cross-rig runs ([8e9cf70](https://github.com/noonghunna/club-3090/commit/8e9cf70d9997d04336ead0eb7664cac608b64b3c))
- fix(dual-nvlink): rename to avoid collision + vendored Marlin path ([147f2e3](https://github.com/noonghunna/club-3090/commit/147f2e33ee8e8c021ab70f000928927326e9b4e8))
- fix(default compose): swap P65 (cudagraph workaround) → P67 (proper Triton kernel fix) ([620d918](https://github.com/noonghunna/club-3090/commit/620d918db3c0a346ae245ffaf78b7ecf0d789f70))
- fix(long-text-no-mtp): drop P65 + P85 — missed in a26e30b ([22e6549](https://github.com/noonghunna/club-3090/commit/22e654989b5658b09af989508584ce635826398e))
- fix(composes): drop GENESIS_ENABLE_P65 + P85 — out of sync with v7.69 dispatcher v2 ([a26e30b](https://github.com/noonghunna/club-3090/commit/a26e30b279d5dacbdaf7489c5dfb8d1203219166))
- fix(setup.sh): auto-clone vllm-src Marlin patched fork (was manual step) ([2e934ad](https://github.com/noonghunna/club-3090/commit/2e934ad18ad70d98e2e314ca3a96759935393949))
- fix(docs): replace dead luce-spec/llama-cpp-dflash links with Luce-Org/lucebox-hub ([e9c658c](https://github.com/noonghunna/club-3090/commit/e9c658cbc6ca453e9502b20a6fa6e682b2e5f752))
- fix(scripts): register vllm/long-text-no-mtp in switch.sh + launch.sh ([1f09a05](https://github.com/noonghunna/club-3090/commit/1f09a059d59138288bf630881c6870dacc91d9ed))
- fix(dflash): close the docs+setup gap that hit @lolren on club-3090#18 ([eb54cf4](https://github.com/noonghunna/club-3090/commit/eb54cf4e68da057a884b8d5fa8d26c8fd04969a0))
- fix(verify): drop tail buffer on Genesis check 2 anchor (refines 95b0905) ([f2c1433](https://github.com/noonghunna/club-3090/commit/f2c143326ea710cd1b724407dff5367930f14534))
- fix(verify+docs): close two items from troymroberts cross-rig validation (#25) ([95b0905](https://github.com/noonghunna/club-3090/commit/95b090567c646e7bbfcada5a05ec622dc9936ca2))
- fix(launch): pass per-variant URL + CONTAINER to verify-full.sh (#20) ([77ca576](https://github.com/noonghunna/club-3090/commit/77ca5767f5bf27ba0774edf1ded301c826d66277))
- fix(docs): bump curl smoke-test max_tokens 30 → 200 (#14) ([2f8bade](https://github.com/noonghunna/club-3090/commit/2f8bade82c53886f2525e0a5cb0efe748b1135e9))
- fix(vllm): fail fast when Genesis patches volume is empty (#13) ([0df8f74](https://github.com/noonghunna/club-3090/commit/0df8f743192809dbdcda942887b625b0f48699f2))
- fix: address open issues #1, #4, #7 ([ebacba1](https://github.com/noonghunna/club-3090/commit/ebacba1efd052fa3eda7ee3b05f2f8479a2fb2ff))


### 📊 Benchmarks + cross-rig data

- results: re-bench dual.yml + dual-dflash + dual-dflash-noviz on v0.20 ([0bdcb69](https://github.com/noonghunna/club-3090/commit/0bdcb69fa3e446442c8bc744dcb588e1697cba55))
- results: dual-turbo re-bench with corrected env vars (PN22 / PN26 naming fix) ([077228e](https://github.com/noonghunna/club-3090/commit/077228e81b06aebca3401fc03456f4a3eb55e227))


### 📝 Documentation

- docs: add Discord invite to README + FAQ + issue template ([c18257f](https://github.com/noonghunna/club-3090/commit/c18257f4399e0e7a5ee6bc38e80b10ff97ed2a8e))
- docs: refresh 4090 cross-rig knee with @laurimyllari's richer 38-cap sweep ([20ca297](https://github.com/noonghunna/club-3090/commit/20ca29737897df1d52c7c31ad6674a9d08aca54e))
- AGENTS.md: codify why patches/cache stay engine-level (not under a topology) ([9fbce96](https://github.com/noonghunna/club-3090/commit/9fbce961202965aeccd6851799b7abbdc806d355))
- AGENTS.md: capture compose naming + profile schema + experimental-compose conventions ([62e636c](https://github.com/noonghunna/club-3090/commit/62e636c0525156e6a98faaf318ce50c85a44de6b))
- docs+composes: align Gemma 4 compose names to Qwen's <topology>-<feature>.yml convention ([fe86b48](https://github.com/noonghunna/club-3090/commit/fe86b48c2134df8b333ff8445f40a7c6205aad0b))
- docs: surface Gemma 4 31B + add at-a-glance profile schemas to canonical composes ([4d7356a](https://github.com/noonghunna/club-3090/commit/4d7356aac69fbe46e87cf44083ee84965287ca19))
- docs: add Community projects section pointing at VykosX/club-3090-server ([cd48764](https://github.com/noonghunna/club-3090/commit/cd487648c9bc42c9807ec458b09e21d2ce238a5e))
- docs: laptop EC-managed power + TQ3 vs fp8 KV naming-trap; verify-stress: auto-bump curl timeout under VLLM_ENFORCE_EAGER ([fe23eff](https://github.com/noonghunna/club-3090/commit/fe23eff8f0dcac9647dffa198959b89e42e9fe33))
- docs + compose: ship Phase 2 INT8 PTH validation results — 262K Gemma 4 unblocked ([1e1886a](https://github.com/noonghunna/club-3090/commit/1e1886a3a95825f387bcc33badba3a52409e7778))
- docs(hardware): add Qwen3.6-35B-A3B (MoE) 3090 power-cap charts + comparison ([ec27d75](https://github.com/noonghunna/club-3090/commit/ec27d7594eadcad6a343fe4b4e3246f195b87eef))
- docs(img): reposition freq-cap chart annotations to clear right margin ([2f7eb44](https://github.com/noonghunna/club-3090/commit/2f7eb44a15b1383e90cfd8b8245193a9363cd255))
- docs(hardware): add 5090 clock-lock chart + Blackwell freq-cap section ([119a5fa](https://github.com/noonghunna/club-3090/commit/119a5fa00db659ac5283540d70cea65257c4cbaa))
- docs(hardware): regen 3090 power-cap charts with SM clock + plateau evidence ([9f77be7](https://github.com/noonghunna/club-3090/commit/9f77be791bced574965276d8271eaa28dc58f5a9))
- docs(hardware): reconcile 230W vs 290W vs 330W sweet-spot story ([a7a1d59](https://github.com/noonghunna/club-3090/commit/a7a1d591d5154fb8c0822738ff66536f85ae9fb0))
- docs(hardware): @apnar prefill-heavy 5090 sweep — proves per-workload power ceiling ([d5ef8c8](https://github.com/noonghunna/club-3090/commit/d5ef8c89d09c35b37ce10b6a85db63d374ebcf17))
- docs(hardware): correct 3090 cooling class — air, not water ([1f94478](https://github.com/noonghunna/club-3090/commit/1f94478179f9fe4d1daff644a1cf1eb5f06cc0cc))
- docs(hardware): embed 3090 + Qwen3.6 + llama.cpp power-cap chart ([42afdbb](https://github.com/noonghunna/club-3090/commit/42afdbbff8ac552f716c9d61383b9a80e9f8280b))
- docs(hardware): embed 4090 + Qwen3.6 + llama.cpp power-cap chart ([e70258c](https://github.com/noonghunna/club-3090/commit/e70258c47f6a134f5f4f503a06e074f1a7d54758))
- docs(hardware): embed 5090 + Gemma 4 power-cap efficiency chart ([8b1d51a](https://github.com/noonghunna/club-3090/commit/8b1d51ab3c5b4d976cea1f1c5c74ba8c1f3b4a42))
- docs(engines): more honest vLLM GGUF status ([2d9aa14](https://github.com/noonghunna/club-3090/commit/2d9aa1483ccdc446a6e3609e86eb4010c08474fe))
- docs(engines): fix 12 corrupted table separators from ik_llama.cpp column add ([8f5b924](https://github.com/noonghunna/club-3090/commit/8f5b92491a44e06873c9c8a252b6602589550043))
- docs(engines): add ik_llama.cpp as 5th column to comparison matrix ([0959206](https://github.com/noonghunna/club-3090/commit/09592065f5261f17d55efc2e053690552d148fbb))
- docs(hardware): add 5090 + Gemma 4 + MTP cross-rig anchor rows (apnar disc #86) ([bef5701](https://github.com/noonghunna/club-3090/commit/bef57012a725fe8c5f0975ff531508826c5eb45e))
- docs: add INFERENCE_ENGINES.md feature matrix (vLLM/llama.cpp/SGLang/ktransformers) ([dfceccb](https://github.com/noonghunna/club-3090/commit/dfceccbf5577c8fb44d1a746b2808803ca659a46))
- docs: codify canonical power-cap-sweep command for cross-rig anchors ([886b619](https://github.com/noonghunna/club-3090/commit/886b619cc45d3a5f26adeebb3ec78508ce856388))
- docs: BENCHMARKS rows + CHANGELOG entry for danbedford NVLink+DFlash variants ([b893d60](https://github.com/noonghunna/club-3090/commit/b893d60f43a02aea8b4032003004d855eb97980e))
- docs(benchmarks): @apnar 5090 Gemma 4 MTP + DFlash rows (disc #67) ([98b0601](https://github.com/noonghunna/club-3090/commit/98b0601b6888b86116312f2b9df38e9f871b7521))
- docs(benchmarks): three cross-rig rows from 2026-05-07 reports ([76aacdc](https://github.com/noonghunna/club-3090/commit/76aacdc22043e224e6a080f23dccad4146d01cf5))
- docs(benchmarks): add @aaronlockhartdev patched-P2P driver row (#91, disc #70) ([4eea837](https://github.com/noonghunna/club-3090/commit/4eea837da808bf7f6bfd2c944bc7c19fecb79726))
- docs(upstream): note we filed cross-rig validation on vLLM PR #40391 ([e46f1e8](https://github.com/noonghunna/club-3090/commit/e46f1e8e03de6b0d882a95581fd73163594796d6))
- docs(gemma-4): int8_per_token_head on Ampere — Codex investigation verdict ([1c2c156](https://github.com/noonghunna/club-3090/commit/1c2c156003550b5b1b004c329461f7d7ba2588bb))
- docs: surface host-build contributor flow + power-cap-sweep in README + CONTRIBUTING ([9aa6cb2](https://github.com/noonghunna/club-3090/commit/9aa6cb2b0e93c8b45d33b00b368532d7055086ca))
- docs(benchmarks): add @lamentofhighborne 1× 3090 llama.cpp MTP row (#85) ([68dbfaf](https://github.com/noonghunna/club-3090/commit/68dbfafe94148806a97025c1758bd6864454c1af))
- docs(hardware): add @apnar's 5090 power-cap anchor + compute-saturation note ([60d4df6](https://github.com/noonghunna/club-3090/commit/60d4df6ce7a960c7ff6a38c78c6be85a55e4608c))
- docs(upstream): correct Gemma 4 per-token-head KV row — upstream PR exists ([eb9f955](https://github.com/noonghunna/club-3090/commit/eb9f9552832931d4cc5e2bdd0a9d21f18f739e80))
- docs(gemma-4): document fp8 + int8 KV exploration on Ampere — both blocked ([bb07eb5](https://github.com/noonghunna/club-3090/commit/bb07eb59aec1c70f1748a43be51acbaccc1e2364))
- docs(gemma-4): empirical ctx ceilings + PR #41745 merge status ([1038e5f](https://github.com/noonghunna/club-3090/commit/1038e5fc77f72f28c0900cf53a947e90f008b002))
- docs(power): add cooling caveat — 388W stock requires liquid cooling ([b15c5e1](https://github.com/noonghunna/club-3090/commit/b15c5e1f33bee67ed17c9301e630f54af6d81827))
- docs(power): revise default cap 230W → 330W per @syangsao cross-rig data ([2fe017f](https://github.com/noonghunna/club-3090/commit/2fe017f88dee7036184c6ee0e048c91c59754cea))
- docs(benchmarks): correct V100 row VRAM 14.6→15.6 GB/card per @efschu ([d7bffec](https://github.com/noonghunna/club-3090/commit/d7bffeccb74e330f070cf3461019a387b6e766ff))
- docs(benchmarks): add @efschu 2× Tesla V100 16GB row (first sm_70 Volta data) ([9212c60](https://github.com/noonghunna/club-3090/commit/9212c606e07c0cb4f52ea5bcf259e987cb184630))
- docs(benchmarks): @danbedford 2× 3090 cross-rig matrix (6 benches, controlled PCIe vs NVLink) ([6e57215](https://github.com/noonghunna/club-3090/commit/6e572156883fe2d5a291922307346b526b930525))
- docs(benchmarks): add @laurimyllari 4090 single-card vllm/long-text row ([461c4d4](https://github.com/noonghunna/club-3090/commit/461c4d4d3d9cadbd88ad6bd39437958238ff7c62))
- docs(benchmarks): add @lolren 2× 3090 + Ryzen 5950X cross-rig rows (3 variants) ([34a2348](https://github.com/noonghunna/club-3090/commit/34a23486c4bc10b1a54c6eccdc6a793ddeff1fe7))
- docs(benchmarks): add @apriori dual-dflash row (EPYC 7302P + Arch + 2× 3090) ([344e595](https://github.com/noonghunna/club-3090/commit/344e595cb915f2168d48b26492624c5c555c4832))
- docs(upstream): track llama.cpp MTP PR #22673 + non-adoption rationale (#64) ([#64](https://github.com/noonghunna/club-3090/pull/64) by @noonghunna)
- docs(contributing): clarify issues-vs-discussions routing (#61) ([#61](https://github.com/noonghunna/club-3090/pull/61) by @noonghunna)
- docs: add Carnice BF16MTP to DUAL_CARD, vllm README, and CHANGELOG ([fbd3531](https://github.com/noonghunna/club-3090/commit/fbd3531960894e4f1dac1c29e55fdd99224c4f6c))
- docs(runtimes): tighten Proxmox section — native venv works (#49) ([a51202c](https://github.com/noonghunna/club-3090/commit/a51202c7b32e755afa2739d35574efa41fbcf17c))
- docs(hardware): note SM86 structural ~70% TG drop at 131K (cross-rig) ([eb5cd70](https://github.com/noonghunna/club-3090/commit/eb5cd708c3899953ecd9bb9852bd5825609b0799))
- docs: capture environmental footnotes — WSL2 TDR + Proxmox uvloop (#49, #50) ([224ca71](https://github.com/noonghunna/club-3090/commit/224ca71b1910d5ca4eb8f2379aa353c4ce0f3156))
- docs(cliffs): add rig-class caveat — "known good" is rig-specific (#49) ([53d5c6b](https://github.com/noonghunna/club-3090/commit/53d5c6b02f4dac7fab16f53aee37391ca77bc67c))
- docs(multi-card): topology-aware pair selection on awkward GPU counts (#49) ([8e60539](https://github.com/noonghunna/club-3090/commit/8e605397e05f00ee6eca2c825e49e6b2a02a7250))
- docs(benchmarks): walk back PFlash "shippable" framing — TTFT + NIAH ≠ full validation (#230, #231) ([ccac1ff](https://github.com/noonghunna/club-3090/commit/ccac1ff1751ce5b80c1d635e6e88d0a8294b0a6e))
- docs(benchmarks): PFlash long-context bench — 131K source ceiling on 1× 3090 (#230) ([ebca0c8](https://github.com/noonghunna/club-3090/commit/ebca0c8921293b156fffc338c3aee708621384ac))
- docs(benchmarks): K8V4 result + P2P-CNS finding on lucebox-hub dual-GPU (#229) ([e78eaa1](https://github.com/noonghunna/club-3090/commit/e78eaa1148af83566753d2ffb1c66fc1cbf2aba5))
- docs(benchmarks): add lucebox-hub DFlash dual-GPU bench — no-op on 24 GB cards (#229) ([cb089e1](https://github.com/noonghunna/club-3090/commit/cb089e1e36c3cc37db45da630331d0a5bfa10215))
- docs(benchmarks): add @JusefPol's 2× 3090 + NVLink dual-nvlink row (#29, #31) ([017d0d2](https://github.com/noonghunna/club-3090/commit/017d0d2c2009ddd15ec50395e1947d52562e4747))
- docs(lucebox): record PRs #78 + #80 — dual-GPU PFlash + DFlash split shipped (May 2026) ([dec0f22](https://github.com/noonghunna/club-3090/commit/dec0f22dac051c96b38a31b7245020f0736025c9))
- docs(sglang): refresh per-engine + comparison pages — DFlash + MTP native upstream as of May 2026 ([ecc2d74](https://github.com/noonghunna/club-3090/commit/ecc2d747aea7d7c0e06aaacae4e6bbbfbe1c3b40))
- docs(structured-cot): soften Phase 3 framing per Codex v2-prompt validation ([011d4cc](https://github.com/noonghunna/club-3090/commit/011d4cc37111dcb857338684faaa57a7bce2a717))
- docs(cliffs/hardware): ground Cliff 2 + TQ3 explanations in published literature ([9b370f5](https://github.com/noonghunna/club-3090/commit/9b370f5ab1ab24bfc0ff6a5a96022cdc3e093606))
- docs: cross-reference TQ3→fp8 KV swap from CLIFFS, DUAL_CARD, dual-turbo.yml + CHANGELOG record (#47) ([129a4f4](https://github.com/noonghunna/club-3090/commit/129a4f42f4e3a1eab64abcdf6a444937b566c353))
- docs(hardware): 20 GB Ampere TP=2 needs fp8_e5m2 KV, not TQ3 (#47) ([124f08c](https://github.com/noonghunna/club-3090/commit/124f08c7ceaf400965622c3038e851a1d62365b4))
- docs(benchmarks): add @snoby's 2× 4090 dual-dflash-noviz row (#46) ([fc4c061](https://github.com/noonghunna/club-3090/commit/fc4c061be1298124e2c144c7143b308eee4f57bb))
- docs: align bug-report + FAQ + MULTI_CARD with report.sh --full / --soak ([b859630](https://github.com/noonghunna/club-3090/commit/b85963033aa62465a0c75a911d7ce394be52a098))
- docs(benchmarks): add Rig column for cross-rig contributions ([d8e7f73](https://github.com/noonghunna/club-3090/commit/d8e7f73eb281ea62771b38458429d14271bd6427))
- docs: add BENCHMARKS.md + extend grammar harness for full-bench mode ([9043678](https://github.com/noonghunna/club-3090/commit/90436788fbf54258e98a206da4260d6fb94fbb40))
- docs+gates: PR template, soak-continuous gate, Phase 2 grammar A/B ([85a6ea8](https://github.com/noonghunna/club-3090/commit/85a6ea8c48d44558476f09d2bc5a1a6c9fa93d2f))
- docs: UPSTREAM tracker + SINGLE_CARD polish — close the cliff-2b research thread ([451b9f3](https://github.com/noonghunna/club-3090/commit/451b9f37ab645fb2c9b3540017518a6ea32179df))
- docs: surface Cliff 2b multi-turn envelope + WHY TP=2 / llama.cpp escape ([04764c5](https://github.com/noonghunna/club-3090/commit/04764c5f28c3c21ad0621d9693356a3712918514))
- docs(UPSTREAM): sync 3 upstream changes + add next-week revisit queue ([4327fd3](https://github.com/noonghunna/club-3090/commit/4327fd30247c87bda7bac43672635356bfa2847e))
- docs: surface scripts/update.sh + repo-drift detection ([bca5a06](https://github.com/noonghunna/club-3090/commit/bca5a063c964b0029189c46aeec6cdce6323b72a))
- docs(vllm-marlin-pad/README): add sanity-check procedure before image-bump syncs ([1bb85fa](https://github.com/noonghunna/club-3090/commit/1bb85fadb82f92b80216a6a1dfa4eff87e25b03d))
- docs: add MULTI_CARD.md for 3+ GPU users (derived, untested locally) ([75a64a6](https://github.com/noonghunna/club-3090/commit/75a64a694e0789d2ec3ed74c64eda96c789a2de8))
- docs(FAQ): add WSL2 RAM-constraint failure mode to troubleshooting ([3bf7da7](https://github.com/noonghunna/club-3090/commit/3bf7da7501e3bc0e909cf7eeb55acb425697e7e3))
- docs: surface triage ladder at issue-filing time + add at-a-glance table ([f55b0a7](https://github.com/noonghunna/club-3090/commit/f55b0a734f259f031da18e7d823ef7eb44dbbca5))
- docs(FAQ): add 5-step triage ladder before symptom-matching ([9560efd](https://github.com/noonghunna/club-3090/commit/9560efd1f7616bd91b3d753d5ffc961ad3d3641d))
- docs: add PFlash integration feasibility memo (Codex audit, 2026-05-02) ([90a83a3](https://github.com/noonghunna/club-3090/commit/90a83a3fb5e4a931380a3920b30047ab062a23a2))
- docs: route bug + bench templates through scripts/report.sh ([b9a1305](https://github.com/noonghunna/club-3090/commit/b9a13056cc04a45f828c4d6e3809ce2f5c979c60))
- docs(dual-card): substrate refs from v7.65/v7.66 → v7.69 ([95b2c3b](https://github.com/noonghunna/club-3090/commit/95b2c3b1fa36600f88815b90d66eda86e20eb22c))
- docs: full sync to v7.69 + Cliff 2 60K closure recipes ([f8c9c36](https://github.com/noonghunna/club-3090/commit/f8c9c365e06ffdfa0d938b0e7c6f6557a8e8f1f1))
- docs(UPSTREAM): track Pflash (Luce-Org prefill accelerator) — flagged by @troymroberts (#25) ([e0e1752](https://github.com/noonghunna/club-3090/commit/e0e1752b3a0299671a4c5fec610fa3e321caed95))
- docs(CLIFFS): note v7.68 cross-rig test outcome — 3 regressions, master stays on v7.66 ([ae1b92f](https://github.com/noonghunna/club-3090/commit/ae1b92fef33b3873464b45cfab30a73733064621))
- docs: Genesis #14/#15 fixes shipped on Sandermage dev (P38B/P15B/PN25 pending v7.65) ([60d7b02](https://github.com/noonghunna/club-3090/commit/60d7b02c55ae3c4b85d65977508068ab2e25ed27))
- docs(upstream): refresh tracker for v0.20 blockers, P38/FA varlen filings, v7.64 closures ([f633fdb](https://github.com/noonghunna/club-3090/commit/f633fdbe17d91ee6c56af3d7d20ea7e11e337bac))
- docs+composes: refresh long-text/long-vision/bounded-thinking headers + max_tokens guidance ([cc4f083](https://github.com/noonghunna/club-3090/commit/cc4f0835e6b0214b5775ffd3bb638a0b6e8cf0d7))
- docs + bounded-thinking: roll new context defaults across user-facing surfaces ([d803278](https://github.com/noonghunna/club-3090/commit/d803278ebc78028a58172a6a9cfc976c7bbbc0ea))
- docs(compose): document Cliff 1 mech B real-workload gap + escape hatches (#16) ([6bff99a](https://github.com/noonghunna/club-3090/commit/6bff99a3f2a2bc17caaf72c7e23b465799094d27))
- charts: add tweet-asset variant (single-card vLLM only, 2 bars) ([f754669](https://github.com/noonghunna/club-3090/commit/f754669562ea2be8f83215423a112b2f4b0af433))
- charts: combined width 18 + 2-line group labels + dual VRAM title says vLLM ([24c8a62](https://github.com/noonghunna/club-3090/commit/24c8a629fd7c632286ba99e8f5b8f166b41f9012))
- charts: fix layout overlap with Luce DFlash 7th bar ([1ce7dc4](https://github.com/noonghunna/club-3090/commit/1ce7dc4512a292c906c5f85df27e7851f879369f))
- docs+charts: add Luce DFlash bench + watch entry; cautions in single-card chart ([cf71feb](https://github.com/noonghunna/club-3090/commit/cf71feb3e809cf618930959c3f5a6198a81c4cbc))
- docs: demote 48K/tools-text/minimal to fallback; lead with long-* + llama.cpp ([48f93e5](https://github.com/noonghunna/club-3090/commit/48f93e550fc3232783b516e6d22bf484defb6f5b))
- docs: fix stale chart ref in HARDWARE.md + delete obsolete vram-budget.svg ([cc02699](https://github.com/noonghunna/club-3090/commit/cc026993da6b2bfb3dd3a2322970317524f6399d))
- docs: catch remaining stale 192K/205K refs in long-text.yml header ([f00f279](https://github.com/noonghunna/club-3090/commit/f00f279d381885e979b0e3e46428df5c40171fd8))
- docs: final cleanup pass on stale 192K/205K refs ([a1fc225](https://github.com/noonghunna/club-3090/commit/a1fc22556a26c7dbbdfe8995364361ccbb93a5ff))
- docs+scripts+charts: propagate new ceilings (long-vision 198K, long-text 218K) ([427d2f8](https://github.com/noonghunna/club-3090/commit/427d2f8aa9f47931ea2a5258b59936f32b1bb7fe))
- docs: record verified ceilings and bisection in CLIFFS + CHANGELOG ([26e5f65](https://github.com/noonghunna/club-3090/commit/26e5f65975eea982ae2babec8a2cbfb32e05ae5a))
- docs: note revised Cliff 1 diagnosis posted on Sandermage issue #11 ([8d8968b](https://github.com/noonghunna/club-3090/commit/8d8968b034e11af6ad76b2ffb952c76d7846b357))
- docs: link PN12 PR #13 + record independent validation pass ([5e38365](https://github.com/noonghunna/club-3090/commit/5e383657f988e320ab2e15e44d1a509e5f839d95))
- docs: revise Cliff 1 analysis (PN12 anchor drift was the real bug) ([13d325b](https://github.com/noonghunna/club-3090/commit/13d325b1eddf8062341c5723503516389548074a))
- Document Cliff 1 205K closure ([9f6182e](https://github.com/noonghunna/club-3090/commit/9f6182edc65691fe17e83df7cc88559db084e25a))
- changelog: link P101 PR #12 in 2026-04-30 entry ([90a03ce](https://github.com/noonghunna/club-3090/commit/90a03ce2775aa08c8e972df3c6eeaf23067ace1c))
- docs: link P101 PR #12 in UPSTREAM and CLIFFS ([d0d79b1](https://github.com/noonghunna/club-3090/commit/d0d79b1c25ab334f78f1ae4530f3f2ebbed91e76))
- CLIFFS.md: post-2026-04-30 architectural-wall conclusion ([8580dc6](https://github.com/noonghunna/club-3090/commit/8580dc612dfe4be605552671448b34777993a914))
- CLIFFS.md: refine clamp formula + implementation shape (ChatGPT review) ([da6393b](https://github.com/noonghunna/club-3090/commit/da6393bb79da167a018834dff71843cff2337853))
- Add docs/CLIFFS.md — comprehensive prefill-cliff synopsis ([b0eed46](https://github.com/noonghunna/club-3090/commit/b0eed46ff7e86f54c3ca6b19803cbd996a6f83fd))
- LLAMA_CPP.md: add structural explanation of why prefill cliffs don't fire ([17aff4c](https://github.com/noonghunna/club-3090/commit/17aff4ce05d14ed56515928d31caf7ccfce72c07))
- Add docs/UPSTREAM.md + AGENTS.md (consolidate upstream tracking) ([53d811d](https://github.com/noonghunna/club-3090/commit/53d811d82b0fc09b2f5ebf2aa557718a97d9c18b))
- Add docs/COMPARISONS.md — self-host vs cloud and other local options ([297a982](https://github.com/noonghunna/club-3090/commit/297a9821f5c2f0a0489bb86490d9a21055b1357c))
- Add docs/FAQ.md — common questions answered for tweet click-throughs ([1b9374b](https://github.com/noonghunna/club-3090/commit/1b9374b8b5fd47541d168241642cddec8c3b6f04))
- Add docs/EXAMPLES.md — client snippets + IDE / Open WebUI connection ([91b817f](https://github.com/noonghunna/club-3090/commit/91b817fa72d22d54bd9ab029711d8866b008763b))
- README: lead with two-routes framing (matches launch tweet) ([710def5](https://github.com/noonghunna/club-3090/commit/710def58e421aaa2629b19495bef1f1f3bdb76cb))


### 🔧 Pin bumps + upstream

- bump Genesis pin 753344b → fc89395 (v7.66 dev tip) ([7a7efbe](https://github.com/noonghunna/club-3090/commit/7a7efbea0dfd6694abe0bcfcbdb570d85fb9a884))
- v0.20 migration + Genesis v7.65 dev tip + cold-start cache + env-var alignment ([5aa97a2](https://github.com/noonghunna/club-3090/commit/5aa97a25d910012c1a614978665e57fee53934d0))
- Genesis v7.62.x + PN8 on FP8 paths (closes Cliff 1 on tools-text) ([51a4001](https://github.com/noonghunna/club-3090/commit/51a4001af78e7e3cc7d8a0f10fe276c8f10afee6))


### 🛠️ Scripts + tooling

- ci: add Release Drafter for CalVer release notes ([c49db50](https://github.com/noonghunna/club-3090/commit/c49db508e64bb2332822b15fe54239845de7f9a2))
- power-cap-sweep: also sum delta.reasoning (third field-path) ([1528b59](https://github.com/noonghunna/club-3090/commit/1528b591c3900fde4c5fffb6af137063053947b5))
- power-cap-sweep: sum delta.reasoning_content alongside delta.content ([71e5954](https://github.com/noonghunna/club-3090/commit/71e5954ea987ece658ecfa1f232ccf3506a41fbf))
- power-cap-sweep: clamp prefill calibration to model context window ([32f924c](https://github.com/noonghunna/club-3090/commit/32f924c1c4889f26113dcf0f3ae8677339a95a08))
- power-cap-sweep: plateau auto-detection + multi-mode chain docs ([fd11ae6](https://github.com/noonghunna/club-3090/commit/fd11ae64c5dfb29ae0941e29ce96364d85d490cd))
- power-cap-sweep: add SM/mem clock + throttle% + pstate sampling ([ab2796d](https://github.com/noonghunna/club-3090/commit/ab2796dd6eaba09086f03847fa4e8c6cd9d55852))
- power-cap-sweep: time-bounded prefill-heavy + decode-concurrent (Codex round 2) ([1ede998](https://github.com/noonghunna/club-3090/commit/1ede998ced854f970018380dbf829132b3f9fe5f))
- power-cap-sweep: time-bounded streaming bench (Codex Option A redesign) ([7877c04](https://github.com/noonghunna/club-3090/commit/7877c047b55eb80a2941e6da1490389ffbb5aff3))
- power-cap-sweep: 4 cross-card portability fixes ([652103f](https://github.com/noonghunna/club-3090/commit/652103f07405535bea9c1dd659ab3610e4f86443))
- power-cap-sweep: env-overridable bench shape for decode-single mode ([c638c30](https://github.com/noonghunna/club-3090/commit/c638c305873e2a6b109302b2cae1f99fcad5ce43))
- setup.sh: auto-create .env for WSL2 boot-crash workaround (#60) ([4861ee7](https://github.com/noonghunna/club-3090/commit/4861ee7b6bfb6e337de541e44cecc30e3343b9c4))
- power-cap-sweep: --concurrency-stretch N flag for probing headroom past plateau pick ([3991ecc](https://github.com/noonghunna/club-3090/commit/3991ecc5b945fad1eaba1165e7d9a85dc6d80701))
- power-cap-sweep: plateau-detection auto-calibration (saturate headroomy GPUs) ([29e7de5](https://github.com/noonghunna/club-3090/commit/29e7de5a90ea70807c32d33ab4ebca9814f74e55))
- report.sh: engine-aware Active container probes (vllm + llamacpp) ([6fa66d2](https://github.com/noonghunna/club-3090/commit/6fa66d2f97e23563f2c5f3e7965473f3b6672d31))
- report.sh: capture recently-exited containers' boot logs (#60) ([cd980f6](https://github.com/noonghunna/club-3090/commit/cd980f64b7e7276016eae9c4cd47557ed9211ee9))
- setup.sh: add gemma-4-31b model support (#89) ([dd3bccc](https://github.com/noonghunna/club-3090/commit/dd3bcccb05f3027ca7dda6cabca962d4b7a75c5c))
- power-cap-sweep: --concurrency auto for workload-calibrated sweeps (Codex) ([f811457](https://github.com/noonghunna/club-3090/commit/f811457fffaad61c834d6c2b2b32ecca66376fa2))
- power-cap-sweep: --bench-runs N for variance mitigation (Codex) ([f99fad3](https://github.com/noonghunna/club-3090/commit/f99fad3361a577e8360c4c7a1d36531d80216c97))
- power-cap-sweep: document decode-concurrent n=1 variance caveat ([18c74de](https://github.com/noonghunna/club-3090/commit/18c74def0a6b987eecac26883bb13b2f602fe791))
- power-cap-sweep: load-mode flag + concurrent/prefill modes (Codex iteration) ([f387622](https://github.com/noonghunna/club-3090/commit/f38762251b31333a4bde463c3c1af2796bcec28c))
- verify-stress: engine-aware diagnostic hints (closes #87) ([4f01abb](https://github.com/noonghunna/club-3090/commit/4f01abb2d5fb318ee8862db51b19045257f4a69a))
- power-cap-sweep: make CONTAINER optional for host engine builds (#85, #87) ([2bb3cf7](https://github.com/noonghunna/club-3090/commit/2bb3cf72170b57de56358ca4ce4893346ebbabf0))
- scripts(verify-full, soak-test): decouple from docker/vLLM assumptions (#85, #87) ([a8606e3](https://github.com/noonghunna/club-3090/commit/a8606e34398d1c207fcfb6e6c989c2f94e766296))
- power-cap-sweep: fix stale summary footer + add compute-saturation note ([8c26c4b](https://github.com/noonghunna/club-3090/commit/8c26c4b56af0414ff8c0a499076250c6c38cefe3))
- power-cap-sweep: reduce per-cap bench to ~30s for faster sweeps ([a413321](https://github.com/noonghunna/club-3090/commit/a413321ad95667b9c767a8e56ee267657cdc690d))
- power-cap-sweep: 10W default increment + under-load median power sampling ([6d70b72](https://github.com/noonghunna/club-3090/commit/6d70b7287084cfa40dfdcf7470a8234cf8b5dbba))
- power-cap-sweep: auto-derive cap range from card's min/max power limits ([e5c7a34](https://github.com/noonghunna/club-3090/commit/e5c7a34e91e8577f61133693878f1625f92e99fc))
- Add scripts/power-cap-sweep.sh — automated cross-rig power-cap A/B (#83) ([#83](https://github.com/noonghunna/club-3090/pull/83) by @noonghunna)
- scripts: auto-detect running container + port in verify / bench (closes #52 promise) ([29718ca](https://github.com/noonghunna/club-3090/commit/29718cac994a7060e994fc85b898ffbec8fd73c1))
- verify-stress: add 3 probes to cover the bug shapes we missed ([5e745c5](https://github.com/noonghunna/club-3090/commit/5e745c5c85547c028a86fe2bcf83376d61b6c8b5))
- Add scripts/health.sh — operational health check for running server ([e7780c5](https://github.com/noonghunna/club-3090/commit/e7780c556a55f98038b287fca9314a35c88ec1a5))
- Split verify-full.sh → verify-full.sh (fast functional) + verify-stress.sh (boundary) ([5060e22](https://github.com/noonghunna/club-3090/commit/5060e22a6c25320104edf10fe799b4c2c31a2296))


### 🧹 Maintenance

- restructure: promote topology to a directory level (single/dual/multi4) ([acd7ffb](https://github.com/noonghunna/club-3090/commit/acd7ffb67c07a1df4b34ec11a7ec52087f249d96))
- Drop vllm-gemma4-mtp overlay tree (merged upstream as #41745, validated) ([aa99173](https://github.com/noonghunna/club-3090/commit/aa99173e7ad9577e6d95032b67c596c254d4ee13))
- chore(gitignore): allow results/lucebox-*/ — evidence for BENCHMARKS lucebox row ([030f780](https://github.com/noonghunna/club-3090/commit/030f780f24d5c14777ccd8e19d2788c58b7afcd8))
- chore(tools): commit residency-instrument as research tool with framing README (#41, #217) ([ed05d1c](https://github.com/noonghunna/club-3090/commit/ed05d1c35ca804a369108e18915af9e5db5bc4a1))
- chore(results): commit grammar bench evidence + gitignore investigation artifacts (#217) ([d82e898](https://github.com/noonghunna/club-3090/commit/d82e89807aefbcdf9d6b1bcf1ed83ad5f9552617))
- refactor: vendor vllm#40361 Marlin patched files in-repo (drops /opt/ai/vllm-src/ host dep) ([d8b341f](https://github.com/noonghunna/club-3090/commit/d8b341fa8cea9a7dec47c26a5f3afc81fd7e08d2))
- chore: untrack docs/diagnostics/, gitignore the path ([3f18053](https://github.com/noonghunna/club-3090/commit/3f18053659f2f2997574ed6da7317f7e5872f20e))
- Remove no-genesis-mtp.yml (research artifact, not user-facing) ([f4a28b1](https://github.com/noonghunna/club-3090/commit/f4a28b19eb4466d504dcf4e7c532e0d4fac5e967))
- Remove fast-chat.yml; extend P68/P69 disable to default ([37a4895](https://github.com/noonghunna/club-3090/commit/37a4895f6dae510e42729c6502d23e83599894a8))
- Restructure docs around hardware axis: SINGLE_CARD.md + DUAL_CARD.md ([26ac811](https://github.com/noonghunna/club-3090/commit/26ac8118de51480e6c0ecce6c8dc0ceccabc93fb))
- Audit + reconcile dual-card compose headers, patches README, setup output ([0f33561](https://github.com/noonghunna/club-3090/commit/0f33561b6bd85f890cd36d5ada7bfb489e10c6d7))


### 🧹 Other

- benchmarks: add JDWarner #107 TB3 dual-eGPU + mixed-arch row ([fa9df49](https://github.com/noonghunna/club-3090/commit/fa9df49ef2cd55f088db94dba67b3533702e9baa))
- Rename gemma-mtp-fp8.yml → gemma-mtp-int8.yml to match Ampere reality ([160e8fc](https://github.com/noonghunna/club-3090/commit/160e8fce8b5158c9870e4714f8e05bf63fa9460f))
- Two regressions caught + reframe Phase 2 around INT8 PTH (Ampere reality) ([119f296](https://github.com/noonghunna/club-3090/commit/119f2965401c19132f9c654420b742c9eb684b63))
- gemma-mtp-fp8: vendor rebased PR #40391 + stacked tool-parser fixes (#42006 + #41991) ([f93d312](https://github.com/noonghunna/club-3090/commit/f93d31215e20b195e07d4c30d2ad854852c9b7dc))
- gemma-mtp: drop PR #41745 overlay + bump to post-merge nightly ([595be8f](https://github.com/noonghunna/club-3090/commit/595be8fb8eb0442916a3570494ec5b90fc3e33f3))
- llama.cpp: --reasoning-format none default (opencode unblock, #97) ([af00ab7](https://github.com/noonghunna/club-3090/commit/af00ab7bef911ed6127ac900ecc081f9e5293ddc))
- Set dual-nvlink-dflash-noviz --max-model-len default to 188000 ([89c6862](https://github.com/noonghunna/club-3090/commit/89c686288e482a5b3529afd3af01d86157232c51))
- patches: qwen3coder tool-parser deferred-commit sidecar (#72) ([2e00b6d](https://github.com/noonghunna/club-3090/commit/2e00b6d718ea3e30fb0a0a380eaff095c39c098f))
- TQ3 composes: propagate PN34 to remaining 4 (follow-up to #82 audit) ([ab69f65](https://github.com/noonghunna/club-3090/commit/ab69f656910aa00a77da5c06aea9cd9f03041750))
- vllm/default: also enable P98 (belt+suspenders with PN34, follow-up to #82) ([2c7efe6](https://github.com/noonghunna/club-3090/commit/2c7efe61086181dfd6777bd2c1a2e55e2957d2c5))
- vllm/default: add GENESIS_ENABLE_PN34_WORKSPACE_LOCK_RELAX=1 (#82) ([3167497](https://github.com/noonghunna/club-3090/commit/3167497fef643267e42df7009272bb6c062c13fe))
- add dual-nvlink-turbo variant (rebased on v7.72.2 master, sibling-table edits dropped) (#65) ([#65](https://github.com/noonghunna/club-3090/pull/65) by @noonghunna)
- release(v7.72.2-uplift): Genesis pin + vLLM pin + sidecar consolidation (#59) ([#59](https://github.com/noonghunna/club-3090/pull/59) by @noonghunna)
- carnice-bf16mtp: restore original template + qwen3_xml parser ([d57579c](https://github.com/noonghunna/club-3090/commit/d57579c31ae6b4a42d0bf604e0e86364a2e94b85))
- carnice-bf16mtp: JSON tool format + empty think block, no reasoning parser ([a350df7](https://github.com/noonghunna/club-3090/commit/a350df7c911b8c8935980e328a7b4c57f374c70b))
- carnice-bf16mtp: add HF model URL to header ([5da50ec](https://github.com/noonghunna/club-3090/commit/5da50ec8978d64ebcefbf11637921955a6edd0e7))
- carnice-bf16mtp: formal narrative + code bench results ([7fef94f](https://github.com/noonghunna/club-3090/commit/7fef94f600a906687d60f4c4a9da85e3659d9da7))
- carnice-bf16mtp: 2 streams at 262K confirmed + formal bench numbers ([66d42c7](https://github.com/noonghunna/club-3090/commit/66d42c7940cacd011ad2468fcb1320f5384766c0))
- carnice-bf16mtp: 65K context was config choice, not VRAM ceiling — bumped to 262K ([1cf0cb2](https://github.com/noonghunna/club-3090/commit/1cf0cb288e046af486f3ace1ef2295f4944989b2))
- Carnice-V2-27B + BF16 MTP overlay — new compose variant ([bc28542](https://github.com/noonghunna/club-3090/commit/bc28542c5571c929ecee3e6371f30457855e9618))
- extend PN25 v3 + PN30 dst-shaped temp fix to all 4 TQ3 composes ([b875624](https://github.com/noonghunna/club-3090/commit/b875624f2d9ea41d6ead3a8563f9ef37ffbdb59c))
- Genesis pin d89a089 → 753344b + cross-rig validation of Sander's PN30/PN31 ([2b5ab4d](https://github.com/noonghunna/club-3090/commit/2b5ab4d0cf761e895772290ecaf45573727a0553))
- cliffs: v0.20 unblock recipe + 50K-stress-PASSES finding ([9506561](https://github.com/noonghunna/club-3090/commit/9506561ba8fdc35ef515a17275a2c94a5bec1e69))
- cliffs: document P38 silently no-op'd on TurboQuant KV path ([91355b8](https://github.com/noonghunna/club-3090/commit/91355b8fd577fc172f3f6d2af035d06b5ce08ec7))
- long-text/long-vision/bounded-thinking: middle-ground recovery 130K → 175K / 120K → 140K ([383b5cc](https://github.com/noonghunna/club-3090/commit/383b5cc38197d2ffa68a001c1e0c4c60877d99fe))
- long-text/long-vision: enable P37 + back off context for activation headroom ([1a931b4](https://github.com/noonghunna/club-3090/commit/1a931b4042090f182266aa150fa0e31d15afdbd5))
- genesis: bump pin v7.62 → v7.64 + add compile-safe FFN sidecar (#16) ([53d0663](https://github.com/noonghunna/club-3090/commit/53d0663a50c91f0a929917ae6390303842508e9e))
- Add local FA max seqlen clamp sidecar ([9f06a0f](https://github.com/noonghunna/club-3090/commit/9f06a0fe79e8e4f55b438c2e2427b8738e72d1cf))
- Fix local PN12 activation pool anchor ([41eabac](https://github.com/noonghunna/club-3090/commit/41eabac17b0b8b558121e213be1498855be314d6))
- CLIFFS: document PN12-is-partial finding (full stack still hits wall) ([537875a](https://github.com/noonghunna/club-3090/commit/537875a7fd1235ef21006ef1c5f5c2d5aabee74a))
- Add genesis #11 row to UPSTREAM.md ([bb406f9](https://github.com/noonghunna/club-3090/commit/bb406f90f16d2c59a0512b060f7af3028140e02a))
- Add Max ctx column to TL;DR + perf-summary tables on both pages ([e94c2e7](https://github.com/noonghunna/club-3090/commit/e94c2e78c4176704f4dffe93137af6f9d56f201a))
- DUAL_CARD: promote perf chart to top, parallel to SINGLE_CARD ([19fb8e7](https://github.com/noonghunna/club-3090/commit/19fb8e730f5f009f73ceef0e31ced393a2f9b2c2))
- Disable P68/P69 on long-vision, long-text, dual-turbo too ([f0cbcc6](https://github.com/noonghunna/club-3090/commit/f0cbcc6a9c9333af4dfaf6a7267ff8a93767a157))
- Disable Genesis P68/P69 in shipped composes (silent-stop bugfix) ([aab8ff4](https://github.com/noonghunna/club-3090/commit/aab8ff4a0e1eddc4c53ab24ef31ff748c54f84c8))
- Split charts per GPU-count page; chart sources land in tools/charts/ ([3742244](https://github.com/noonghunna/club-3090/commit/3742244e4d98960732569551490a64c62a23d1d8))
- Move performance chart into docs/img/ alongside vram-budget-dual ([2e3ae0c](https://github.com/noonghunna/club-3090/commit/2e3ae0c7861b4a5f74bdec0bff1b8cdca399a837))
- UX polish: pre-flight checks + cards-first wizard + PNG embeds ([abc06c3](https://github.com/noonghunna/club-3090/commit/abc06c3e3317ab2472242f8410a0d105f3631a16))
- FAQ: add VS Code Copilot LLM Gateway entry ([f275bf5](https://github.com/noonghunna/club-3090/commit/f275bf502a9ac914f011d750c1f63486ce981436))
- Add CONTRIBUTING.md — what kind of PRs land cleanly ([0c261eb](https://github.com/noonghunna/club-3090/commit/0c261ebcdfaf8bd057195d007eee28dfc5922085))
- CHANGELOG: capture post-launch polish day in cross + per-model logs ([1cc6ee6](https://github.com/noonghunna/club-3090/commit/1cc6ee6e24f991bed4a63eb084c82bea0a17bf21))
- Add launch.sh wizard + switch.sh stateless variant switcher ([4b77ed5](https://github.com/noonghunna/club-3090/commit/4b77ed5eb1eee64bbf913a332f38a54746c17d05))
- Add per-card VRAM allocation diagram + reference from model README ([88523b3](https://github.com/noonghunna/club-3090/commit/88523b3d05985476ae5bcbaeee05aab4d091319e))
- Cite Kaitchup Qwen3.6-27B GGUF eval as quant-quality lens ([b7ef91f](https://github.com/noonghunna/club-3090/commit/b7ef91f9518d5b8f521d2b850570722322c4ea3b))
- Pin Genesis to exact tested commit + add .env.example + issue templates ([ec704e4](https://github.com/noonghunna/club-3090/commit/ec704e4e2e86d8ff2ec990d8d544427f3e957dcd))
- Dual-card re-bench on club-3090 substrate + fix dual-turbo mount path ([c701474](https://github.com/noonghunna/club-3090/commit/c70147426dd241e894186f40bb3207a53f43c8df))
- dual-turbo: switch kv-cache-dtype k8v4 → 3bit_nc to align with test findings ([3e1f5f6](https://github.com/noonghunna/club-3090/commit/3e1f5f61c0475474461008a71d54ca39ddc908b5))
- Pin Genesis version + fix MODEL_DIR defaults + clean stale headers ([7f00e52](https://github.com/noonghunna/club-3090/commit/7f00e5214072491637ba7b02cdec2c9e8135b445))
- Fix .gitignore + add the entire models/ tree (initial commit was incomplete) ([2511a98](https://github.com/noonghunna/club-3090/commit/2511a981109b983d05247a485db8bdf999c6d38e))
- Initial commit — club-3090: model-agnostic LLM serving recipes for RTX 3090 ([3fa3333](https://github.com/noonghunna/club-3090/commit/3fa33332ce12b042c171fc98ad21fe412c0f92a0))



[Pin: `git checkout v2026.05.09`]

