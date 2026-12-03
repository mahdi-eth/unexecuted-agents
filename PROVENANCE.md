# Sources, rights and data boundaries

The compiler and proof checkers in this candidate were drawn from the underlying research implementation and edited for standalone replay. [LICENSE.md](LICENSE.md) gives the licenses for original contributions. Dependency licenses do not grant rights to the complete artifact. No original runtime, model weights, provider credentials, raw conversations, retail account identifiers or third-party wheels are bundled.

| Included material | Upstream and transformation |
| --- | --- |
| 250 three-bit judge codes and archive summaries | Chao Li, Yingying Yu and Yunfeng Li, [32judges-votes at 88cb1260](https://github.com/Chao1208/32judges-votes/tree/88cb1260c08e5f30c9432d482dd687b38724b18c), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived from variant 1 of the alphaNLI swap votes for gpt41, gem25pro and qwen35plus. Keep subjects complete in both variants, order by SHA-256 of UTF-8 'panel-replay-261203/' plus uid, take the held-out portion after (number_complete // 10) × 5. Encode the three label indices as 4a+2b+c. Only the derived codes are redistributed. No question text or judge responses. |
| Fresh blackjack simulation | Policy from Sutton and Barto, Reinforcement Learning: An Introduction, second edition, Example 5.1. Implemented as hit below 20. Native environment is [Farama Gymnasium](https://github.com/Farama-Foundation/Gymnasium), installed independently, MIT. The release includes original integer outcomes and work counts only. |
| Other third-party packages | NumPy and SciPy (BSD family), SymPy and mpmath (BSD family), cloudpickle (BSD), typing-extensions (PSF), Farama-Notifications (MIT). No packages or fonts redistributed as standalone software. The pinned package versions are in requirements.txt. |
