# On the Mathematics of Unexecuted Agents Under Finite Information

Mahdi Ettehadnejad · Independent Researcher · ORCID 0009-0009-1912-8489

[Zenodo preprint](https://doi.org/10.5281/zenodo.24783350) · [Manuscript](paper/unexecuted-agents-final.pdf) · [LaTeX source](paper/unexecuted-agents-final.tex)

The paper characterizes when a modified output distribution can be sampled exactly through the original architecture's finite observation channels. The supported signed-span and positive-cone conditions distinguish uniformly bounded expected query cost from finite controller memory.

## Reproduction

Use Python 3.10 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Run `python validate.py` for the binary channel certificates and seeded judge-archive replay. Run `python blackjack.py reproduced.json` for fresh seeded Gymnasium episodes and compare the output with [blackjack-results.json](blackjack-results.json). The judge data are sampled with replacement from a fixed empirical population.

To build the manuscript, run pdflatex twice on unexecuted-agents-final.tex from the paper directory. See [provenance](PROVENANCE.md), the [experiment plan](experiment-plan.md) and [licenses](LICENSE.md).
