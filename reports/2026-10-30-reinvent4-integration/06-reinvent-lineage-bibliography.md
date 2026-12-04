# The REINVENT lineage: papers from v1 to v4

Status: reference list, 2026-11-04. Everything below was checked against the publisher
record (DOI, volume, pages) rather than taken from a secondary summary. Where a preprint
and a journal version differ in title, both are given — that is the usual trap when
chasing these citations.

Read this as four layers, because that is how the codebase is actually built:

1. **Platform releases** — the four things named "REINVENT".
2. **Generators (priors)** — the models you select with `prior_file`.
3. **Optimization algorithms** — what the RL loop does on top of a generator.
4. **Third-party work built on REINVENT** — the sample-efficiency line that our own
   benchmark sits next to.

---

## 1. Platform releases

| Ver. | Paper | Venue | DOI |
|---|---|---|---|
| v1 | Olivecrona, Blaschke, Engkvist, Chen. *Molecular de-novo design through deep reinforcement learning* | J. Cheminform. **9**:48 (2017) | [10.1186/s13321-017-0235-x](https://doi.org/10.1186/s13321-017-0235-x) |
| v2 | Blaschke, Arús-Pous, Chen, Margreitter, Tyrchan, Engkvist, Papadopoulos, Patronov. *REINVENT 2.0: An AI Tool for De Novo Drug Design* | J. Chem. Inf. Model. **60**(12), 5918–5922 (2020) | [10.1021/acs.jcim.0c00915](https://doi.org/10.1021/acs.jcim.0c00915) |
| v3 | **No paper.** Software release only | Zenodo, REINVENT 3.2 (2022) | [10.5281/zenodo.6502363](https://doi.org/10.5281/zenodo.6502363) |
| v4 | Loeffler, He, Tibo, Janet, Voronov, Mervin, Engkvist. *Reinvent 4: Modern AI–driven generative molecule design* | J. Cheminform. **16**:20 (2024) | [10.1186/s13321-024-00812-5](https://doi.org/10.1186/s13321-024-00812-5) |

Notes:

- **v1 is the one that matters conceptually.** The augmented likelihood
  `log P_aug(T) = log P_prior(T) + σ·S(T)` that our integration inherits is defined there,
  and nothing in v2/v3/v4 changes it. If you read one paper, read this one.
- **v2 is an application note**, ~5 pages. It describes the productionized rewrite
  (scoring component framework, diversity filters, the inception buffer) rather than a new
  method. Short and worth skimming for the vocabulary our configs use.
- **v3 was never written up.** The curriculum-learning paper (§3) is the closest thing to
  a v3 method paper, and the Nature MI code link points at the v3 repo. Cite the Zenodo
  DOI if you need to pin the version.
- **v4 is a consolidation paper**: v1, v2, LibInvent, LinkInvent and Mol2Mol were separate
  codebases and are now one. The comparison table is against REINVENT 2.0 and DrugEx v3.
  It is the citation for the software we pinned at v4.5.11, but it introduces no new
  algorithm.

---

## 2. Generators (the priors)

These are the models behind `prior_file`. Each has its own paper; the platform papers do
not describe them in any depth.

### Reinvent (de novo SMILES RNN) — what `hit`/`spec` uses

- Olivecrona et al. 2017 — above.
- Arús-Pous, Johansson, Prykhodko, Bjerrum, Tyrchan, Reymond, Chen, Engkvist.
  *Randomized SMILES strings improve the quality of molecular generative models.*
  J. Cheminform. **11**:71 (2019). [10.1186/s13321-019-0393-0](https://doi.org/10.1186/s13321-019-0393-0)
  — why the prior is trained on randomized rather than canonical SMILES. Directly relevant
  to us: it is the reason REINVENT4's score cache keys on raw SMILES and therefore the
  reason we run with `no_cache = True` and do our own canonical-SMILES budget accounting.

### LibInvent (R-group decoration) — what `lead_libinvent` uses

- Fialková, Zhao, Papadopoulos, Engkvist, Bjerrum, Kogej, Patronov.
  *LibINVENT: Reaction-based Generative Scaffold Decoration for in Silico Library Design.*
  J. Chem. Inf. Model. **62**(9), 2046–2063 (2022). [10.1021/acs.jcim.1c00469](https://doi.org/10.1021/acs.jcim.1c00469)
- Predecessor, and the clearer read of the two on the architecture:
  Arús-Pous, Patronov, Bjerrum, Tyrchan, Reymond, Chen, Engkvist.
  *SMILES-based deep generative scaffold decorator for de-novo drug design.*
  J. Cheminform. **12**:38 (2020). [10.1186/s13321-020-00441-8](https://doi.org/10.1186/s13321-020-00441-8)

### Mol2Mol (similarity transformer) — what `lead_m2m` uses

There is no paper called "Mol2Mol". It is the product of three papers in sequence:

1. He, You, Sandström, Nittinger, Bjerrum, Tyrchan, Czechtizky, Engkvist.
   *Molecular optimization by capturing chemist's intuition using deep neural networks.*
   J. Cheminform. **13**:26 (2021). [10.1186/s13321-021-00497-0](https://doi.org/10.1186/s13321-021-00497-0)
   — the matched-molecular-pair transformer. The seq2seq/Transformer/HierG2G comparison.
2. He, Nittinger, Tyrchan, Czechtizky, Patronov, Bjerrum, Engkvist.
   *Transformer-based molecular optimization beyond matched molecular pairs.*
   J. Cheminform. **14**:18 (2022). [10.1186/s13321-022-00599-3](https://doi.org/10.1186/s13321-022-00599-3)
   — **this is the one that creates the similarity tiers.** Training pairs are built by
   Tanimoto similarity rather than by MMP rules, which is exactly where `.m2m_high` and
   `.m2m_medium` come from and why our `M2M_PRIOR_CUTOFF = 0.5` exists.
3. Tibo, He, Janet, Nittinger, Engkvist.
   *Exhaustive local chemical space exploration using a transformer model.*
   Nat. Commun. **15**:7315 (2024). [10.1038/s41467-024-51672-4](https://doi.org/10.1038/s41467-024-51672-4)
   — the similarity-kernel-regularized transformer trained on ~200 billion pairs; this is
   the current shipped prior. Read it if you want to know how tightly the generated
   neighbourhood actually tracks the similarity constraint, which is precisely the question
   our lead task asks.

### LinkInvent (linker design) — not used by us

- Guo, Knuth, Margreitter, Janet, Papadopoulos, Engkvist, Patronov.
  *Link-INVENT: generative linker design with reinforcement learning.*
  Digital Discovery **2**, 392–408 (2023). [10.1039/D2DD00115B](https://doi.org/10.1039/D2DD00115B)

### Pepinvent (peptides) — not used by us

- Geylan, Janet, Tibo, He, Sadybekov, Mervin, Engkvist, Oliveira.
  *PepINVENT: generative peptide design beyond natural amino acids.*
  Chem. Sci. **16**, 8682–8696 (2025). [10.1039/D4SC07642G](https://doi.org/10.1039/D4SC07642G).
  Preprint [arXiv:2409.14040](https://arxiv.org/abs/2409.14040).

---

## 3. Optimization algorithms inside REINVENT

The RL loop is not one algorithm; these are the pieces you can switch on.

- **DAP / the augmented likelihood** — Olivecrona 2017 (§1). This is the default and what
  our integration runs.
- **Diversity filters / memory unit** —
  Blaschke, Engkvist, Bajorath, Chen. *Memory-assisted reinforcement learning for diverse
  molecular de novo design.* J. Cheminform. **12**:68 (2020).
  [10.1186/s13321-020-00473-0](https://doi.org/10.1186/s13321-020-00473-0).
  The scaffold-bucket filter that zeroes the reward once a scaffold is over-represented.
  **Relevant decision for us:** this changes the effective objective, so turning it on is
  an ablation, not a default.
- **Curriculum learning** —
  Guo, Fialková, Arango, Margreitter, Janet, Papadopoulos, Engkvist, Patronov.
  *Improving de novo molecular design with curriculum learning.*
  Nat. Mach. Intell. **4**, 555–563 (2022). [10.1038/s42256-022-00494-4](https://doi.org/10.1038/s42256-022-00494-4).
  Staged objectives of increasing difficulty; this is the `[[stage]]` mechanism our configs
  use (we use a single stage).
- **A systematic comparison of RL algorithms on this exact generator** —
  Svensson, Tyrchan, Engkvist, Haghir Chehreghani.
  *Utilizing reinforcement learning for de novo drug design.*
  Machine Learning **113**, 4811–4843 (2024). [10.1007/s10994-024-06519-w](https://doi.org/10.1007/s10994-024-06519-w).
  Preprint [arXiv:2303.17615](https://arxiv.org/abs/2303.17615).
  On- vs off-policy, replay buffers, and the finding that updating on low-scoring molecules
  too helps structural diversity. **The most useful single paper if you want to argue about
  which REINVENT variant we should be benchmarking.**

---

## 4. Third-party work built on REINVENT (the sample-efficiency line)

This is the context our benchmark lives in — these papers all treat REINVENT as the
baseline under a fixed oracle budget, which is exactly our setting.

- Guo, Schwaller. *Augmented Memory: Sample-Efficient Generative Molecular Design with
  Reinforcement Learning.* JACS Au **4**(6), 2160–2172 (2024).
  [10.1021/jacsau.4c00066](https://doi.org/10.1021/jacsau.4c00066).
  Preprint [arXiv:2305.16160](https://arxiv.org/abs/2305.16160) (under the earlier title
  *Capitalizing on Experience Replay to Accelerate De Novo Molecular Design*).
  Experience replay + SMILES augmentation, plus Selective Memory Purge for diversity.
  This is Saturn's direct ancestor.
- Guo, Schwaller. *Beam Enumeration: Probabilistic Explainability For Sample Efficient
  Self-conditioned Molecular Design.* ICLR 2024.
  [arXiv:2309.13957](https://arxiv.org/abs/2309.13957).
  Applied to both Augmented Memory and plain REINVENT.
- Gao, Fu, Sun, Coley. *Sample Efficiency Matters: A Benchmark for Practical Molecular
  Optimization* (PMO). NeurIPS 2022 Datasets & Benchmarks.
  [arXiv:2206.12411](https://arxiv.org/abs/2206.12411).
  Not a REINVENT paper, but the reason REINVENT is the baseline everyone reports against:
  PMO found it the most sample-efficient method on average over 23 tasks.

---

## Suggested reading order

If the goal is to justify our integration choices rather than to read everything:

1. Olivecrona 2017 — the algorithm we are actually running.
2. He 2022 (*beyond MMPs*) — where the `.m2m_high` / `.m2m_medium` split comes from.
3. Svensson 2024 — what else the RL loop could have been.
4. Loeffler 2024 — the software citation, skim only.
5. Guo & Schwaller 2024 (Augmented Memory) — the method our benchmark already contains,
   to see how REINVENT is used as its baseline.

## Caveats

- `10.1021/acs.jcim.0c00915` (REINVENT 2.0) was reconstructed from the JCIM volume/page
  record; the PubMed ID is 33118816 if you want to double-check it.
- The LibINVENT paper carries a 2021 ChemRxiv/received date and a 2022 issue date. Cite
  2022 (the JCIM issue) to match how REINVENT 4 cites it.
- "Mol2Mol" and "Pepinvent" are codebase names, not paper titles; searching for them
  directly returns nothing useful.
