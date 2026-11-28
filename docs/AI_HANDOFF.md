# Paste this brief into ChatGPT or Claude with the repository files

> **Historical brief** (written before the model side existed). The modules it
> asks for are implemented on `feat/nawshin-tabdpt-adapter`. For a new assistant
> session, give it [Nawshin's final handoff](NAWSHIN_FINAL_HANDOFF.md) and the
> README as well, so that it does not recreate existing modules.

I am Nawshin, collaborating with Ashna on an approved Track 2 deep learning course
project: Query-Conditioned Context Alignment for Robust Tabular Foundation Models.
Help me implement my model/inference part while reusing Ashna's tested components.
Do not redesign the project or assume that a planned task has been completed.

## Evidence and access

Read README.md, docs/NAWSHIN_HANDOFF.md, docs/interfaces.md, docs/protocol.md,
docs/preparation_grid.md, docs/METHODS_EXPLAINED.md and VALIDATION.md. Inspect the
actual code before suggesting API calls. Check the current branch and any model
files; this brief records a preparation milestone, not my current branch status.

Ashna's supplied LS6 logs show 44 passing unit tests and 54 successful real-data
preparations, zero failures. They establish no TabDPT prediction scores, paper
reproduction or alignment gains. scripts/smoke_data_pipeline.py uses fake
probabilities and mock contexts; never treat its metrics as research results.

The repository is https://github.com/Ashna-Nawar-Ahmed/tabdpt-context-alignment .
If you cannot access it, say so. I can provide an authorized connected repository
or a downloaded source ZIP. Do not assume a GitHub collaborator invite gives you
access, and do not ask for passwords, private keys or tokens in chat.

## Requirements and experiment boundaries

The backbone remains frozen. Inspect the official TabDPT-inference repository
and compatible checkpoint to pin a paper-compatible implementation. The precise
release/retrieval hook is not established by Ashna's preparation package.

E1 is the original Diabetes Table 2 reproduction: reported 72.01% accuracy, 10
labeled examples per class, semi-supervised pseudo-labeling, 50 paper seeds.
The initial team plan was five seeds, explicitly a partial reproduction.
Verify these details against the original sources and record deviations.
Do not silently replace the original preprocessing/sampling with our extension.

Extension data are Diabetes 37, Credit-g 31 and QSAR Biodegradation 1494 on
OpenML. The extension uses split seed 42 and a stratified 60/20/20 split.
Diabetes converts invalid zeros in plas/pres/skin/insu/mass to missing; zero
pregnancies remains valid. The raw E1 loader does not perform this cleaning.

Mask observed query values only. Preserve natural/synthetic masks separately;
alignment uses their union before imputation. Avoid all-missing queries. Random
cell hiding is constrained MCAR; shared-column rates are rounded and constrained,
so realized rates can differ. Save actual rates and safeguard counts.

M0: no added query missingness, original context; a separate reference.
M1: incomplete query, original context with native model handling.
M2: same query, random context columns matching its missing-column count.
M3: same query, context columns masked exactly where the query is missing.
M4: same query, mask a subset of missing columns; include a random equal-size
subset control. Feature-ranking and validation settings need coordination.
I1: training-only median/mode query repair, unchanged context.
I2: training-only mixed-type kNN query repair (k=5), unchanged context.

For paired comparisons, retrieve contexts from incomplete queries and freeze
their IDs for M1–M4 and I1/I2. Keep context labels unchanged. No intentionally
hidden query values or test labels may enter inference, retrieval, imputation,
scaling or method selection. Use validation data for M4 settings; test is final.

Professor's required changes: audit native NaN/standardization behavior; describe
M3 as feature suppression if that is what it does; include a stronger imputation
baseline; handle Pima zeros explicitly; expand beyond the original scope with
additional datasets or a second model. The original three datasets do not by
themselves prove that expansion. Related papers concern TabPFN v2/TabICLv2, not
TabDPT; our TabDPT investigation is not a reproduction of their experiments.

## Existing code and your task

Ashna provides contracts.py, data.py, missingness.py, imputation.py, evaluation.py,
preparation.py and fixtures.py under src/tabdpt_ext, plus tests and CLI scripts.
The grid config produces 54 input conditions, not 54 completed model experiments.
Inspect docs/NAWSHIN_HANDOFF.md for a runnable saved-input loading example.

Implement or inspect backbone/retrieval/alignment modules and the original paper
reproduction on my branch. Proposed interface names are not official TabDPT APIs.
Return probabilities [queries, 2], explicit class order, cached context IDs and
real provenance. Honor source row order and feature schema, and map original
columns to encoded columns if necessary. Do not standardize repaired values a
second time accidentally; Ashna's imputers return original units.

Inspect official dependencies before combining environments. Do not change the
data dependency pins casually. Do not use admin/root commands on university
servers. Ask about my own compute access instead of assuming access to Ashna's
LS6 account or allocation. Separate environments can exchange JSON/NPZ inputs.

Keep implementation simple and reviewable: state the purpose of each change,
test meaningful failure cases, record limitations, and avoid unused scaffolding.
Start with the existing fixture, then a small validation inference run before a
large grid. No invented results, undocumented protocol changes or placeholder
model metadata in real runs. Preserve the exact shared data semantics.

Both authors must explain the code and decisions in a 10–15 minute presentation
and Q&A. Help us understand each implementation choice, not just execute code.
The report requires honest Contributions and Use of AI Tools sections.

## How to share this brief

For a new assistant session, attach the current repository source ZIP with this
file, or connect the repository through an authorized integration. Include the
branch/commit you are using and your latest relevant terminal output. A source
ZIP needs no datasets, checkpoints or credentials. If continuing from an older
session, explicitly identify changed files and the latest milestone so it does
not recreate modules that already exist.
