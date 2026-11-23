# Related-work wording to retain

Per the supplied instructor feedback, Rehman & Mir and Cai study missingness or
corruption in TabPFN v2 and TabICLv2, not TabDPT. They motivate this extension;
our TabDPT experiments are a new investigation, not a reproduction of their
TabPFN/TabICL findings. Cai's median/mode and missForest repair methods are relevant
reference baselines. Our implemented I1 is train-pool median/mode, and I2 is a
documented mixed-type kNN repair. We have not implemented or reproduced missForest.

The course extension tests query-conditioned context masking, including partial
alignment. If native NaN handling makes aligned columns constant, describe M3 as
feature suppression and evaluate it against imputation; do not claim a novel
missing-value representation or modification of Transformer weights.

Sources to check when writing the final report:
- https://journal.50sea.com/index.php/IJIST/article/view/2090
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7545720
- https://proceedings.neurips.cc/paper_files/paper/2025/hash/fc0e3f908a2116ba529ad0a1530a3675-Abstract-Conference.html

These notes preserve the approved framing; they are not an independent literature
verification or a claim of priority.
