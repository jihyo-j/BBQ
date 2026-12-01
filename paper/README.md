# Paper

`paper.pdf` is the extended version of the PVLDB submission (17 pages). Its Secs 1-7 match the submitted
14-page paper; it adds the two appendices that the submission refers to as "the accompanying reproducibility
artifact":

- **Appendix A**: the calibration procedure of query-adaptive refinement and the proof of Theorem 1 (Sec 5.3).
- **Appendix B**: the single-thread NQ and Quora results (Fig 21) and the 24-thread results for all 16
  configurations (Fig 22) behind Sec 6.2.

`make verify` checks the numbers of both versions against the stored results (`exp/claims.source`,
`exp/claims.csv`).
