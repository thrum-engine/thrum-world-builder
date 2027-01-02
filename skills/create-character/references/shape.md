# When the sculpt came out wrong

The sculpt is fitted to all views at once by `-m thrum_pipeline.sculpt.joint.run <workspace> --tag <tag>`.
`…joint.checks <workspace>` judges each layer before it: the views, the masks, the normals and the depth. Look at the
sculpt in `/sculpt.html` on the page's server.

Start with the views and their maps at full size. Views that contradict each other, pockets of background between
fingers, seams and flat depth all end up in the sculpt, and no setting of the solver takes them out. Hands and ears need
enough pixels of their own.

- **The strict audit is not a target.** `verify/sculpt_fidelity/audit_cli.py` is useful for finding where sculpt and maps
  part, but even the true mesh of a known body fails it. Compare a count with that control and never work toward zero.
- **Depth made from normals alone** can't tell that an arm is in front of the body. The depth maps are needed for it.
- **Side outlines held at full strength to the end** leave creases down the middle of the body.
- **Crumpled hands** usually come from the pose of the fingers, which have a fit of their own, and not from too little
  smoothing.
- **The body model already touches itself** in the mouth, armpits and elbows before anything is fitted. Compare with it
  before you blame a change.

[The ledger](../../../craft/docs/ledger-joint-sculpt.md) holds what was measured, and what was tried and left.
Read it before you design another way round a problem.
