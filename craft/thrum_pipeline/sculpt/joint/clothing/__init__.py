"""Clothes made the way clothes are made: flat panels cut to a body's measurements, sewn, draped, and worn.

    python -m thrum_pipeline.sculpt.joint.clothing workspace/joint/ciara2 --tag v6 --publish ciara

A pattern is data (`patterns/*.json`): outlines whose points are sums of tape measurements and a few design choices.
`body` takes the measurements, `pattern` grades the outlines, `mesh` cuts and notches them, `sew` puts them together
around the body with the same solver the browser runs (`web/lab/clothing/cloth.rs`), `check` wears them through a walk.
"""
