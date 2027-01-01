# Tissue response in the dressed viewer

## What the fit means

This is a reduced model for animation. The geometry supplies the outer surface, regional boundaries, limb axes, joint locations, estimated build, and the projection and width of the nose. A photograph cannot distinguish underlying cartilage, a ligament, an individual muscle belly and fat. We estimate those from a registered template and published population data. Values below are engineering assumptions unless the source measured that particular quantity. None are material measurements of the person being rendered.

The body solver infers a deep boundary and an outer layer on the shared quad cage. Its inversion-safe minimum thicknesses are numerical requirements. In particular, a minimum inner cell is poor evidence of a muscle behind the nose. `softbody/material.py` partitions the shell into epidermis, dermis, subcutaneous fat, muscle and fibrous support. It also describes abdominal backing, bony prominences, retaining attachments, and tendon paths. The original skeleton and outer sculpt stay unchanged.

## Material model

* The face and body use regional skin thickness priors. Compare [facial ultrasound](https://pmc.ncbi.nlm.nih.gov/articles/PMC10370326/) and [skin at multiple body sites](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838783/). Forearm, leg, palm and sole values follow the orientation of the subject's own bones. Missing regions use interpolation. Inter-study variation is appreciable. The epidermal split, eyelids and load-bearing pads are approximate.
* The nasal envelope uses [five CT locations](https://pmc.ncbi.nlm.nih.gov/articles/PMC6735417/) measured from the surface to its backing. Only the outer landmarks are available on a sculpt. A projection of the eye-to-tip axis estimates where bone gives way to upper cartilage. The lower cartilage is represented by a shared displacement with a smooth boundary at the bridge, septal base and outer wings. It carries the alae and inner rim with the tip. This omits independent left and right bending and local buckling.
* The tip force curve has an anchor of 1.6 N for a 2.5 mm displacement, the preoperative mean in a [six-specimen compression experiment](https://pubmed.ncbi.nlm.nih.gov/26379117/). The nonlinear continuation, scaling by span and short nonoscillating return are estimates. [Human nasal support varies with site and measurement method](https://pubmed.ncbi.nlm.nih.gov/42993309/). A single calibration point cannot predict every live nose. The finger's default 1.6 N is a repeatable demonstration load. A click does not measure pressure.
* The fibrous support follows [facial fascia and retaining attachments](https://pmc.ncbi.nlm.nih.gov/articles/PMC11195933/). The orbital margin, malar region, jaw, palm, sole, spine and breastbone receive distributed restraint. These are interpolated bands. There are no scanned attachment points. The existing paired muscle and tendon paths provide local activation when the full motion solver is running.
* The contact model treats layers in series under shear and attachments as a parallel path. Skin tension increases as the surface stretches. A finite layer over firm backing stiffens under a broad pad. Healthy skin is [nonlinear and multilayered](https://pmc.ncbi.nlm.nih.gov/articles/PMC8154831/). This approximation collapses the papillary and reticular dermis into one elastic layer. The effective shear moduli, strain limit and damping are simulation parameters. They do not model fluid transport, disease or injury.
* Normal pressure builds continuously. Tangential grip adds a lateral load bounded by the contact force. The same press should never jump to a different normal force when dragging starts. The shell has its own limit and recovery based on depth, mass and stiffness. The broad tip displacement is separate from the small amount of local compression. The surface gradient changes the normal. CPU picking and the vertex shader consume the same field.
* The older tetrahedral body and the fitted motion worker have different discretisations. A successful contact test cannot certify either solver's response to a landing. Test those separately with the actual motion library, garments, free response, and volume and penetration checks.

## Rebuild and inspect

The `flesh` step in `person.py` writes `web/public/lab/playground/tissue-{id}.bin` for the clothed GLB. The field includes its source digest, surface layout, support geometry, layer depths, attachment strengths and driver indices. The motion verifier checks the digest and layout before adding it to a build receipt. An older GLB can use the small shared fallback only when its ordered UVs match. A bone-based estimate remains for other topologies.

To rebuild just the contact material on an existing actor, run this inside the Mac queue, substituting the published actor ID for `$ACTOR`.

```sh
THRUM_OFFLINE=1 python3 workspace/studies/tools/turn.py --gb 4 --name tissue -- \
  .venv/bin/python -m thrum_pipeline.sculpt.joint.softbody.response "$ACTOR"
```

Open `/showcase.html?c=<id>&keep=1&open=touch&choice=nose` on the local viewer and reload any previously open copy. Compare neutral, press, tangential drag, reversal, hold and release from the front and in profile. Check the bridge, central tip, off-centre wing, upper cheek, free cheek and forearm. Reject a pinched nostril rim, hard circular lip, creeping contact, overshoot on a bony site, movement across disconnected surfaces or a second pull from the body worker. Compare the neutral outline to the same person's clothed reference. A still portrait cannot establish the correct displacement under force.
