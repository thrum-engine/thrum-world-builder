# Joint sculpt ledger

Turning ten photographs into a finished, animated character. Started 29 December 2026. Ciara and Henrik are the two proving characters.
What is done is in the code and its tests; this page holds how to run it, what was measured and what was left behind.

## Run it

From `craft/`, with `THRUM_OFFLINE=1`. `<ws>` is a folder in `workspace/joint/`.

| Step | Command (`.venv/bin/python -m thrum_pipeline.sculpt.joint.…`) |
|---|---|
| Copy a passed turnaround and make its maps (GPU) | `maps <ws> --from <playground project>` |
| Check every layer before fitting | `checks <ws>` |
| Sculpt | `run <ws> --tag v1` |
| Check the fit agrees with the maps | `checks <ws> entry` |
| Show it in the Sculpt Inspector | `publish <ws> --tag v1 --id ciara --name Ciara` |
| Textures, face, movement, soft flesh | `actor <ws> --tag v1 --publish Ciara` |
| Check limbs do not pass through the body | `motion_check <ws>/v1/actor/character.glb` |

Current builds: `ciara2/v6` and `henrik2/v3`. The viewers need `npm run dev -- --port 5173 --strictPort`: `/sculpt.html` for the sculpt, `/actor.html?c=ciara` and `?c=henrik` for the characters.

## Measured

| Question | Answer | How |
|---|---|---|
| Which normal model? | Sapiens2. Median error 3.3° averaged over 22 rendered views of three bodies. Lotus, on two of those views, 9.4° against 2.9° for Sapiens2 | `scripts/render_map_benchmark.py`, true geometry normals |
| 1B or 5B? | Level overall (3.5° and 3.7°). 5B is better on heads (3.8° against 4.6°) and relief | same |
| Which settings? | Whole frame for broad shape, half-height crops for forms, quarter-height crops for relief, both models, each view also predicted mirrored: 3.3° median, 7.7° at the 95th percentile | same |
| Which depth? | Sapiens2 5B point map: 4.5 mm median and 22.5 mm at the 95th percentile after removing tilt. Depth integrated from normals reaches 73 mm even from true normals, because it cannot see that an arm is in front of the body | same |
| How true is the sculpt? | On a known heavy body, median / 95th percentile: body 1.2 / 3.5 mm, head 0.9 / 2.3, feet 1.3 / 3.7, hands 3.7 / 12.7 (`bench/heavy/h3`, before the left-right preference; with it the surface step scores 1.0 / 3.7, 0.9 / 2.3, 1.3 / 3.5, 4.2 / 13.2) | `scripts/score_sculpt_benchmark.py` |
| Do the photographs have perspective? | Yes. Fitting one lens number per character put Ciara's camera about 7.5 m away and lowered her error by a fifth; rendered bodies without perspective stayed at zero | `State.lens` |
| Where did the creases down the midline come from? | Side-view outlines held at full strength to the last round. Letting them give way to the normals removed them from both heads. The known body never had them, because its views agree | length of sharp lines the photographs' normals do not show |
| Where did the crumpled hands come from? | Finger pose, not smoothness: fingers barely moved in the whole-body fit. They now get their own fit (Ciara 692 sharp folds to 88) | `fit_hands` |
| Can the strict audit be passed? | Not by any body yet. The true mesh of the known body, scored against its own maps, fails 16 checks, so a failure there is not proof of a fault. Read it against that control | `verify/sculpt_fidelity/audit_cli.py` |
| Were left and right arms alike? | A mild left-right preference (`w_even`) brought Henrik's upper arms from 18 mm apart to about 4 mm, with the outline fit unchanged | cross-sections at mid upper arm |
| Do blinks close? | Yes, to about 0.1 mm, from 2 to 3 mm before. Rays from the eye's centre find no eyeball or cornea through the shut lid | `eyes.report`, `tests/test_joint_sculpt.py` |
| Pod cost | L40S, 119 minutes, about $2.15 | `pod down` |

## Known faults in the current builds

- **Henrik's photographs do not pass the turnaround check.** His sculpt uses the best photographs found by number, listed in `henrik2/picked.json`. The two 45° pairs do not mirror and his heights differ by 3.9% between views. Rebuild him when a set passes.
- **His session now uses a body model fitted to his build as the pose guide.** The owner had asked for no fitted body as a guide. The new side views matched his body less well than the older ones (outline 5 to 6 mm against 2 to 3), though that body was itself fitted to the older ones.
- **Photographs that disagree still leave some false creases on the bodies**, about 45 mm a view on Ciara and 118 mm on Henrik; the heads have none.
- **The strict audit still fails** 28 checks on Ciara's front view and 32 on Henrik's, against 16 for a true mesh. Folded fingers, ears and skin touching itself are the real part of that.
- **Hands are the weakest part**, about 3 to 4 mm out on a known body, with some sharp folds between the fingers.
- **Skin is pink in the photographs themselves**, more than real skin. The texture is true to them. The viewer has a "Natural tone" switch to compare.

## Left undone

### Sculpt

- [ ] Hand close-ups in the turnaround, or a hand model, to bring hands under 2 mm.
- [ ] Have the sculpt refuse a set without a passing turnaround report.
- [ ] Rescale the strict audit against the known body, so that a true mesh passes it. `glute_asym` counts something other than the buttocks on Henrik.
- [ ] Try GNM Prediction for the head's starting shape.
- [ ] A normal map that is flat all over still passes the outline check.

### Character

- [ ] A faint dark patch shows on the inner half of Henrik's upper lid when the eye is shut. Ruled out by casting rays: eyeball, cornea, tear line and inner corner all stay behind the lid. Look next at the colour and normal textures in the lid fold.
- [ ] Teeth read slightly green and grey in a wide smile. The crown of Ciara's head is a little uneven.
- [ ] Expressions add up freely, so a full blink on top of a full smile overshoots the lids.
- [ ] Hair, brows and lashes. The references are hairless on purpose.
- [ ] Face close-ups projected into the texture. The full-body photographs give about 0.85 mm a pixel, so pores are grown by the shader, not photographed.
- [ ] Skin colour from melanin and blood, and skin that pales under pressure.
- [ ] Spread the jaw through the expressions; use the model's twist joints, which are folded into their parents for now.
- [ ] Eyeballs are the body model's 29 mm, against about 24 mm in life. The lids fit them, but iris size against the photographs is unchecked.
- [ ] A separate wet surface on the lid edge. The tear line and inner corner are in.
- [ ] Soft flesh and grown pores run only in our viewer. The GLB alone moves by bones and expressions.
- [ ] A link people can open and touch.
