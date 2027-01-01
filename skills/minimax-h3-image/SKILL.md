---
name: minimax-h3-image
description: "Photorealistic still-image generation, multi-reference editing, and multi-view character turnarounds with MiniMax H3 Image in ComfyUI and Character Playground. Use when writing H3 Image prompts, diagnosing plastic or crunchy skin, configuring high-resolution downscale workflows, or running multi-view character captures. Not for MiniMax H3 video-with-audio or post-sculpt mesh checks (thrum-visual-inspection)."
---

# MiniMax H3 Image

This skill guides photorealistic still-image generation, multi-reference editing, and multi-view character turnarounds with **MiniMax H3 Image** (33.1B still-image DiT, Qwen3-VL-32B text encoder, and FP16 image VAE). Its purpose is to produce natural, identity-consistent photographs rather than the plastic CGI shading, harsh 1:1 grain, and pose-guide bleed caused by default templates.

## Limits and handling

MiniMax H3 Image is a separate checkpoint and image VAE from MiniMax H3 video; use the pinned files in `world-builder/craft/proof/83-body/h3-models.json` and keep video weights, video VAEs, and video prompt syntax out of still graphs.

The MiniMax H3 Community License excludes the US, EU, UK, and South Korea. Keep H3 Image outputs restricted to private R&D or cleared territory per `world-builder/craft/docs/provider-terms.md` and `world-builder/contracts/interchange.json` unless a written grant covers release. Never commit private portraits, generated originals, or `.env`, never copy API keys to a RunPod pod, set a bounded server-side `stopAt` lease on every rented pod, and set `THRUM_OFFLINE=1` for all offline replays and automated tests.

## What finished looks like

A capture is finished only after you visually inspect both **1:1 native detail** and the **downscaled delivery image** beside the identity reference at matched pupil spacing:

- Eyes, lids, mouth corners, and natural left-right facial asymmetry match the identity source without looking glazed, airbrushed, or prematurely aged.
- Skin shows uneven natural warmth, subtle specular sheen along the nose bridge, matte cheeks, and soft contact shadows under the feet rather than flat CGI albedo or dark freckle noise.
- The backdrop is clean at delivery scale without repeating 16×16 speckle or regular ridge patterns on the neck and forearms.
- On turnarounds, silhouette alignment (IoU) and camera angle pass alongside visual likeness and skin inspection. Never sign off a turnaround from silhouette IoU alone.

## Core rules for photorealism

**Draw at 48–61 MP.** That is where H3 Image is at its best: a full figure at `5632×8448` (48 MP) or `6400×9600` (61 MP), a square at `7808×7808`, a wide sheet at `11008×5504`. Two community threads and our own rolls agree on it, and that a picture of about 100 MP carries regular patterns in every texture. The stock ComfyUI template's note that nothing is gained above 20 MP is wrong. 16 MP is the floor for a picture anyone will judge: below it, distant eyes, lips and hands lose their structure. Keep the raw lossless PNG for everything a program reads (normals, depth, skin). Shrink a copy by half with Lanczos only for delivery, where it hides the faint grain of the raw pixels. Never enlarge: every enlarger we tried, including H3 itself, smooths pores and freckles away.

**Use a small draft to settle the words, never to choose the person.** The same words and seed give the same picture only at the same size and on the same type of GPU. At another size they give another person (face likeness .48–.67 in our rolls; .65 and more counts as the same person), and an A40 and an L40S differ visibly too. So draft at about 6 MP until the description works, roll several seeds at the final size, pick there, and keep the PNG itself, because words and seed will not bring it back on another machine.

**Get skin from words and seed alone.** A picture drawn without references has the most photographic skin. Redrawing it from itself as a reference keeps the person but turns the skin pink and retouched, and each further redraw adds to that. Use references where the pose or the view has to change, and go straight from the chosen picture to the result in one step. When several views must agree, ask for them all in one picture: figures and heads side by side share light, freckles and proportions far better than views drawn one by one.

**Use `SamplerLCM` at `CFG = 1.0`, not Euler.** ComfyUI's stock `euler` + `simple` template makes skin two to three times too rough on whole figures. Euler is only worth trying for a close-up drawn from words alone. Start with `BasicGuider` (`CFG = 1.0`), `denoise = 1.0`, `SamplerLCM` (`s_noise = 1.10`, `s_noise_end = 0.90`, `noise_clip_std = 0.0`), and `BasicScheduler` (`simple`, `6` steps). The scheduler `normal` gives practically the same picture at 61 MP, so there is no reason to switch.

**Keep negative prompts out of the positive prompt.** Because `BasicGuider` has no negative-conditioning branch, appending `"Strictly avoid: waxy CGI render, airbrushed skin, beauty filter"` puts those exact words in front of Qwen3-VL and can activate them. State every requirement positively.

**Prompt physical optics and off-camera wrap-around light rather than quality buzzwords or visible gear.** Omit `"photorealistic"`, `"hyperrealistic"`, `"8k"`, and `"3D modelling studio"`, which push H3 toward glossy CGI (`world-builder/craft/proof/83-body/H3-IMAGE.md`). Omit `"broad flat shadowless cross-polarized"`, which strips lighting cues into flat albedo renders. Omit explicit `"skin pores"` and lists of `"fine lines"` on young adults, because H3 exaggerates them into aged under-eye grooves, dark cheek spots, or regular neck ridges (`world-builder/craft/proof/83-body/REALISM.md`). Never name visible studio hardware (`"softboxes"`, `"reflectors"`, `"glass floor plate"`), or Qwen3-VL will draw them into the corners and under the feet. Describe camera height, lens and aperture (`85 mm at f/8` for full length, `105 mm at f/5.6` for portraits), and **even, flat, symmetrical wrap-around diffuse neutral studio light from off-camera** (equal soft illumination from left, right, front, overhead, and gently upward from below so left/right exposure matches within ≤ 0.25 stops and under-chin/torso shadows stay shallow) against an empty uninterrupted uniformly bright pure white seamless background. The words that reliably give this are "inside a round white tent that glows evenly from all sides, like under a white overcast sky: the left and the right half of the face and body are equally bright". "Window light" or "a white wall filling the opposite side" leaves one side about a stop darker, and a lamp in a reference is copied into everything drawn from it. At 61 MP the white floor may darken a little towards the feet; that is harmless and a program can level it. Write one cohesive brief without duplicating identity traits across multiple blocks.

**Put photographic identity first and preserve reference pixels.** `MiniMaxH3ImageConditioning` internally resizes every reference to 1024 px short edge for vision and 2048 px short edge for the VAE, so do not pre-shrink uploaded references below 2048 px short edge. For full-body shots, pass a tight face crop alongside the full figure so the encoder sees ~200–300 px between pupils instead of ~55–110 px. Define every `<Picture N>` and `<Subject N>` with explicit retention scope before describing the target image, placing photographic identity anchors first and any pose guide last. Skip LLM prompt expansion in edit mode, as it tends to re-caption the source and drop requested changes.

**Offset the seed on every derived edit.** Reusing the anchor's exact seed at the same resolution introduces repeating speckle (`background RMS 3.80` dropping to `1.15` when incrementing `12345` to `12346` in `world-builder/craft/proof/83-body/DIRECT.md`) and can collapse oblique alignment. Use a deterministic offset per derived view (such as `base_seed + view_index`) and record every seed in the receipt.

## Worked prompt shape

Follow this shape when writing or fixing an H3 Image edit brief (see `world-builder/craft/proof/83-body/h3-photo.txt` for a full production example):

> **Avoid:** "The standing grey 3D mannequin in `<Picture 1>` defines the exact orthographic front angle. The target image is a single unretouched, photorealistic, full-length orthographic studio photograph of a 29-year-old woman with natural skin pores. Broad flat shadowless cross-polarized neutral diffuse studio lighting, no rim light or cast shadows, pure `#FFFFFF` background. Strictly avoid: airbrushed skin, beauty filter, waxy CGI render."

> **Prefer:** "The adult woman in `<Picture 1>` is `<Subject 1>` (partially preserved: keep exact full-body proportions, warm brown complexion, and natural skin variation while adapting pose and camera angle). `<Picture 2>` is a close-up of `<Subject 1>`'s face (preserve eye shape, amber-brown irises, subtle left-right asymmetry, and light nose freckles; exclude its lighting, head tilt, and background). `<Picture 3>` is `<Subject 2>` (pose and camera guide only: match standing front angle, open-palm limb positions, and frame margins; exclude its grey surface, shading, and generic dummy build). The target image is a single unretouched full-length colour photograph of `<Subject 1>` standing square to the camera, bald scalp with both ears bare, both eyes open with visible irises, pupils, whites, and natural lid folds, feet parallel hip-width apart and fingers slightly separated. Camera level at waist height several metres away, 85 mm lens at f/8, sharp focus from crown to soles. They stand inside a round white tent that glows evenly from all sides, like under a white overcast sky: the left and the right half of the face and body are equally bright. Subtle natural sheen along the nose bridge, matte cheeks with uneven warmth showing through bare unretouched skin, no makeup or smoothing. Short soft contact shadows under her feet on plain off-white seamless paper curving up behind her."

## When to open the references

- Read [references/comfyui-recipes.md](references/comfyui-recipes.md) when building or debugging a ComfyUI graph, choosing a size or a GPU by its measured times, testing alternative samplers (`bong_tangent`, `H3RealismSampler`, WAS `H3 Image Sampler`), comparing quants or VAEs, or testing optional LoRAs.
- Read [references/turnaround-and-pose.md](references/turnaround-and-pose.md) when running 10-view character turnarounds, using structured JSON retention prompts for 4–7 references, swapping shaded mannequins for joint-line pose guides, or checking coverage and multi-view skin limitations.
