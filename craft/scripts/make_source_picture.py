"""Candidates for a character's source picture: the same person, dressed in base underwear, in the scan pose and even light.

The source picture is `<Picture 1>` of the whole ten-view set, so its pose and light are inherited by every view. This takes
a dressed picture of the character for face and build, evens its light, and has MiniMax H3 redraw the person in the pose of
the plain mannequin. Nothing is replaced: candidates go to `cohort_<slug>/source_candidates/` for the owner to choose from.

    .venv/bin/python scripts/make_source_picture.py --slug ciara --likeness <dressed picture> --person "<plain description>"
    ... --prepare-only     write the references and the prompt, rent nothing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "scripts"]  # scripts/profile.py shadows the standard one
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from scripts import run_cohort_mannequin_turnarounds as run
from scripts.cohort_h3_manifest import COHORT_BY_SLUG
from thrum_pipeline.playground.providers import GenerationJobInput, MiniMaxH3RunPodProvider
from thrum_pipeline.playground.reference_audit import audit_view_image
from thrum_pipeline.playground.runpod_client import pod_lifecycle_action


def build_prompt(person: str, frame: str) -> str:
    wear = run.UNDERWEAR["male" if frame.strip().lower() == "male" else "female"]
    return " ".join(
        [
            f"The adult person in <Picture 1> is <Subject 1> ({person}).",
            "<Picture 2> is a close-up of the face of <Subject 1>.",
            "The standing pose and camera angle of the grey mannequin in <Picture 3> is <Subject 2>.",
            "The target image is a single unretouched full-length colour studio casting photo of <Subject 1> from a direct 0-degree "
            f"front angle, facing straight toward the camera, wearing only {wear}, with bare feet.",
            "<Subject 1> is partially preserved: their exact facial identity from <Picture 2>, their hair, natural skin tone, freckles "
            "and body proportions remain unchanged from <Picture 1>, while their clothing and standing pose change.",
            "<Picture 3> (pose and angle guidance): attribute_transfer - transfer only the leg stance, lowered outward-forward arm "
            "position, open hands and camera angle of <Subject 2>; the build, skin and hair of <Subject 1> remain.",
            "Their hair falls behind the shoulders, so that the neck, both ears and both shoulders are clear.",
            run.POSE_DESC,
            "Both eyes are open looking straight toward the camera, with a calm neutral expression.",
            run.STUDIO_OPTICS_DESC,
        ]
    )


def prepare(likeness: Path, out: Path) -> list[Path]:
    """The person on white in even light, a close-up of the face, and the plain mannequin."""
    from thrum_pipeline.playground.turnaround_check import segment_person_silhouette

    whole = run._pad_image_to_target_fill(likeness, out / "ref_person.png")
    whole.write_bytes(run._even_side_light(whole.read_bytes()))
    im = Image.open(whole).convert("RGB")
    mask, _ = segment_person_silhouette(np.asarray(im))
    ys, xs = np.nonzero(mask)
    tall, top = float(np.ptp(ys)), int(ys.min())
    head = xs[ys < top + 0.1 * tall]
    half, mid = 0.095 * tall, float(np.median(head))
    face = im.crop((int(mid - half), int(top - 0.02 * tall), int(mid + half), int(top + 0.17 * tall)))
    face.resize((1024, round(1024 * face.height / face.width)), Image.Resampling.LANCZOS).save(out / "ref_face.png")
    return [whole, out / "ref_face.png", run.MANNEQUIN_DIR / "mannequin_front.png"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--likeness", required=True, type=Path)
    ap.add_argument("--person", required=True, help="Plain description: age, height, build, complexion, hair, eyes")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--samplers", default="lcm,euler")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    spec = COHORT_BY_SLUG[args.slug]
    if spec.split != "dev":
        raise SystemExit("Sealed holdouts are never looked at")
    out = ROOT / "workspace" / "playground" / f"cohort_{spec.slug}" / "source_candidates"
    out.mkdir(parents=True, exist_ok=True)
    refs, prompt = prepare(args.likeness, out), build_prompt(args.person, spec.frame)
    (out / "prompt.txt").write_text(prompt + "\n")
    if args.prepare_only:
        print(prompt)
        return

    pod, made = "", True
    report = []
    try:
        pod, endpoint, existing = run._ensure_eligible_pod("NVIDIA A40", 60)
        made = not existing
        provider = MiniMaxH3RunPodProvider()
        for i in range(args.seeds):
            for sampler in args.samplers.split(","):
                seed = int(spec.base_seed + 5000 + 101 * i)
                t0 = time.monotonic()
                got = provider.generate(
                    GenerationJobInput(
                        prompt=prompt, negative_prompt="", framing="full_body", quality_tier="confirm", seed=seed, view_id="front",
                        stage="explore", coverage_mode="minimal_neutral_cover", reference_paths=refs,
                        reference_roles=["anchor_front", "face", "pose_guide"], dna_summary={},
                    ),
                    {"endpoint_url": endpoint, "sampler": sampler},
                )
                f = out / f"{sampler}_{seed}.png"
                f.write_bytes(got.png_bytes)
                pose_ok, _err, pose = run._check_front_matches_mannequin_arms(f)
                audit = audit_view_image(f, "front")
                report.append({"file": f.name, "seed": seed, "sampler": sampler, "pose_ok": pose_ok, "pose": pose, "blocking": audit["blocking_reasons"], "metrics": audit["metrics"]})
                (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(f"  {f.name} {got.width}x{got.height} pose_ok={pose_ok} {pose} blocking={audit['blocking_reasons']} ({time.monotonic() - t0:.0f}s)", flush=True)
    finally:
        if pod:
            pod_lifecycle_action(pod, "terminate" if made else "stop")
            print(f"[RunPod Safety] {'terminated' if made else 'stopped'} {pod}", flush=True)


if __name__ == "__main__":
    main()
