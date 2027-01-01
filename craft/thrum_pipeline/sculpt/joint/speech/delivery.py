"""Direct a single audio-guided conversation in calibrated tandem views."""
from __future__ import annotations

import re


def conversation(moment: str, *, line: str | None = None, style: str = "aside") -> str:
    """The guide carries the words. Describe the listener and physical situation first.

    A verbatim line is optional for comparisons with guides which drift. Never
    infer identity, colour, sex, wardrobe or lighting from a different subject.
    """
    if not moment.strip():
        raise ValueError("Describe what has just happened between the two people")
    if style == "aside":
        delivery = (
            "An unguarded moment midway through a private conversation. "
            "The adult in <Picture 1> is speaking under their breath to a close friend "
            "sitting an arm's length away. " + moment.strip() +
            " The whole reply is for this one person. Words run together in a soft, easy murmur. "
            "The jaw stays loose, the lips part just a little and meet lightly between sounds. "
            "A small change in the eyes carries the feeling. After replying they listen again."
        )
    elif style == "listening":
        delivery = (
            "Candid observational footage of the adult in <Picture 1>, halfway through a conversation. "
            "A friend is right beside the camera. " + moment.strip() +
            " Someone is asleep nearby. They give a quiet, matter-of-fact reply, barely above a whisper, "
            "keeping the same relaxed face they had while listening. Their gaze stays with the friend "
            "as the thought trails off into a pause."
        )
    else:
        raise ValueError(f"Unknown direction: {style}")
    words = f' The words are “{line.strip()}”' if line and line.strip() else ""
    return (
        "[Shot 1] " + delivery + words +
        " Follow the supplied voice track, including its timing and pauses. "
        "One continuous real-time recording in the two fixed panels of the starting image. "
        "One person, one movement seen simultaneously straight on at left and at 45 degrees at right. "
        "Both cameras see every sound, blink, breath and shift of weight at the same instant. "
        "Hold the original framing, angles, panel boundary, likeness, hair, clothing and light. "
        "Only the supplied voice. No captions, music or cuts."
    )

CAMERA_VOICE = ("One quiet, spontaneous English voice recorded up close. "
                "Only the sound of that voice and room tone, no music.")


def framing(angle, profile):
    if profile:
        return ("Three locked cameras film the same face at the very same time, with equal panels "
                f"from left to right showing the front, {abs(angle):g} degree view and true profile. ")
    if abs(angle) == 90:
        return ("Two locked cameras film one face simultaneously. The left panel stays straight on. "
                "The right panel stays in true side profile. Both show exactly the same speech. ")
    return ("Two locked cameras film the same face at the very same time, front on the left, "
            f"{abs(angle):g} degree view on the right. ")


def two_cameras(moment: str, line: str, *, camera: bool = False, angle: float = 45, profile: bool = False) -> str:
    """Direct a reading in both panels, with a guide already recorded in that register."""
    if not moment.strip() or not line.strip():
        raise ValueError("Both the situation and the exact dialogue are required")
    shot = ("[Shot 1] Synchronized footage of one adult speaker from <Picture 1>. " + framing(angle, profile)
            if profile or abs(angle) == 90 else (
                "[Shot 1] Synchronized two-camera footage of one speaker from <Picture 1>. "
                f"The left panel is the front view, the right panel the simultaneous {abs(angle):g} degree view. "))
    quantifier = "All three" if profile else "Both"
    return (
        shot + f"{quantifier} views speak the entire line in unison, from the first sound to the last. "
        + ("The speaker says once, softly, “" if camera else "In sync with the supplied audio the speaker says once, softly, “")
        + line.strip() +
        "” The same small mouth movements and blinks at exactly the same instants. "
        "An ordinary private moment caught on camera. " + moment.strip() +
        " Their friend is close enough to hear a murmur. The speaker answers softly, almost to themself. "
        "Their expression barely changes. The lips stay close together, barely parting over relaxed teeth. "
        "Words flow into each other with very little jaw movement. "
        f"The lips come gently together at the end. Hold {quantifier.lower()} original angles, framing and split throughout. "
        "Keep the person, clothing and light unchanged. Real time. " +
        (CAMERA_VOICE if camera else "Only the supplied voice.") + " No text or cuts."
    )


def direct(moment: str, line: str, *, style: str = "close", angle: float = 45, audio: str = "guide", profile: bool = False) -> str:
    """Describe the situation before choosing any movement of eyes or mouth.

    Preserve the words of the recording. Its punctuation came from the
    screenplay and can turn a throwaway remark into an exclamation.
    """
    if not moment.strip() or not line.strip() or not (25 <= abs(angle) <= 60 or abs(angle) == 90 and not profile):
        raise ValueError("Supply the moment, recorded line and second camera angle")
    if audio not in ("guide", "camera"):
        raise ValueError(f"Unknown dialogue source: {audio}")
    camera = audio == "camera"
    original = line.strip()
    line = original.replace("!", ".")
    if style == "routine":
        # Set the eyeline and give the speaker an ongoing intention. Naming
        # facial actions (smile, pause, sigh) can turn them into set pieces.
        if not camera:
            raise ValueError("A routine aside needs the camera voice")
        spoken = re.sub(r"[.!]+(?=\s+\w)", ",", original).replace("!", ".")
        return (
            "[Shot 1] Unposed footage. One adult alone as in <Picture 1>. "
            + moment.strip() +
            " Their attention stays on it. In the middle of doing this they say, almost to themselves, "
            f"“{spoken}” "
            "Dry and familiar. Ordinary close conversation, a little quick and low. "
            "The syllables run together. Their face stays at rest between the small movements of speech. "
            "The task continues after the words trail away. "
            + framing(angle, profile) +
            "One continuous shot. Exactly one English voice speaking the quoted words once. "
            "Only quiet room tone underneath. The same action, eye movements and speech "
            "at the very same instants in every panel. Retain the framing, clothes, light and divider positions. "
            "No captions."
        )
    if style in ("note", "connected"):
        # Try the same words and clock budget with and without a sentence
        # break. The slate and transcript always retain the original script.
        if not camera:
            raise ValueError("A voice note needs the camera clock")
        if style == "connected":
            line = re.sub(r"[.!]+(?=\s+\w)", ",", original).replace("!", ".")
        return (
            "[Shot 1] A quick private voice note. One adult alone, exactly as in <Picture 1>. "
            + moment.strip() +
            f" Already mid-thought, they say once, “{line}” "
            "One easy breath close to the microphone. The words run together in a low, "
            "ordinary speaking voice. The jaw stays loose and the lips barely part on the unstressed sounds. "
            "They carry on with what they were doing. "
            + framing(angle, profile) +
            "Each view catches the same small movements, lip contacts and blinks at the same instant. "
            "Keep the original framing, split, background, clothing and light throughout. "
            "One continuous shot. Only this voice and quiet room tone. No captions."
        )
    if style == "close":
        return two_cameras(moment, line, camera=camera, angle=angle, profile=profile)
    if style == "incidental":
        # Give the actor a task and a reason for speaking. A request to speak
        # softly is easily read as a stage whisper with exaggerated lip shapes.
        if not camera:
            raise ValueError("An incidental reply needs its own timing and camera sound")
        return (
            "[Shot 1] Unposed documentary footage, mid-conversation. "
            + moment.strip() +
            " Still busy, the speaker answers a familiar person at their elbow in their ordinary speaking voice, "
            f"“{line}” It comes out quickly, almost as one sound. A little weight on one word, "
            "the rest joined and unstressed. Their attention stays on the task. "
            "One adult, the same as <Picture 1>. " + framing(angle, profile) +
            "Each view records the very same movement, down to every blink and lip contact. "
            "The original layout, clothes, light and framing stay fixed for the whole uncut shot. "
            "Only the speaker in view. One close microphone, one conversational English voice and room tone. "
            "No other voices, music or captions."
        )
    if style == "passing":
        if not camera:
            raise ValueError("A passing reply uses the sound recorded with the face")
        return (
            "[Shot 1] A candid moment in mid-conversation, captured before the two people realise the cameras are rolling. "
            + moment.strip() + " Without looking up they slip in a quick, low reply for their friend sitting very close, "
            f"“{line}” The words run together in one breath and trail off as they go back to what they were doing. "
            "Use the same adult as <Picture 1>. " + framing(angle, profile)
            + ("All three" if profile else "Both") + " views share the same tiny movements, sounds, glances and blinks at exactly the same instants. "
            "The friend stays out of view. Original split, framing, light and clothes. One close, quiet English voice. Room tone only. No captions."
        )
    if style == "overheard":
        scene = (
            "Candid footage from the few seconds before an interview starts. "
            "They are still thinking about something else when a friend nearby catches their eye. "
            + moment.strip() + " It's a passing comment, tossed off in one easy breath. "
            "The words tumble together, the last few almost lost. "
            "The gaze drifts back to what they were doing."
        )
    elif style == "beside":
        scene = (
            "Unrehearsed dialogue in the middle of an ordinary evening at home. "
            "They are shoulder to shoulder with a friend, occupied with the same small task. "
            + moment.strip() +
            " They speak to the friend at that distance, in their usual low voice, almost in passing. "
            "One word has a little weight. The rest run together. Their jaw stays relaxed and "
            "their lips part just enough to let the words out. They wait for the other person."
        )
    elif style == "occupied":
        # Give the gaze a target and the speaker an ongoing task before
        # presenting the line. The line can then interrupt the task.
        scene = (
            "Their attention is already moving away from the camera. " + moment.strip() +
            " They are still looking down at it when they murmur a quick aside "
            "to the person next to them. It comes out in one unplanned breath, "
            "the words running together. They keep working through the answer."
        )
    elif style == "murmur":
        # Keep the second voice out of the scene. The script is the only
        # spoken sound. A mundane task gives a reason to look elsewhere.
        scene = (
            "One unguarded moment. " + moment.strip() +
            " Without breaking off, they make a passing remark under their breath. "
            "At this distance a whisper would carry. Their voice stays low and ordinary, "
            "one word a shade louder than the rest, the other sounds running together. "
            "Nothing comes into frame. They simply carry on."
        )
    elif style == "discreet":
        scene = (
            "Two close friends at the back of a quiet library. " + moment.strip() +
            " The speaker wants only the friend beside them to hear. "
            "The reply slips out almost inaudibly between nearly closed lips, teeth close together. "
            "From across the room you could hardly tell they were talking. "
            "Their eyes stay on the friend for a beat, waiting for the answer."
        )
    else:
        raise ValueError(f"Unknown speaking situation: {style}")
    before, after = (scene + " ", "") if style in ("occupied", "murmur") else ("", " " + scene)
    quantifier = "All three" if profile else "Both"
    return (
        "[Shot 1] A single candid recording of the one adult speaker in <Picture 1>. "
        + framing(angle, profile) + f"{before}{quantifier} panels speak the entire line "
        + ("in unison, " if camera else "in sync with the supplied recording, ")
        + f"“{line}”" + after +
        f" {quantifier} views show the exact same speech, glances and blinks at the very same instants. "
        "Only this speaker is visible. Keep the original framing, split, background, clothing and light. "
        "One continuous shot in real time. " + (CAMERA_VOICE if camera else "Original voice only.") + " No captions."
    )


def motion(track, *, lead: float, tail: float = 0., words=None) -> dict:
    """Compare takes of one line in the front panel. No target acting style is assumed.

    All spatial measurements are fractions of the outer eye span. Use the
    same time window for each guide. For differently paced performances
    pass that reading's aligned words [first, last, start, end] in audio
    seconds. This excludes silences without counting a jump across a
    pause as lip movement. Confirm cross-view timing independently.
    """
    import numpy as np
    from .landmarks import measures

    times = np.asarray(track["seconds"])
    if times.size < 2:
        raise ValueError("Too few frames")
    end = times[-1] + 1. / float(track["fps"]) - tail
    # Compare on the microsecond media clock to keep an exact boundary
    # out of the half-open interval even for a fractional frame rate.
    ticks = np.rint(times * 1e6)
    inside = (ticks >= round(lead * 1e6)) & (ticks < round(end * 1e6))
    if words is not None:
        speaking = np.zeros_like(inside)
        previous = -1.
        for _, _, a, b in words:
            if not (0 <= a < b and a >= previous and np.isfinite(b)):
                raise ValueError("Invalid aligned word time")
            speaking |= (ticks >= round((lead+a)*1e6)) & (ticks < round((lead+b)*1e6))
            previous = a
        inside &= speaking
    if lead < 0 or tail < 0 or not inside.any():
        raise ValueError("Empty speaking interval")
    values = measures(track)
    opening = values["opening"][:, 0]
    seen = inside & np.isfinite(opening)
    if seen.sum() < .95 * inside.sum():
        raise ValueError("Insufficient front-view samples")
    width, jaw = values["width"][:, 0], values["chin"][:, 0]
    brows = .5 * (values["browLeft"][:, 0] + values["browRight"][:, 0])

    def span(x):
        lo, hi = np.nanpercentile(x[seen], (5., 95.))
        return float(hi - lo)

    consecutive = seen[1:] & seen[:-1]
    if not consecutive.any():
        raise ValueError("Cannot measure continuous motion")
    return dict(frames=int(seen.sum()), opening50=float(np.median(opening[seen])),
                opening95=float(np.percentile(opening[seen], 95)), widthRange=span(width),
                chinTravel=span(jaw), browTravel=span(brows),
                path=float(np.abs(np.diff(opening)[consecutive]).sum()))

