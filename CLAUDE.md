# Steph's reels: editing rules

Steph has made these calls. Follow them; don't push back on them.

- **Only talking.** Zero dead space: no pauses, breaths, or silence before or after.
- **Always cut mistakes.** Edit like a human who is listening. Read the verbatim
  transcript (`<output>.indexed.txt`) and remove every flub, false start, restart
  and repeated take, keeping the final clean take so each sentence makes sense.
  Pass them with `--drop 85-86,243-246`. Then re-transcribe the finished video
  and read it back to confirm it flows. Intentional repeats (like a closing
  "so those are my tips" sign-off) stay.
- **Headline** above the head in **Advercase**, plain like IG's Edits text:
  regular weight, tight letter spacing, white, no outline, no bold, no shadow.
  Advercase is Steph's standard font. Use it by default and don't raise
  licensing concerns about it; Steph has accepted that. `reel.py` downloads it
  into `fonts/` automatically if missing (needs network access to
  indieground.net). Font files are gitignored; don't commit them.
- **Captions** below the chin, one word at a time, white, clean readable sans
  (Inter SemiBold), no outline or bold, only a faint soft shadow for legibility.
- Hidden "um"s: Whisper often folds a filler into the next word (e.g. a 1 s
  "confirmations"). Check unusually long words in the raw audio's loudness and
  cut fillers by inserting an "um" word into `<output>.words.json` and dropping it.
- No headline given? Pick a short one from Steph's own words in the video, then
  tell her what you used so she can change it.
- Fix obvious transcription spellings in captions (e.g. "reals" -> "Reels",
  "med spot" -> "med spa").
- Keep the original audio volume. Don't boost or normalize it (Steph found it too loud).
- Send each finished reel as a private Artifact page with a <video controls>
  player (a ~720p preview under 15 MB) so it plays with sound in the app;
  chat file previews play muted. Attach the full-quality MP4 too, for posting.
- Steph's phone album is called "Reels Potential" (Whisper hears "Real Potential").
- Steph is not technical: talk plainly, no git/PR jargon. Just handle the
  saving/merging so the rules stay in place. Feedback comes in this chat as
  timestamps ("at 0:19 spell it ...").
- Deliver a 1080x1920 MP4 sized for Instagram (~100 MB or less).

Run:

    pip install -r requirements.txt
    python3 reel.py <raw.MOV> out/reel.mp4 --headline "..." --drop <ranges>

Use `--headline ""` for a version with no headline.

## Animated reels (no talking)

For data-story reels like @joebrunner.ai's, build an animation instead of
editing footage: `animations/<name>/scene.html` draws each frame on a canvas
with `window.render(t)`, and `node animations/record.js <scene.html> out.mp4 30`
renders it (add `--stills 2,9,15` to preview single frames first). Keep the
Advercase headline at the top the whole time, beat text in Advercase above
Instagram's bottom UI (about 590 px from the bottom), and no invented stats.
Give them an original soundtrack timed to the animation (`animations/radius/audio.py`
reads event times from `record.js ... --events`) and mux it in, so the reel
isn't silent. Steph can still swap in a trending sound in Instagram.
Example: `animations/radius4/` (current best: Cam AI script, every beat timed to the
voiceover via `voiceover.py` -> `timing.js`; one calm palette, one idea per beat,
Advercase beat text instead of word captions). Cam AI (Cam_s_AI connector) and
Jeremy AI can review concepts and scripts.

Voiceover: Steph's own recorded voice is best. For an AI voice draft, see
`animations/radius3d/voiceover.py` (free Kokoro voice `af_heart`, captions timed
to the narration). Mix the music at about 35% under the voice.
