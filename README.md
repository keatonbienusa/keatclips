# Clipping pipeline

Takes a long video, outputs ready-to-post vertical clips with captions, plus a title, caption and hashtags for each.

```
URL/file -> download (yt-dlp) -> transcribe (Whisper, local, free)
         -> Claude picks the best 20-60s moments -> ffmpeg renders 9:16 + burned-in captions
         -> output/<video>/clip_01.mp4 + clip_01.json (title, description, hashtags, score)
```

## Setup (once, on your computer)
Needs Python 3.10+ and ffmpeg (`brew install ffmpeg` on Mac, `winget install ffmpeg` on Windows).

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ant auth login            # or: export ANTHROPIC_API_KEY=...

## Use
    python clipper.py "https://www.youtube.com/watch?v=..."
    python clipper.py --queue urls.txt     # batch; skips anything already in done.txt

## Tuning (top of clipper.py)
- `MIN_LEN` / `MAX_LEN` / `MAX_CLIPS` - clip length and count
- `WHISPER_MODEL` - `small` is fast; `large-v3` is more accurate on a GPU
- Caption style - the `Style:` line in `write_captions` (font, size, position)

## Cost
Transcription is free (runs locally). The Claude call is roughly $0.05-0.30 per hour of source video.

## Campaigns
A campaign file in `campaigns/` holds a campaign's video link and rules: clip length, the tags every caption must include, title style, and what's banned. Claude follows those rules when it picks clips and writes titles and captions.

    python clipper.py --campaign campaigns/carvana-radiovana.json

Output goes to `output/<campaign>/<video>/`. Each clip gets:
- `clip_XX.mp4`, the video
- `clip_XX.txt`, the caption ready to paste, with the required tags already included
- `clip_XX.json`, everything about the clip (timestamps, title, score, clip type)

Read the campaign's `*-CHECKLIST.md` before posting. Some rules can't be automated, such as keeping posts up for 30 days and never hiding likes.

To add a campaign, copy `carvana-radiovana.json` and edit it, or paste the brief to Claude and ask it to make one.
