"""Automated clipping pipeline: long video -> vertical short clips with captions.

    python clipper.py <url-or-file> [<url-or-file> ...]
    python clipper.py --queue urls.txt                      # process every line, skip ones already done
    python clipper.py --campaign campaigns/carvana-radiovana.json   # use the campaign's video + rules

Steps: download (yt-dlp / Google Drive) -> transcribe (faster-whisper) -> pick moments (Claude)
       -> render 9:16 with burned-in captions (ffmpeg) -> write post caption + metadata.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
SOURCES, WORK, OUT = ROOT / "sources", ROOT / "work", ROOT / "output"
DONE_LOG = ROOT / "done.txt"
WHISPER_MODEL = "small"     # "medium"/"large-v3" = better accuracy, slower

# Defaults when no campaign is given. A campaign JSON file can override any of these.
DEFAULTS = {
    "name": "general",
    "min_len": 20,              # clip length in seconds
    "max_len": 60,
    "max_clips": 6,
    "caption_suffix": "",       # appended to every post caption (required tags/hashtags)
    "title_overlay": False,     # on-screen title at the top of the clip
    "brief": "",                # campaign rules, given to Claude when choosing clips and writing text
}


# ---------- 1. download ----------
def fetch(src: str) -> Path:
    if Path(src).exists():
        return Path(src)
    SOURCES.mkdir(exist_ok=True)
    m = re.search(r"drive\.google\.com/file/d/([\w-]+)", src)
    if m:  # Google Drive share link
        import gdown
        dest = SOURCES / f"{m.group(1)}.mp4"
        if not dest.exists():
            gdown.download(id=m.group(1), output=str(dest), quiet=False)
        return dest
    out = subprocess.run(
        ["yt-dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]", "--merge-output-format", "mp4",
         "-o", str(SOURCES / "%(id)s.%(ext)s"), "--print", "after_move:filepath", "--no-simulate", src],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()
    return Path(out[-1])


# ---------- 2. transcribe ----------
def transcribe(video: Path) -> list[dict]:
    cache = WORK / f"{video.stem}.words.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import numpy as np
    from faster_whisper import WhisperModel
    # Decode with ffmpeg (16 kHz mono float) - more reliable than whisper's built-in decoder.
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], check=True, capture_output=True).stdout
    audio = np.frombuffer(pcm, np.float32)
    model = WhisperModel(WHISPER_MODEL, device="auto", compute_type="int8")
    segments, _ = model.transcribe(audio, word_timestamps=True, vad_filter=True)
    words = [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)}
             for seg in segments for w in (seg.words or [])]
    WORK.mkdir(exist_ok=True)
    cache.write_text(json.dumps(words))
    return words


def transcript_lines(words: list[dict], chunk=12) -> str:
    """Compact transcript with timestamps every ~12 words for the model to read."""
    return "\n".join(
        f"[{words[i]['s']:.1f}] " + " ".join(x["w"] for x in words[i:i + chunk])
        for i in range(0, len(words), chunk)
    )


# ---------- 3. pick moments with Claude ----------
class Clip(BaseModel):
    start: float = Field(description="start time in seconds")
    end: float = Field(description="end time in seconds")
    clip_type: str = Field(description="kind of moment, e.g. branded / Q&A / unhinged / story")
    hook: str = Field(description="why this works as a standalone short")
    title: str = Field(description="punchy title, under 70 chars; emojis allowed")
    on_screen_title: str = Field(description="short on-screen title, under 45 chars, NO emojis")
    description: str = Field(description="1-2 sentence post caption, sounds like a real fan wrote it")
    hashtags: list[str]
    score: int = Field(description="1-10 predicted virality")


class ClipPlan(BaseModel):
    clips: list[Clip]


def build_prompt(cfg: dict, words: list[dict]) -> str:
    brief = f"\nCAMPAIGN RULES - these override everything else. Follow every one:\n{cfg['brief']}\n" \
        if cfg["brief"] else ""
    return f"""You are an expert short-form video editor. From this timestamped transcript,
choose up to {cfg['max_clips']} moments that work as standalone TikTok/Reels/Shorts clips.

Rules:
- Each clip is {cfg['min_len']}-{cfg['max_len']} seconds long.
- It must open on a strong hook (a claim, question, conflict or funny line) in the first 2 seconds,
  and end on a complete thought or punchline - never mid-sentence.
- It must make sense with no context from the rest of the video.
- Prefer emotion, surprising facts, stories with a payoff, and quotable lines.
- Titles and captions must be truthful to what is said in the clip: no invented facts, numbers,
  quotes or claims, and no misleading clickbait.
- No overlapping clips. Rank honestly; fewer great clips beat many weak ones.
{brief}
Transcript:
{transcript_lines(words)}"""


def pick_clips(words: list[dict], cfg: dict) -> list[Clip]:
    client = anthropic.Anthropic()
    resp = client.beta.messages.parse(
        model="claude-opus-5-5",
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": build_prompt(cfg, words)}],
        output_format=ClipPlan,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"Claude returned no clip plan (stop_reason={resp.stop_reason})")
    lo, hi = cfg["min_len"], cfg["max_len"]
    clips = [c for c in resp.parsed_output.clips if lo - 3 <= c.end - c.start <= hi + 5]
    return sorted(clips, key=lambda c: -c.score)


# ---------- 4. render ----------
def ass_time(t: float) -> str:
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass_clean(text: str) -> str:
    # ASS uses {} for override tags; libass can't draw most emojis, so drop them.
    return re.sub(r"[{}\\]|[^\x00-⿿]", "", text).strip()


def write_captions(words: list[dict], clip: Clip, path: Path, title_overlay: bool, per_line=3):
    """Big bold centered captions, a few words at a time (the standard shorts style)."""
    head = """[Script Info]
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginV
Style: Cap,Arial,88,&H00FFFFFF,&H00000000,&H80000000,1,1,6,2,2,520
Style: Title,Arial,72,&H00FFFFFF,&H00000000,&H80000000,1,1,6,2,8,260

[Events]
Format: Layer, Start, End, Style, Text
"""
    lines = []
    if title_overlay and clip.on_screen_title:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(clip.end - clip.start)},Title,"
                     f"{ass_clean(clip.on_screen_title)}")
    ws = [w for w in words if w["s"] >= clip.start and w["e"] <= clip.end]
    for i in range(0, len(ws), per_line):
        g = ws[i:i + per_line]
        text = ass_clean(" ".join(x["w"] for x in g).upper())
        lines.append(f"Dialogue: 0,{ass_time(g[0]['s'] - clip.start)},"
                     f"{ass_time(g[-1]['e'] - clip.start)},Cap,{text}")
    path.write_text(head + "\n".join(lines) + "\n")


def render(video: Path, words: list[dict], clip: Clip, out: Path, title_overlay=False):
    subs = out.with_suffix(".ass")
    write_captions(words, clip, subs, title_overlay)
    # Blurred full-frame background + sharp original centered on top -> 1080x1920.
    vf = ("[0:v]split[a][b];"
          "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
          "[b]scale=1080:-2[fg];"
          f"[bg][fg]overlay=(W-w)/2:(H-h)/2,ass='{subs.as_posix()}'[v]")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(clip.start), "-to", str(clip.end),
         "-i", str(video), "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k",
         "-movflags", "+faststart", str(out)],
        check=True,
    )


# ---------- pipeline ----------
def process(src: str, cfg: dict, clips: list[Clip] | None = None, batch: str | None = None):
    print(f"==> {src}")
    video = fetch(src)
    print("   transcribing...")
    words = transcribe(video)
    if not words:
        print("   no speech found, skipping")
        return
    if clips is None:
        print("   picking clips with Claude...")
        clips = pick_clips(words, cfg)
    folder = OUT / cfg["name"] / (batch or re.sub(r"[^\w-]", "_", video.stem))
    folder.mkdir(parents=True, exist_ok=True)
    for n, c in enumerate(clips, 1):
        out = folder / f"clip_{n:02d}.mp4"
        print(f"   [{n}/{len(clips)}] {c.start:.0f}-{c.end:.0f}s  {c.clip_type}  score {c.score}  {c.title}")
        render(video, words, c, out, cfg["title_overlay"])
        caption = " ".join(filter(None, [c.description, " ".join(c.hashtags), cfg["caption_suffix"]]))
        out.with_suffix(".json").write_text(json.dumps(
            {"source": src, "campaign": cfg["name"], "post_caption": caption, **c.model_dump()}, indent=2))
        out.with_suffix(".txt").write_text(caption + "\n")   # copy-paste ready
    with DONE_LOG.open("a") as f:
        f.write(f"{cfg['name']}\t{src}\n")
    print(f"   done -> {folder}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*")
    ap.add_argument("--queue", help="text file with one URL/path per line")
    ap.add_argument("--campaign", help="campaign JSON file with rules (see campaigns/)")
    ap.add_argument("--plan", help="JSON file with hand-picked clips ({source, clips:[...]}); skips the API")
    a = ap.parse_args()

    cfg = dict(DEFAULTS)
    if a.campaign:
        camp = json.loads(Path(a.campaign).read_text())
        if isinstance(camp.get("brief"), list):
            camp["brief"] = "\n".join(f"- {x}" for x in camp["brief"])
        cfg.update({k: v for k, v in camp.items() if k in DEFAULTS})
        if not a.sources and not a.queue:
            a.sources = camp.get("sources", [])

    if a.plan:
        plan = json.loads(Path(a.plan).read_text())
        process(plan["source"], cfg, [Clip(**c) for c in plan["clips"]], plan.get("batch"))
        return

    todo = list(a.sources)
    if a.queue:
        done = set(DONE_LOG.read_text().splitlines()) if DONE_LOG.exists() else set()
        todo += [l.strip() for l in Path(a.queue).read_text().splitlines()
                 if l.strip() and not l.startswith("#") and f"{cfg['name']}\t{l.strip()}" not in done]
    if not todo:
        sys.exit("nothing to do")
    for s in todo:
        try:
            process(s, cfg)
        except Exception as e:  # keep the batch going
            print(f"   FAILED: {e}")


if __name__ == "__main__":
    main()
