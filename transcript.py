from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi


def extract_video_id(url: str) -> str:
    """Extract the YouTube video ID from standard, short, embed, or live URLs."""
    parsed_url = urlparse(url.strip())
    hostname = parsed_url.hostname
    video_id = None

    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.strip("/").split("/")[0]
    elif hostname == "youtube.com" or (hostname and hostname.endswith(".youtube.com")):
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]
        elif parsed_url.path.startswith(("/shorts/", "/embed/", "/live/")):
            path_parts = [part for part in parsed_url.path.split("/") if part]
            if len(path_parts) >= 2:
                video_id = path_parts[1]

    if not video_id:
        raise ValueError("Invalid YouTube URL")

    return video_id


def _select_transcript(transcript_list, preferred_languages: list[str]):
    """Pick a preferred transcript, or fall back to a translated/available track."""
    try:
        return transcript_list.find_transcript(preferred_languages)
    except NoTranscriptFound:
        available = list(transcript_list)
        if not available:
            raise

        target_language = preferred_languages[0]
        for candidate in available:
            if getattr(candidate, "is_translatable", False):
                try:
                    return candidate.translate(target_language)
                except Exception:
                    continue

        return available[0]


def get_transcript(
    video_id: str,
    language_code: str = "en",
    fallback_languages: list[str] | None = None,
) -> list[dict]:
    """Fetch transcript snippets with start time, duration, and language fallback."""
    youtube = YouTubeTranscriptApi()
    transcript_list = youtube.list(video_id)

    defaults = ["en-US", "en-GB", "hi"]
    preferred = list(dict.fromkeys([language_code, *(fallback_languages or defaults)]))
    selected_transcript = _select_transcript(transcript_list, preferred)
    transcript_data = selected_transcript.fetch()

    transcript_chunks = [
        {
            "text": snippet.text,
            "start": snippet.start,
            "duration": snippet.duration,
        }
        for snippet in transcript_data
    ]

    if not transcript_chunks or not any(chunk["text"].strip() for chunk in transcript_chunks):
        raise ValueError("Transcript is empty")

    return transcript_chunks
