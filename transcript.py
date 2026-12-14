from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)


def extract_video_id(url: str) -> str:
    """Extract the YouTube video ID from standard, short, embed, or live URLs."""
    if not isinstance(url, str):
        raise ValueError("Invalid YouTube URL")

    parsed_url = urlparse(url.strip())
    hostname = (parsed_url.hostname or "").lower()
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

    video_id = video_id.strip() if isinstance(video_id, str) else ""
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
    defaults = ["en-US", "en-GB", "hi"]
    preferred = list(dict.fromkeys([language_code, *(fallback_languages or defaults)]))

    try:
        transcript_list = youtube.list(video_id)
        selected_transcript = _select_transcript(transcript_list, preferred)
        transcript_data = selected_transcript.fetch()
    except TranscriptsDisabled as exc:
        raise ValueError(
            "Subtitles are disabled for this video, so it cannot be indexed."
        ) from exc
    except VideoUnavailable as exc:
        raise ValueError("This YouTube video is unavailable or private.") from exc
    except NoTranscriptFound as exc:
        raise ValueError("No transcript is available for this video.") from exc
    except (RequestBlocked, IpBlocked) as exc:
        raise ValueError(
            "YouTube temporarily blocked transcript requests. Please try again later."
        ) from exc
    except YouTubeTranscriptApiException as exc:
        raise ValueError("Could not fetch a transcript for this video.") from exc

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
