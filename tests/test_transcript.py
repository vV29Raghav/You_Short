import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApiException,
)

import transcript


VALID_URL_CASES = [
    ("standard_watch", "https://www.youtube.com/watch?v=uMzUB89uSxU", "uMzUB89uSxU"),
    ("watch_no_www", "https://youtube.com/watch?v=cQmf2MvkPQ0", "cQmf2MvkPQ0"),
    ("watch_mobile", "https://m.youtube.com/watch?v=rwF-X5STYks", "rwF-X5STYks"),
    ("watch_music", "https://music.youtube.com/watch?v=abcDEF12345", "abcDEF12345"),
    ("watch_http", "http://www.youtube.com/watch?v=abcDEF12345", "abcDEF12345"),
    ("watch_uppercase_host", "https://WWW.YOUTUBE.COM/watch?v=uMzUB89uSxU", "uMzUB89uSxU"),
    ("watch_with_timestamp", "https://www.youtube.com/watch?v=uMzUB89uSxU&t=42s", "uMzUB89uSxU"),
    ("watch_with_playlist", "https://www.youtube.com/watch?list=PL123&v=uMzUB89uSxU&index=2", "uMzUB89uSxU"),
    ("watch_with_si", "https://www.youtube.com/watch?v=uMzUB89uSxU&si=xyz987", "uMzUB89uSxU"),
    ("watch_with_whitespace", "   https://www.youtube.com/watch?v=uMzUB89uSxU   ", "uMzUB89uSxU"),
    ("short_youtu_be", "https://youtu.be/uMzUB89uSxU", "uMzUB89uSxU"),
    ("short_youtu_be_www", "https://www.youtu.be/uMzUB89uSxU", "uMzUB89uSxU"),
    ("short_youtu_be_http", "http://youtu.be/rwF-X5STYks", "rwF-X5STYks"),
    ("short_youtu_be_uppercase", "https://YOUTU.BE/cQmf2MvkPQ0", "cQmf2MvkPQ0"),
    ("short_youtu_be_query", "https://youtu.be/uMzUB89uSxU?t=90&si=share1", "uMzUB89uSxU"),
    ("short_youtu_be_trailing_slash", "https://youtu.be/uMzUB89uSxU/", "uMzUB89uSxU"),
    ("shorts_url", "https://www.youtube.com/shorts/uMzUB89uSxU", "uMzUB89uSxU"),
    ("shorts_mobile", "https://m.youtube.com/shorts/rwF-X5STYks?feature=share", "rwF-X5STYks"),
    ("shorts_trailing_slash", "https://youtube.com/shorts/cQmf2MvkPQ0/", "cQmf2MvkPQ0"),
    ("embed_url", "https://www.youtube.com/embed/uMzUB89uSxU", "uMzUB89uSxU"),
    ("embed_query", "https://www.youtube.com/embed/uMzUB89uSxU?autoplay=1&start=15", "uMzUB89uSxU"),
    ("live_url", "https://www.youtube.com/live/uMzUB89uSxU", "uMzUB89uSxU"),
    ("live_query", "https://youtube.com/live/rwF-X5STYks?feature=share", "rwF-X5STYks"),
    ("id_with_hyphen_underscore", "https://youtu.be/aB_12-XYz90", "aB_12-XYz90"),
]

INVALID_URL_CASES = [
    ("empty_string", ""),
    ("whitespace_only", "   \t\n  "),
    ("none_value", None),
    ("integer_value", 12345),
    ("plain_text", "not a url at all"),
    ("bare_video_id", "uMzUB89uSxU"),
    ("wrong_domain_example", "https://example.com/watch?v=uMzUB89uSxU"),
    ("wrong_domain_vimeo", "https://vimeo.com/123456789"),
    ("lookalike_prefix", "https://notyoutube.com/watch?v=uMzUB89uSxU"),
    ("lookalike_suffix", "https://youtube.com.evil.com/watch?v=uMzUB89uSxU"),
    ("lookalike_youtu_be", "https://evil-youtu.be/uMzUB89uSxU"),
    ("watch_missing_v", "https://www.youtube.com/watch"),
    ("watch_other_query_only", "https://www.youtube.com/watch?list=PL12345"),
    ("watch_empty_v", "https://www.youtube.com/watch?v="),
    ("watch_whitespace_v", "https://www.youtube.com/watch?v=%20%20%20"),
    ("youtu_be_root_only", "https://youtu.be/"),
    ("youtu_be_no_slash", "https://youtu.be"),
    ("shorts_missing_id", "https://www.youtube.com/shorts/"),
    ("embed_missing_id", "https://www.youtube.com/embed/"),
    ("live_missing_id", "https://www.youtube.com/live/"),
    ("channel_url", "https://www.youtube.com/@GoogleDevelopers"),
    ("playlist_url", "https://www.youtube.com/playlist?list=PL123"),
    ("missing_scheme", "www.youtube.com/watch?v=uMzUB89uSxU"),
]


class TestTranscriptFeature(unittest.TestCase):
    """55+ standalone unit and edge-case tests for YouTube URL & transcript extraction."""

    def test_get_transcript_normalizes_multiple_snippets(self):
        snippets = [
            SimpleNamespace(text="First", start=0.0, duration=1.2),
            SimpleNamespace(text="Second", start=1.2, duration=2.3),
            SimpleNamespace(text="Third", start=3.5, duration=0.8),
        ]
        track = MagicMock()
        track.fetch.return_value = snippets
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            chunks = transcript.get_transcript("vid1")

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0], {"text": "First", "start": 0.0, "duration": 1.2})
        self.assertEqual(chunks[2], {"text": "Third", "start": 3.5, "duration": 0.8})

    def test_get_transcript_uses_deduped_preferred_language_order(self):
        track = MagicMock()
        track.fetch.return_value = [SimpleNamespace(text="ok", start=0.0, duration=1.0)]
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            transcript.get_transcript("vid1", language_code="en", fallback_languages=["en", "fr", "hi", "fr"])

        tlist.find_transcript.assert_called_once_with(["en", "fr", "hi"])

    def test_get_transcript_defaults_to_en_us_gb_hi_fallbacks(self):
        track = MagicMock()
        track.fetch.return_value = [SimpleNamespace(text="ok", start=0.0, duration=1.0)]
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            transcript.get_transcript("vid1")

        tlist.find_transcript.assert_called_once_with(["en", "en-US", "en-GB", "hi"])

    def test_get_transcript_translates_first_translatable_track(self):
        translated = MagicMock()
        translated.fetch.return_value = [SimpleNamespace(text="Translated", start=1.0, duration=2.0)]

        t1 = MagicMock()
        t1.is_translatable = False
        t2 = MagicMock()
        t2.is_translatable = True
        t2.translate.return_value = translated

        tlist = MagicMock()
        tlist.find_transcript.side_effect = NoTranscriptFound("vid1", ["en"], {})
        tlist.__iter__.return_value = iter([t1, t2])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            chunks = transcript.get_transcript("vid1", language_code="en")

        self.assertEqual(chunks[0]["text"], "Translated")
        t2.translate.assert_called_once_with("en")

    def test_get_transcript_skips_failing_translation_to_next_track(self):
        translated = MagicMock()
        translated.fetch.return_value = [SimpleNamespace(text="Second translated", start=0.0, duration=1.0)]

        broken_track = MagicMock()
        broken_track.is_translatable = True
        broken_track.translate.side_effect = RuntimeError("translation unavailable")

        working_track = MagicMock()
        working_track.is_translatable = True
        working_track.translate.return_value = translated

        tlist = MagicMock()
        tlist.find_transcript.side_effect = NoTranscriptFound("vid1", ["en"], {})
        tlist.__iter__.return_value = iter([broken_track, working_track])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            chunks = transcript.get_transcript("vid1")

        self.assertEqual(chunks[0]["text"], "Second translated")

    def test_get_transcript_falls_back_to_untranslatable_available_track(self):
        raw_track = MagicMock()
        raw_track.is_translatable = False
        raw_track.fetch.return_value = [SimpleNamespace(text="Original language", start=2.0, duration=3.0)]

        tlist = MagicMock()
        tlist.find_transcript.side_effect = NoTranscriptFound("vid1", ["en"], {})
        tlist.__iter__.return_value = iter([raw_track])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            chunks = transcript.get_transcript("vid1")

        self.assertEqual(chunks[0]["text"], "Original language")

    def test_get_transcript_rejects_empty_snippet_list(self):
        track = MagicMock()
        track.fetch.return_value = []
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            with self.assertRaisesRegex(ValueError, "Transcript is empty"):
                transcript.get_transcript("vid1")

    def test_get_transcript_rejects_whitespace_only_snippets(self):
        track = MagicMock()
        track.fetch.return_value = [
            SimpleNamespace(text="   ", start=0.0, duration=1.0),
            SimpleNamespace(text="\n\t", start=1.0, duration=1.0),
        ]
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            with self.assertRaisesRegex(ValueError, "Transcript is empty"):
                transcript.get_transcript("vid1")

    def test_get_transcript_preserves_mixed_whitespace_with_valid_line(self):
        track = MagicMock()
        track.fetch.return_value = [
            SimpleNamespace(text="   ", start=0.0, duration=1.0),
            SimpleNamespace(text="Actual words", start=1.0, duration=2.0),
        ]
        tlist = MagicMock()
        tlist.find_transcript.return_value = track

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            chunks = transcript.get_transcript("vid1")

        self.assertEqual(len(chunks), 2)

    def test_get_transcript_maps_transcripts_disabled(self):
        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.side_effect = TranscriptsDisabled("vid1")
            with self.assertRaisesRegex(ValueError, "Subtitles are disabled"):
                transcript.get_transcript("vid1")

    def test_get_transcript_maps_video_unavailable(self):
        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.side_effect = VideoUnavailable("vid1")
            with self.assertRaisesRegex(ValueError, "unavailable or private"):
                transcript.get_transcript("vid1")

    def test_get_transcript_maps_no_transcript_found_when_empty_list(self):
        tlist = MagicMock()
        tlist.find_transcript.side_effect = NoTranscriptFound("vid1", ["en"], {})
        tlist.__iter__.return_value = iter([])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = tlist
            with self.assertRaisesRegex(ValueError, "No transcript is available"):
                transcript.get_transcript("vid1")

    def test_get_transcript_maps_request_blocked(self):
        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.side_effect = RequestBlocked("vid1")
            with self.assertRaisesRegex(ValueError, "temporarily blocked"):
                transcript.get_transcript("vid1")

    def test_get_transcript_maps_ip_blocked(self):
        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.side_effect = IpBlocked("vid1")
            with self.assertRaisesRegex(ValueError, "temporarily blocked"):
                transcript.get_transcript("vid1")

    def test_get_transcript_maps_generic_youtube_exception(self):
        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.side_effect = YouTubeTranscriptApiException("unknown")
            with self.assertRaisesRegex(ValueError, "Could not fetch a transcript"):
                transcript.get_transcript("vid1")


for _name, _url, _expected in VALID_URL_CASES:
    def _make_valid_test(url=_url, expected=_expected):
        def _test(self):
            self.assertEqual(transcript.extract_video_id(url), expected)
        return _test
    setattr(TestTranscriptFeature, f"test_extract_valid_{_name}", _make_valid_test())

for _name, _bad_url in INVALID_URL_CASES:
    def _make_invalid_test(bad_url=_bad_url):
        def _test(self):
            with self.assertRaises(ValueError):
                transcript.extract_video_id(bad_url)
        return _test
    setattr(TestTranscriptFeature, f"test_extract_invalid_{_name}", _make_invalid_test())
