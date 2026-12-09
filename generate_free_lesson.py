import asyncio
import json
import os
from google import genai
from google.genai import types
import edge_tts
from pydub import AudioSegment

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

VOICE_SPEAKER_1 = "en-US-GuyNeural"
VOICE_SPEAKER_2 = "en-US-JennyNeural"

PROMPT = """
Create a realistic ~2-minute English conversation (about 260-300 words total)
between two international business colleagues meeting face-to-face for the first time
after working together online.

Speaker 1: American male, late 30s, friendly, confident, natural business English.
Speaker 2: American female, early 30s, warm, cheerful, professional.

Return ONLY valid JSON:
{
  "topic": "...",
  "turns": [
    {"speaker": "Speaker 1", "text": "..."},
    {"speaker": "Speaker 2", "text": "..."}
  ],
  "korean_translation": "...",
  "vocabulary": [
    {"expression": "...", "meaning_ko": "...", "example_en": "..."}
  ]
}
"""


async def build_audio(turns: list[dict], out_path: str = "lesson.mp3") -> None:
    combined = AudioSegment.empty()
    pause = AudioSegment.silent(duration=350)

    for idx, turn in enumerate(turns):
        voice = VOICE_SPEAKER_1 if turn["speaker"] == "Speaker 1" else VOICE_SPEAKER_2
        part_file = f"part_{idx}.mp3"
        communicate = edge_tts.Communicate(
            text=turn["text"],
            voice=voice,
            rate="-3%",
        )
        await communicate.save(part_file)
        segment = AudioSegment.from_mp3(part_file)
        combined += segment + pause
        os.remove(part_file)

    combined.export(out_path, format="mp3")


def main() -> None:
    resp = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=PROMPT,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )
    data = json.loads(resp.text)

    asyncio.run(build_audio(data["turns"], "lesson.mp3"))

    with open("study_guide.md", "w", encoding="utf-8") as f:
        f.write(f"# {data.get('topic', 'English Conversation')}\n\n")
        f.write("## 영어 대본\n")
        for t in data["turns"]:
            f.write(f"- **{t['speaker']}:** {t['text']}\n")
        f.write("\n## 한국어 번역\n")
        f.write(f"{data.get('korean_translation', '')}\n\n")
        f.write("## 핵심 단어 및 표현\n")
        for v in data.get("vocabulary", []):
            f.write(
                f"- **{v['expression']}**: {v['meaning_ko']} "
                f"(*예문: {v['example_en']}*)\n"
            )


if __name__ == "__main__":
    main()
