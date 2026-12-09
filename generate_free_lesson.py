import asyncio
import json
import os
import random
import time
import edge_tts
from google import genai
from google.genai import errors, types
from pydub import AudioSegment

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

VOICE_SPEAKER_1 = "en-US-GuyNeural"
VOICE_SPEAKER_2 = "en-US-JennyNeural"

# 매 실행마다 다른 상황을 조합하기 위한 시나리오 풀
SCENARIOS = [
    "negotiating a revised delivery timeline with an external vendor",
    "onboarding a newly joined team member onto an ongoing project",
    "debriefing after a client meeting that went differently than expected",
    "resolving overlapping priorities between two departments before a launch",
    "catching up at an airport lounge before separate flights",
    "planning a weekend trip and splitting tasks fairly",
    "giving constructive feedback on a draft presentation or proposal",
    "troubleshooting an unexpected delay right before a deadline",
]

SETTINGS = [
    "a casual coffee shop near the office",
    "a quiet meeting room between back-to-back calls",
    "an airport terminal lounge",
    "a video call or phone catch-up at the end of a busy workday",
    "a restaurant booth after work",
]

NAME_PAIRS = [
    ("Kevin", "Hannah"),
    ("Brian", "Rachel"),
    ("Jason", "Lauren"),
    ("Eric", "Claire"),
    ("Ryan", "Megan"),
    ("Nathan", "Chloe"),
]

MODELS_TO_TRY = [
    "gemini-3.8-flash",
]


def build_prompt() -> str:
    scenario = random.choice(SCENARIOS)
    setting = random.choice(SETTINGS)
    name_1, name_2 = random.choice(NAME_PAIRS)
    seed_id = random.randint(1000, 9999)

    return f"""
Session ID: {seed_id}
Create a realistic ~2-minute English conversation (about 260-300 words total)
between two speakers in the following situation:
- Situation: {scenario}
- Setting: {setting}
- Speaker 1 ({name_1}): American male, late 30s, friendly, pragmatic, natural conversational English.
- Speaker 2 ({name_2}): American female, early 30s, warm, sharp, natural conversational English.

Variety & Naturalness Rules:
- Do NOT make this a "first time meeting in person after Zoom/online work" story.
- Do NOT use the names David or Maya, and avoid overused phrases like "surreal", "eight months", or "pull off".
- Include natural turn-taking, brief reactions, and practical details specific to the chosen situation.

Return ONLY valid JSON with this exact structure:
{{
  "topic": "...",
  "turns": [
    {{"speaker": "Speaker 1", "text": "..."}},
    {{"speaker": "Speaker 2", "text": "..."}}
  ],
  "korean_translation": "...",
  "vocabulary": [
    {{"expression": "...", "meaning_ko": "...", "example_en": "..."}}
  ]
}}
"""


def generate_script_with_retry(prompt: str, max_retries_per_model: int = 3) -> dict:
    last_err = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=1.0,
                    ),
                )
                return json.loads(resp.text)
            except errors.APIError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries_per_model:
                    wait_sec = 5 * attempt
                    print(
                        f"[{model_name}] {e.code} error. "
                        f"Retrying in {wait_sec}s ({attempt}/{max_retries_per_model})..."
                    )
                    time.sleep(wait_sec)
                    continue
                break
    raise RuntimeError(f"Failed to generate script: {last_err}")


async def build_audio(turns: list[dict], out_path: str = "lesson.mp3") -> None:
    combined = AudioSegment.empty()
    pause = AudioSegment.silent(duration=350)

    for idx, turn in enumerate(turns):
        voice = VOICE_SPEAKER_1 if turn.get("speaker") == "Speaker 1" else VOICE_SPEAKER_2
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
    prompt = build_prompt()
    data = generate_script_with_retry(prompt)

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
