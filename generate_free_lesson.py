import asyncio
import json
import os
import random
import tempfile
import time
from pathlib import Path

import edge_tts
from google import genai
from google.genai import errors, types
from pydub import AudioSegment

VOICE_QUESTION = "en-US-JennyNeural"
VOICE_ANSWER = "en-US-GuyNeural"
PAUSE_THINKING_MS = 7000
PAUSE_BETWEEN_MS = 1000

# 매 실행마다 다른 OPIc 출제 주제와 배경을 조합하기 위한 풀
TOPICS = [
    "going to the movies and recent film experiences",
    "domestic or international trips and memorable travel moments",
    "home life, daily routines, and relaxing at home",
    "restaurants, dining out, and trying new places to eat",
    "parks, outdoor walks, or weekend leisure activities",
    "shopping for clothes, gear, or everyday items",
    "a past memorable experience that changed your perspective",
    "a sudden change of plans or unexpected problem and how you handled it",
]

QUESTION_TYPES = [
    "General description & habits (what you usually do and why)",
    "Past experience / memorable episode (specific story with details)",
    "Comparison or change over time (past vs. now, or two options)",
    "Unexpected situation / problem-solving (what went wrong and how you adapted)",
]

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]


def get_client() -> genai.Client:
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise RuntimeError("GEMINI_API_KEY 환경 변수가 설정되어 있지 않습니다.")
  return genai.Client(api_key=api_key)


def build_prompt() -> str:
  topic = random.choice(TOPICS)
  q_type = random.choice(QUESTION_TYPES)
  seed_id = random.randint(1000, 9999)

  return f"""
Session ID: {seed_id}
Create ONE realistic OPIc AL-level question and a high-scoring model answer
for a spoken response (~1.5 to 2 minutes when spoken naturally, about 220-280 words).
- Topic area: {topic}
- Question angle / task type: {q_type}

OPIc AL Response Guidelines:
- Make the question sound like a natural OPIc interviewer prompt (2-3 connected sub-questions typical of AL).
- Make the answer sound like authentic spoken American English (NOT written essay style): use natural fillers/discourse markers ("well", "you know", "honestly", "at first", "looking back"), clear storytelling arc, specific details, and smooth transitions.
- Avoid overused phrases like "surreal", "eight months", or "pull off".

Return ONLY valid JSON with this exact structure:
{{
  "topic": "...",
  "question": "...",
  "question_ko": "...",
  "answer": "...",
  "answer_ko": "...",
  "key_expressions": [
    {{"expression": "...", "meaning_ko": "...", "example_en": "..."}}
  ]
}}
"""


def generate_script_with_retry(
    client: genai.Client, prompt: str, max_retries_per_model: int = 3
) -> dict:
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
        if (
            e.code in (429, 500, 502, 503, 504)
            and attempt < max_retries_per_model
        ):
          wait_sec = 5 * attempt
          print(
              f"[{model_name}] {e.code} error. "
              f"Retrying in {wait_sec}s ({attempt}/{max_retries_per_model})..."
          )
          time.sleep(wait_sec)
          continue
        break
  raise RuntimeError(f"Failed to generate script: {last_err}")


async def _synth_to_segment(
    text: str, voice: str, tmp_path: Path, name: str, rate: str = "-3%"
) -> AudioSegment:
  part_file = tmp_path / f"{name}.mp3"
  communicate = edge_tts.Communicate(
      text=text,
      voice=voice,
      rate=rate,
  )
  await communicate.save(str(part_file))
  return AudioSegment.from_mp3(str(part_file))


async def build_audio(data: dict, out_path: Path) -> None:
  pause_between = AudioSegment.silent(duration=PAUSE_BETWEEN_MS)
  pause_thinking = AudioSegment.silent(duration=PAUSE_THINKING_MS)

  with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_path = Path(tmp_dir)
    q_seg = await _synth_to_segment(
        data["question"], VOICE_QUESTION, tmp_path, "question", rate="+0%"
    )
    prompt_seg = await _synth_to_segment(
        "Now, think and answer.", VOICE_QUESTION, tmp_path, "prompt", rate="+0%"
    )
    a_seg = await _synth_to_segment(
        data["answer"], VOICE_ANSWER, tmp_path, "answer", rate="-3%"
    )

    combined = (
        AudioSegment.silent(duration=500)
        + q_seg
        + pause_between
        + prompt_seg
        + pause_thinking
        + a_seg
        + AudioSegment.silent(duration=1200)
    )

  out_path.parent.mkdir(parents=True, exist_ok=True)
  combined.export(str(out_path), format="mp3")


def main() -> None:
  out_dir = Path(".")
  client = get_client()
  prompt = build_prompt()
  data = generate_script_with_retry(client, prompt)

  mp3_path = out_dir / "lesson.mp3"
  md_path = out_dir / "study_guide.md"

  asyncio.run(build_audio(data, mp3_path))

  with open(md_path, "w", encoding="utf-8") as f:
    f.write(f"# {data.get('topic', 'OPIc AL Practice')}\n\n")
    f.write("## 질문 (Question)\n")
    f.write(f"- **EN:** {data.get('question', '')}\n")
    f.write(f"- **KO:** {data.get('question_ko', '')}\n\n")
    f.write("## 모범 답변 (AL Model Answer)\n")
    f.write(f"{data.get('answer', '')}\n\n")
    f.write("## 한국어 번역\n")
    f.write(f"{data.get('answer_ko', '')}\n\n")
    f.write("## 핵심 표현 및 AL 활용\n")
    for item in data.get("key_expressions", []):
      f.write(
          f"- **{item['expression']}**: {item['meaning_ko']} "
          f"(*예문: {item['example_en']}*)\n"
      )


if __name__ == "__main__":
  main()
