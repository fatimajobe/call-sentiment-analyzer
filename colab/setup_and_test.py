
import sys
sys.path.append(".")

from app.core import CallSentimentPipeline

pipeline = CallSentimentPipeline()

audio_path = "sample_audio/exemple_positif.mp3"  # à adapter
result = pipeline.run(audio_path)
print(result)
