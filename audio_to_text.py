from transformers import AutoModel
# The line 'import audio from ./audio/denver_extract.mp3' is not valid Python syntax.
# To load audio files in Python, you should use an audio-processing library.
# For example, using torchaudio:
# import torchaudio
# audio, sample_rate = torchaudio.load("./audio/denver_extract.mp3")

revision = "ctc"  # any variant: ssl, ctc, large_ssl, large_ctc
model = AutoModel.from_pretrained(
    "ai-sage/GigaAM-Multilingual",
    revision=revision,
    trust_remote_code=True,
)

result = model.transcribe("./audio/sample-0.mp3")
print(result.text)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# # Load tokenizer
# tokenizer = AutoTokenizer.from_pretrained(MODEL)
# tokenizer.pad_token = tokenizer.eos_token

# # Load model on CPU
# model = AutoModelForCausalLM.from_pretrained(MODEL)


# system_message = """
# You produce minutes of meetings from transcripts, with summary, key discussion points,
# takeaways and action items with owners, in markdown format without code blocks.
# """

# user_prompt = f"""
# Below is an extract transcript of a Denver council meeting.
# Please write minutes in markdown without code blocks, including:
# - a summary with attendees, location and date
# - discussion points
# - takeaways
# - action items with owners

# Transcription:
# {transcription}
# """

# messages = [
#     {"role": "system", "content": system_message},
#     {"role": "user", "content": user_prompt}
#   ]

# # Tokenize
# inputs = tokenizer.apply_chat_template(
#     messages,
#     add_generation_prompt=True,
#     return_tensors="pt"
# )
# outputs = model.generate(
#     inputs,
#     max_new_tokens=1000
# )
# # Decode only the generated response
# response = tokenizer.decode(
#     outputs[0][inputs.shape[-1]:],
#     skip_special_tokens=True
# )

# print(response)