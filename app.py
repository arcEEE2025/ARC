import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import tempfile
import os

# Text-to-speech imports
from TTS.api import TTS  # e.g. Coqui TTS or whatever TTS library you choose

def load_llm(model_name: str, device: str = "cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    model = model.to(device)
    model.eval()
    return tokenizer, model

def generate_text(prompt: str, tokenizer, model, max_new_tokens=256, temperature=0.7):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
        )
    out_text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Remove the prompt portion
    if out_text.startswith(prompt):
        out_text = out_text[len(prompt):]
    return out_text.strip()

def text_to_speech(text: str, tts_model_name: str = "tts_models/en/ljspeech/tacotron2-DDC", speaker: str = None, output_filepath: str = "output.wav"):
    # Example using Coqui TTS
    tts = TTS(tts_model_name)
    # if speaker selection supported
    tts.tts_to_file(text=text, speaker=speaker, file_path=output_filepath)
    return output_filepath

def main():
    st.title("📚 GenAI Audiobook Creator")

    # Sidebar: model settings
    st.sidebar.header("Settings")
    llm_model_name = st.sidebar.text_input("LLM model (HuggingFace)", value="your‑instruct‑model‑name")
    device_option = st.sidebar.selectbox("Device", options=["cpu", "cuda"], index=0)
    max_tokens = st.sidebar.slider("Max tokens for generation", 50, 1024, value=256)
    temperature = st.sidebar.slider("Temperature", 0.1, 1.0, value=0.7, step=0.05)

    # TTS settings
    st.sidebar.header("TTS Settings")
    tts_model_name = st.sidebar.text_input("TTS model name", value="tts_models/en/ljspeech/tacotron2-DDC")
    speaker = st.sidebar.text_input("Speaker (if applicable)", value=None)

    st.write("Enter the book text or prompt below:")
    prompt = st.text_area("Prompt / Starting Text", height=200)

    if st.button("Generate & Create Audiobook"):
        if not prompt:
            st.error("Please enter some prompt text.")
        else:
            # Load LLM
            with st.spinner("Loading LLM model..."):
                tokenizer, llm_model = load_llm(llm_model_name, device_option)

            # Generate continuation
            with st.spinner("Generating text..."):
                generated = generate_text(prompt, tokenizer, llm_model, max_new_tokens=max_tokens, temperature=temperature)
            
            st.subheader("Generated Text")
            st.write(generated)

            # Prepare TTS output
            with st.spinner("Converting to speech..."):
                # write to temp file
                temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                wav_path = text_to_speech(generated, tts_model_name, speaker, output_filepath=temp_wav.name)
            
            st.audio(wav_path, format="audio/wav")

            # Option to download
            with open(wav_path, "rb") as f:
                audio_bytes = f.read()
            st.download_button("Download Audio", data=audio_bytes, file_name="audiobook.wav", mime="audio/wav")

            # Clean up temp file
            try:
                os.remove(wav_path)
            except Exception as e:
                st.warning(f"Could not delete temporary file: {e}")

if __name__ == "__main__":
    main()
