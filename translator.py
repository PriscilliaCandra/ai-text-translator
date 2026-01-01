import streamlit as st
from transformers import MarianMTModel, MarianTokenizer

@st.cache_resource
def load_model(src_lang, target_lang):
    model_name = f'Helsinki-NLP/opus-mt-{src_lang}-{target_lang}'
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    return tokenizer, model

def translate(text, src_lang, target_lang):
    tokenizer, model = load_model(src_lang, target_lang)
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    translated = model.generate(**inputs)
    output = tokenizer.decode(translated[0], skip_special_tokens=True)
    return output

st.set_page_config(page_title="AI Machine Translator", layout="wide")
st.title("Language Translator")
st.write("Translate English text into Mandarin Chinese or Indonesian 🇨🇳 🇮🇩")

options = {
    "English → Mandarin Chinese": ("en", "zh"),
    "English → Indonesian": ("en", "id")
}

choice = st.selectbox("Select translation direction:", list(options.keys()))
src_lang, tgt_lang = options[choice]

text_input = st.text_area("Enter English text:", height=200)

if st.button("Translate"):
    if text_input.strip():
        with st.spinner("Translating..."):
            result = translate(text_input, src_lang, tgt_lang)
        st.subheader("Translation Result")
        st.success(result)
    else:
        st.warning("Please type some text before translating!")