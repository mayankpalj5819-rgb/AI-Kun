import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

@st.cache_resource
def load():
    tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
                model_name,
                        device_map="auto",
                                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                                    )

                                        tokenizer.pad_token = tokenizer.eos_token
                                            model.config.pad_token_id = tokenizer.eos_token_id

                                                return tokenizer, model

                                                tokenizer, model = load()

                                                st.title("🤖 My AI Website")

                                                user_input = st.text_input("Ask something")

                                                def chat(prompt):
                                                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

                                                        output = model.generate(
                                                                **inputs,
                                                                        max_new_tokens=150,
                                                                                temperature=0.7,
                                                                                        top_p=0.9
                                                                                            )

                                                                                                return tokenizer.decode(output[0], skip_special_tokens=True)

                                                                                                if user_input:
                                                                                                    st.write(chat(user_input))
