
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn

class CodeClassifier(nn.Module):
    def __init__(self, model_name="microsoft/codebert-base", num_labels=2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(768, num_labels)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0, :])

@st.cache_resource
def load_model():
    model = CodeClassifier(num_labels=2)
    
    try:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(
            repo_id="KrishnaKarthik/ai-code-detector",
            filename="ai_code_detector.pth"
        )
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        st.success("✅ Loaded your trained AI model!")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
    
    model.eval()
    return model

model = load_model()
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")

st.title("🔍 AI Code Detector")
code = st.text_area("Paste code:", height=200)

if st.button("Analyze") and code.strip():
    inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs, dim=1)
        human_prob = probabilities[0][0].item()
        ai_prob = probabilities[0][1].item()
    
    st.metric("Human", f"{human_prob:.1%}")
    st.metric("AI", f"{ai_prob:.1%}")
